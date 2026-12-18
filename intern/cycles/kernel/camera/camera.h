/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"

#include "kernel/camera/projection.h"
#include "kernel/sample/mapping.h"
#include "kernel/util/differential.h"
#include "kernel/util/lookup_table.h"

#ifdef WITH_OSL
#  include "kernel/osl/camera.h"
#endif

CCL_NAMESPACE_BEGIN

/* Perspective Camera */

/* Remap uniform squared radius u in [0, 1] via inverse CDF of radial density f(r) ~ exp(beta * r^2)
 * with beta = 6 * edge_bias:
 * - edge_bias < 0: truncated 2D Gaussian apodization (smooth creamy center, feathered edge)
 * - edge_bias == 0: uniform disk / polygon
 * - edge_bias > 0: bright outer rim (spherical aberration / soap-bubble bokeh) */
ccl_device_inline float camera_aperture_edge_bias_radius_sq(const float u,
                                                            const float edge_bias)
{
  const float beta = 6.0f * edge_bias;
  if (fabsf(beta) <= 1e-4f) {
    return u;
  }
  const float eb = expf(beta);
  const float arg = max(1.0f + u * (eb - 1.0f), 1e-30f);
  return clamp(logf(arg) / beta, 0.0f, 1.0f);
}

/* Radial falloff simulating mechanical / cos^4 optical vignetting independent of DOF. */
ccl_device_inline float camera_optical_vignetting_weight(const float optical_vignetting,
                                                         const float2 sensor_uv)
{
  if (optical_vignetting <= 0.0f) {
    return 1.0f;
  }
  const float kr = 1.5f * optical_vignetting;
  const float inv = 1.0f / (1.0f + kr * kr * len_squared(sensor_uv));
  return inv * inv;
}

/* Binary-search a 1D monotonically non-decreasing CDF slice in lookup_table and return a
 * continuous sub-bin fraction *r_frac in [0, 1] to prevent discrete texel banding. */
ccl_device_inline int camera_cdf_sample_1d(KernelGlobals kg,
                                           const int base,
                                           const int n,
                                           const float u_in,
                                           ccl_private float *r_frac)
{
  const float u = clamp(u_in, 0.0f, 1.0f - 1e-7f);
  int lo = 0;
  int hi = n;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (kernel_data_fetch(lookup_table, base + mid) <= u) {
      lo = mid;
    }
    else {
      hi = mid;
    }
  }
  const float c0 = kernel_data_fetch(lookup_table, base + lo);
  const float c1 = kernel_data_fetch(lookup_table, base + lo + 1);
  const float denom = c1 - c0;
  *r_frac = (denom > 1e-12f) ? saturatef((u - c0) / denom) : 0.5f;
  return lo;
}

/* Sample unit aperture procedurally (disk, straight N-gon, or smoothly curved blades) with
 * radial edge_bias shaping and exact analytical area compensation in *r_weight. */
ccl_device float2 camera_sample_aperture_procedural(ccl_constant KernelCamera *cam,
                                                  const float2 rand,
                                                  ccl_private float *r_weight)
{
  const float blades = cam->blades;
  const float edge_bias = cam->edge_bias;
  const float curvature = cam->blade_curvature;
  float weight = 1.0f;

  if (blades == 0.0f || curvature >= 1.0f - 1e-4f) {
    /* Sample unit disk. */
    float2 bokeh = sample_uniform_disk(rand);
    if (edge_bias != 0.0f) {
      const float s = len_squared(bokeh);
      if (s > 1e-12f) {
        const float s_new = camera_aperture_edge_bias_radius_sq(clamp(s, 0.0f, 1.0f), edge_bias);
        bokeh *= sqrtf(s_new / s);
      }
    }
    *r_weight = weight;
    return bokeh;
  }

  /* Sample polygon sector in local bisector-aligned frame before rotation. */
  const float angle = M_PI_F / blades;
  const float ca = cosf(angle);
  const float sa = sinf(angle);
  const float rotation = cam->bladesrotation;

  const float rand_x_clamped = clamp(rand.x, 0.0f, 1.0f - 1e-7f);
  const float corner = floorf(rand_x_clamped * blades);
  const float sector_u = clamp(rand_x_clamped * blades - corner, 0.0f, 1.0f);

  float2 p;
  if (edge_bias == 0.0f) {
    const float u_tri = 1.0f - sqrtf(sector_u);
    const float v_tri = rand.y * (1.0f - u_tri);
    p = make_float2((u_tri + v_tri) * ca, (u_tri - v_tri) * sa);
  }
  else {
    /* Sample sector directly in (squared radial fraction, edge fraction) coordinates so
     * edge_bias shapes radial energy parallel to the aperture blades. */
    const float s_new = camera_aperture_edge_bias_radius_sq(sector_u, edge_bias);
    const float r = sqrtf(s_new);
    p = make_float2(r * ca, r * (2.0f * rand.y - 1.0f) * sa);
  }

  if (curvature > 1e-4f) {
    const float r_p = len(p);
    if (r_p > 1e-6f) {
      const float cos_phi = clamp(p.x / r_p, ca, 1.0f);
      const float scale = 1.0f + curvature * (cos_phi / ca - 1.0f);
      const float area_poly = ca * sa;
      const float area_curved =
          (1.0f - curvature) * (1.0f - curvature) * area_poly +
          2.0f * curvature * (1.0f - curvature) * ca * logf((1.0f + sa) / ca) +
          curvature * curvature * angle;
      p *= scale;
      weight = (area_poly * scale * scale) / max(area_curved, 1e-6f);
    }
  }

  const float rot = rotation + corner * 2.0f * angle;
  const float cr = cosf(rot);
  const float sr = sinf(rot);

  *r_weight = weight;
  return make_float2(cr * p.x - sr * p.y, sr * p.x + cr * p.y);
}

ccl_device float2 camera_sample_aperture(ccl_constant KernelCamera *cam, const float2 rand)
{
  float unused_weight = 1.0f;
  float2 bokeh = camera_sample_aperture_procedural(cam, rand, &unused_weight);

  /* anamorphic lens bokeh */
  bokeh.x *= cam->inv_aperture_ratio;

  return bokeh;
}

/* Sample custom bokeh image via precomputed 2D CDF in lookup_table, returning position in
 * [-1, 1]^2 (rotated by bokeh_rotation) and normalized RGB aperture tint in *r_tint. */
ccl_device float2 camera_sample_aperture_image(KernelGlobals kg,
                                               ccl_constant KernelCamera *cam,
                                               const float2 rand,
                                               ccl_private Spectrum *r_tint)
{
  const int offset = cam->bokeh_table_offset;
  const int w = cam->bokeh_image_width;
  const int h = cam->bokeh_image_height;

  float ry = 0.5f;
  const int iy = camera_cdf_sample_1d(kg, offset, h, rand.y, &ry);

  const int cond_base = offset + (h + 1) + iy * (w + 1);
  float rx = 0.5f;
  const int ix = camera_cdf_sample_1d(kg, cond_base, w, rand.x, &rx);

  float2 bokeh = make_float2(2.0f * ((float(ix) + rx) / float(w)) - 1.0f,
                             2.0f * ((float(iy) + ry) / float(h)) - 1.0f);

  if (cam->bokeh_rotation != 0.0f) {
    const float cr = cosf(cam->bokeh_rotation);
    const float sr = sinf(cam->bokeh_rotation);
    bokeh = make_float2(cr * bokeh.x - sr * bokeh.y, sr * bokeh.x + cr * bokeh.y);
  }

  if (cam->bokeh_image_has_color != 0) {
    const int color_base = offset + (h + 1) + h * (w + 1) + (iy * w + ix) * 3;
    const float r = kernel_data_fetch(lookup_table, color_base + 0);
    const float g = kernel_data_fetch(lookup_table, color_base + 1);
    const float b = kernel_data_fetch(lookup_table, color_base + 2);
    *r_tint = make_float3(r, g, b);
  }
  else {
    *r_tint = one_spectrum();
  }

  return bokeh;
}

/* Sample full optical aperture (image CDF or curved procedural), then apply off-axis cat's eye
 * vignetting warp, Petzval tangential swirl astigmatism, and anamorphic squeeze. */
ccl_device float2 camera_sample_aperture_optical(KernelGlobals kg,
                                                 ccl_constant KernelCamera *cam,
                                                 const float2 rand,
                                                 const float2 sensor_uv,
                                                 ccl_private Spectrum *r_weight)
{
  const bool has_bokeh_image = (cam->bokeh_table_offset >= 0 && cam->bokeh_image_width > 0 &&
                                cam->bokeh_image_height > 0);
#ifndef __KERNEL_GPU__
  const bool can_fetch_bokeh = has_bokeh_image && (kg != nullptr);
#else
  const bool can_fetch_bokeh = has_bokeh_image;
#endif

  float2 bokeh;
  Spectrum weight;
  if (can_fetch_bokeh) {
    bokeh = camera_sample_aperture_image(kg, cam, rand, &weight);
  }
  else {
    float proc_weight = 1.0f;
    bokeh = camera_sample_aperture_procedural(cam, rand, &proc_weight);
    weight = make_spectrum(proc_weight);
  }

  const float r_img = len(sensor_uv);
  if (r_img > 1e-6f) {
    const float2 radial_dir = sensor_uv / r_img;
    const float2 tangent_dir = make_float2(-radial_dir.y, radial_dir.x);

    const float catseye = cam->catseye_amount;
    if (catseye > 0.0f) {
      /* Clamp half-separation h strictly below 1 so the pupil remains valid even outside the
       * camera frame (e.g., viewport passepartout). */
      const float h = min(catseye * r_img, 0.95f);
      if (h > 1e-5f) {
        const float pu = dot(bokeh, radial_dir);
        const float pv = clamp(dot(bokeh, tangent_dir), -1.0f, 1.0f);

        const float one_minus_h2 = 1.0f - h * h;
        const float s = sqrtf(one_minus_h2);
        const float v = pv * s;
        const float denom = safe_sqrtf(1.0f - v * v) + h;
        const float scale_u = (one_minus_h2 * safe_sqrtf(1.0f - pv * pv)) / denom;
        const float u = pu * scale_u + h;

        bokeh = u * radial_dir + v * tangent_dir;
        weight *= (s * scale_u);
      }
    }

    if (cam->swirl_amount != 0.0f) {
      /* Area-preserving (det = 1) Petzval tangential astigmatism warp. */
      const float gamma = expf(0.65f * cam->swirl_amount * min(r_img * r_img, 2.0f));
      const float pr = dot(bokeh, radial_dir);
      const float pt = dot(bokeh, tangent_dir);
      bokeh = (pr / gamma) * radial_dir + (pt * gamma) * tangent_dir;
    }
  }

  /* anamorphic lens bokeh */
  bokeh.x *= cam->inv_aperture_ratio;

  *r_weight = weight;
  return bokeh;
}

ccl_device Spectrum camera_sample_perspective(KernelGlobals kg,
                                              const float2 raster_xy,
                                              const float2 rand_lens,
                                              ccl_private Ray *ray)
{
  /* create ray form raster position */
  const ProjectionTransform rastertocamera = kernel_data.cam.rastertocamera;
  const float3 raster = make_float3(raster_xy);
  float3 Pcamera = transform_perspective(&rastertocamera, raster);

  if (kernel_data.cam.have_perspective_motion) {
    /* TODO(sergey): Currently we interpolate projected coordinate which
     * gives nice looking result and which is simple, but is in fact a bit
     * different comparing to constructing projective matrix from an
     * interpolated field of view.
     */
    if (ray->time < 0.5f) {
      const ProjectionTransform rastertocamera_pre = kernel_data.cam.perspective_pre;
      const float3 Pcamera_pre = transform_perspective(&rastertocamera_pre, raster);
      Pcamera = interp(Pcamera_pre, Pcamera, ray->time * 2.0f);
    }
    else {
      const ProjectionTransform rastertocamera_post = kernel_data.cam.perspective_post;
      const float3 Pcamera_post = transform_perspective(&rastertocamera_post, raster);
      Pcamera = interp(Pcamera, Pcamera_post, (ray->time - 0.5f) * 2.0f);
    }
  }

  float3 P = zero_float3();
  float3 D = Pcamera;
  const float2 sensor_uv = (kernel_data.cam.catseye_inv_radius > 0.0f && fabsf(D.z) > 1e-6f) ?
                               make_float2(D.x, D.y) * (kernel_data.cam.catseye_inv_radius / D.z) :
                               zero_float2();
  Spectrum throughput = make_spectrum(
      camera_optical_vignetting_weight(kernel_data.cam.optical_vignetting, sensor_uv));

  /* modify ray for depth of field */
  const float aperturesize = kernel_data.cam.aperturesize;

  if (aperturesize > 0.0f) {
    /* sample point on aperture */
    Spectrum aperture_weight = one_spectrum();
    const float2 lens_uv = camera_sample_aperture_optical(
                               kg, &kernel_data.cam, rand_lens, sensor_uv, &aperture_weight) *
                           aperturesize;
    throughput *= aperture_weight;

    /* compute point on plane of focus */
    const float ft = kernel_data.cam.focaldistance / D.z;
    const float3 Pfocus = D * ft;

    /* update ray for effect of lens */
    P = make_float3(lens_uv);
    D = normalize(Pfocus - P);
  }

  /* transform ray from camera to world */
  Transform cameratoworld = kernel_data.cam.cameratoworld;

  if (kernel_data.cam.num_motion_steps) {
    transform_motion_array_interpolate(&cameratoworld,
                                       kernel_data_array(camera_motion),
                                       kernel_data.cam.num_motion_steps,
                                       ray->time);
  }

  P = transform_point(&cameratoworld, P);
  D = normalize(transform_direction(&cameratoworld, D));

  const bool use_stereo = kernel_data.cam.interocular_offset != 0.0f;
  if (!use_stereo) {
    /* No stereo */
    ray->P = P;
    ray->D = D;

#ifdef __RAY_DIFFERENTIALS__
    const float3 Dcenter = transform_direction(&cameratoworld, Pcamera);
    const float3 Dcenter_normalized = normalize(Dcenter);

    /* TODO: can this be optimized to give compact differentials directly? */
    ray->dP = differential_zero_compact();
    differential3 dD;
    dD.dx = normalize(Dcenter + make_float3(kernel_data.cam.dx)) - Dcenter_normalized;
    dD.dy = normalize(Dcenter + make_float3(kernel_data.cam.dy)) - Dcenter_normalized;
    ray->dD = differential_make_compact(dD) * kernel_data.cam.differential_scale;
#endif
  }
  else {
    /* Spherical stereo */
    spherical_stereo_transform(&kernel_data.cam, &P, &D);
    ray->P = P;
    ray->D = D;

#ifdef __RAY_DIFFERENTIALS__
    /* Ray differentials, computed from scratch using the raster coordinates
     * because we don't want to be affected by depth of field. We compute
     * ray origin and direction for the center and two neighboring pixels
     * and simply take their differences. */
    const float3 Pnostereo = transform_point(&cameratoworld, zero_float3());

    float3 Pcenter = Pnostereo;
    float3 Dcenter = Pcamera;
    Dcenter = normalize(transform_direction(&cameratoworld, Dcenter));
    spherical_stereo_transform(&kernel_data.cam, &Pcenter, &Dcenter);

    float3 Px = Pnostereo;
    float3 Dx = transform_perspective(&rastertocamera,
                                      make_float3(raster.x + 1.0f, raster.y, 0.0f));
    Dx = normalize(transform_direction(&cameratoworld, Dx));
    spherical_stereo_transform(&kernel_data.cam, &Px, &Dx);

    differential3 dP;
    differential3 dD;

    dP.dx = Px - Pcenter;
    dD.dx = Dx - Dcenter;

    float3 Py = Pnostereo;
    float3 Dy = transform_perspective(&rastertocamera,
                                      make_float3(raster.x, raster.y + 1.0f, 0.0f));
    Dy = normalize(transform_direction(&cameratoworld, Dy));
    spherical_stereo_transform(&kernel_data.cam, &Py, &Dy);

    dP.dy = Py - Pcenter;
    dD.dy = Dy - Dcenter;
    ray->dD = differential_make_compact(dD) * kernel_data.cam.differential_scale;
    ray->dP = differential_make_compact(dP) * kernel_data.cam.differential_scale;
#endif
  }

  /* clipping */
  const float z_inv = 1.0f / normalize(Pcamera).z;
  const float nearclip = kernel_data.cam.nearclip * z_inv;
  ray->P += nearclip * ray->D;
  ray->dP += nearclip * ray->dD;
  ray->tmin = 0.0f;
  ray->tmax = kernel_data.cam.cliplength * z_inv;

  return throughput;
}

/* Orthographic Camera */
ccl_device Spectrum camera_sample_orthographic(KernelGlobals kg,
                                               const float2 raster_xy,
                                               const float2 rand_lens,
                                               ccl_private Ray *ray)
{
  /* create ray form raster position */
  const ProjectionTransform rastertocamera = kernel_data.cam.rastertocamera;
  const float3 Pcamera = transform_perspective(&rastertocamera, make_float3(raster_xy));

  float3 P;
  float3 D = make_float3(0.0f, 0.0f, 1.0f);
  const float2 sensor_uv = make_float2(Pcamera.x, Pcamera.y) * kernel_data.cam.catseye_inv_radius;
  Spectrum throughput = make_spectrum(
      camera_optical_vignetting_weight(kernel_data.cam.optical_vignetting, sensor_uv));

  /* modify ray for depth of field */
  const float aperturesize = kernel_data.cam.aperturesize;

  if (aperturesize > 0.0f) {
    /* sample point on aperture */
    Spectrum aperture_weight = one_spectrum();
    const float2 lens_uv = camera_sample_aperture_optical(
                               kg, &kernel_data.cam, rand_lens, sensor_uv, &aperture_weight) *
                           aperturesize;
    throughput *= aperture_weight;

    /* compute point on plane of focus */
    const float3 Pfocus = D * kernel_data.cam.focaldistance;

    /* Update ray for effect of lens */
    const float3 lens_uvw = make_float3(lens_uv);

    D = normalize(Pfocus - lens_uvw);
    /* Compute position the ray will be if it traveled until it intersected the near clip plane.
     * This allows for correct DOF while allowing near clipping. */
    P = Pcamera + lens_uvw + (D * (kernel_data.cam.nearclip / D.z));
  }
  else {
    P = Pcamera + make_float3(0.0f, 0.0f, kernel_data.cam.nearclip);
  }
  /* transform ray from camera to world */
  Transform cameratoworld = kernel_data.cam.cameratoworld;

  if (kernel_data.cam.num_motion_steps) {
    transform_motion_array_interpolate(&cameratoworld,
                                       kernel_data_array(camera_motion),
                                       kernel_data.cam.num_motion_steps,
                                       ray->time);
  }

  ray->P = transform_point(&cameratoworld, P);
  ray->D = normalize(transform_direction(&cameratoworld, D));

#ifdef __RAY_DIFFERENTIALS__
  /* ray differential */
  differential3 dP;
  dP.dx = make_float3(kernel_data.cam.dx);
  dP.dy = make_float3(kernel_data.cam.dy);

  ray->dP = differential_make_compact(dP) * kernel_data.cam.differential_scale;
  ray->dD = differential_zero_compact();
#endif

  /* clipping */
  ray->tmin = 0.0f;
  ray->tmax = kernel_data.cam.cliplength;

  return throughput;
}

/* Custom Camera */

ccl_device_inline void camera_sample_to_ray(ccl_constant KernelCamera *cam,
                                            const ccl_global DecomposedTransform *cam_motion,
                                            float3 P,
                                            float3 D,
#ifdef __RAY_DIFFERENTIALS__
                                            float3 Pcenter,
                                            float3 Dcenter,
                                            float3 Px,
                                            float3 Dx,
                                            float3 Py,
                                            float3 Dy,
#endif
                                            ccl_private Ray *ray)
{
  /* Transform the ray from camera to world. */
  Transform cameratoworld = cam->cameratoworld;

  if (cam->num_motion_steps) {
    transform_motion_array_interpolate(
        &cameratoworld, cam_motion, cam->num_motion_steps, ray->time);
  }

  /* Stereo transform */
  const bool use_stereo = cam->interocular_offset != 0.0f;
  if (use_stereo) {
    spherical_stereo_transform(cam, &P, &D);
  }

  P = transform_point(&cameratoworld, P);
  D = normalize(transform_direction(&cameratoworld, D));

  ray->P = P;
  ray->D = D;

#ifdef __RAY_DIFFERENTIALS__
  if (use_stereo) {
    spherical_stereo_transform(cam, &Pcenter, &Dcenter);
    spherical_stereo_transform(cam, &Px, &Dx);
    spherical_stereo_transform(cam, &Py, &Dy);

    differential3 dP;
    Pcenter = transform_point(&cameratoworld, Pcenter);
    dP.dx = transform_point(&cameratoworld, Px) - Pcenter;
    dP.dy = transform_point(&cameratoworld, Py) - Pcenter;
    ray->dP = differential_make_compact(dP) * cam->differential_scale;
  }
  else {
    ray->dP = differential_zero_compact();
  }

  differential3 dD;
  Dcenter = normalize(transform_direction(&cameratoworld, Dcenter));
  dD.dx = normalize(transform_direction(&cameratoworld, Dx)) - Dcenter;
  dD.dy = normalize(transform_direction(&cameratoworld, Dy)) - Dcenter;
  ray->dD = differential_make_compact(dD) * cam->differential_scale;
#endif

  /* clipping */
  const float nearclip = cam->nearclip;
  ray->P += nearclip * ray->D;
  ray->dP += nearclip * ray->dD;
  ray->tmin = 0.0f;
  ray->tmax = cam->cliplength;
}

ccl_device_inline Spectrum camera_sample_custom(KernelGlobals kg,
                                                ccl_constant KernelCamera *cam,
                                                const ccl_global DecomposedTransform *cam_motion,
                                                const float2 raster,
                                                const float2 rand_lens,
                                                ccl_private Ray *ray,
                                                ccl_private int &r_cache_miss)
{
#ifdef WITH_OSL
  /* Transform raster position to camera space. */
  const ProjectionTransform rastertocamera = cam->rastertocamera;
  float3 sensor = transform_perspective(&rastertocamera, make_float3(raster.x, raster.y, 0.0f));
  float3 dSdx = transform_perspective_direction(&rastertocamera, make_float3(1.0f, 0.0f, 0.0f));
  float3 dSdy = transform_perspective_direction(&rastertocamera, make_float3(0.0f, 1.0f, 0.0f));

  ShaderDataTinyStorage sd_storage = {};
  ccl_private ShaderData *sd = AS_SHADER_DATA(&sd_storage);
  sd->object = OBJECT_NONE;
  sd->prim = PRIM_NONE;
  sd->shader = SHADER_NONE;
  sd->type = PRIMITIVE_NONE;
  sd->runtime_flag = 0;
  sd->shader_flag = 0;

  /* Execute OSL shader to sample position, direction and transmission. */
  packed_float3 P, dPdx, dPdy, D, dDdx, dDdy, throughput;
  r_cache_miss = false;
  throughput = osl_eval_camera(
      kg, sd, sensor, dSdx, dSdy, rand_lens, P, dPdx, dPdy, D, dDdx, dDdy);
  if (sd->runtime_flag & SR_CACHE_MISS) {
    r_cache_miss = true;
    return zero_spectrum();
  }
  /* Zero throughput indicates failed sampling. */
  if (is_zero(throughput)) {
    return zero_spectrum();
  }

  camera_sample_to_ray(cam,
                       cam_motion,
                       P,
                       D,
#  ifdef __RAY_DIFFERENTIALS__
                       P,
                       D,
                       P + dPdx,
                       D + dDdx,
                       P + dPdy,
                       D + dDdy,
#  endif
                       ray);

  return throughput;
#else
  (void)kg;
  (void)cam;
  (void)cam_motion;
  (void)raster;
  (void)rand_lens;
  (void)ray;
  (void)r_cache_miss;
  return zero_spectrum();
#endif
}

/* Panorama Camera */

ccl_device_inline float3 camera_panorama_direction(ccl_constant KernelCamera *cam,
                                                   const float x,
                                                   const float y)
{
  const ProjectionTransform rastertocamera = cam->rastertocamera;
  const float3 Pcamera = transform_perspective(&rastertocamera, make_float3(x, y, 0.0f));
  return panorama_to_direction(cam, Pcamera.x, Pcamera.y);
}

ccl_device_inline Spectrum camera_sample_panorama_ray(
    ccl_constant KernelCamera *cam,
    const ccl_global DecomposedTransform *cam_motion,
    const float2 raster,
    const float2 rand_lens,
    const float2 aperture_sample,
    const Spectrum aperture_weight,
    ccl_private Ray *ray)
{
  (void)rand_lens;
  /* Create ray from raster position. */
  float3 P = zero_float3();
  float3 D = camera_panorama_direction(cam, raster.x, raster.y);

#ifdef __RAY_DIFFERENTIALS__
  /* Ray differentials, computed from scratch using the raster coordinates
   * because we don't want to be affected by depth of field. We compute
   * ray origin and direction for the center and two neighboring pixels
   * and simply take their differences. */
  float3 Dcenter = D;
  float3 Dx = camera_panorama_direction(cam, raster.x + 1.0f, raster.y);
  float3 Dy = camera_panorama_direction(cam, raster.x, raster.y + 1.0f);
#endif

  /* Here, zero indicates failed sampling, e.g. when the raster position is outside
   * the fisheye lens. */
  if (is_zero(D)) {
    return zero_spectrum();
  }

  /* Perform depth-of-field sampling. */
  const float aperturesize = cam->aperturesize;
  Spectrum throughput = one_spectrum();

  if (aperturesize > 0.0f) {
    /* Sample a point on the aperture. */
    const float2 lens_uv = aperture_sample * aperturesize;
    throughput = aperture_weight;

    /* Compute the intersection of the original ray with the focal plane. */
    const float3 Dfocus = normalize(D);
    const float3 Pfocus = Dfocus * cam->focaldistance;

    /* Calculate orthonormal coordinate system perpendicular to Dfocus. */
    const float3 U = normalize(make_float3(1.0f, 0.0f, 0.0f) - Dfocus.x * Dfocus);
    const float3 V = normalize(cross(Dfocus, U));

    /* Compute new ray by shifting its origin (to account for aperture position) and
     * setting its direction to meet the original ray at the focal plane. */
    P = U * lens_uv.x + V * lens_uv.y;
    D = normalize(Pfocus - P);
  }

  camera_sample_to_ray(cam,
                       cam_motion,
                       P,
                       D,
#ifdef __RAY_DIFFERENTIALS__
                       zero_float3(),
                       Dcenter,
                       zero_float3(),
                       Dx,
                       zero_float3(),
                       Dy,
#endif
                       ray);

  return throughput;
}

ccl_device_inline Spectrum camera_sample_panorama(ccl_constant KernelCamera *cam,
                                                  const ccl_global DecomposedTransform *cam_motion,
                                                  const float2 raster,
                                                  const float2 rand_lens,
                                                  ccl_private Ray *ray)
{
  float proc_weight = 1.0f;
  float2 aperture_sample = zero_float2();
  if (cam->aperturesize > 0.0f) {
    aperture_sample = camera_sample_aperture_procedural(cam, rand_lens, &proc_weight);
    aperture_sample.x *= cam->inv_aperture_ratio;
  }
  return camera_sample_panorama_ray(
      cam, cam_motion, raster, rand_lens, aperture_sample, make_spectrum(proc_weight), ray);
}

ccl_device_inline Spectrum camera_sample_panorama_kg(
    KernelGlobals kg,
    ccl_constant KernelCamera *cam,
    const ccl_global DecomposedTransform *cam_motion,
    const float2 raster,
    const float2 rand_lens,
    ccl_private Ray *ray)
{
  Spectrum aperture_weight = one_spectrum();
  float2 aperture_sample = zero_float2();
  if (cam->aperturesize > 0.0f) {
    aperture_sample = camera_sample_aperture_optical(
        kg, cam, rand_lens, zero_float2(), &aperture_weight);
  }
  return camera_sample_panorama_ray(
      cam, cam_motion, raster, rand_lens, aperture_sample, aperture_weight, ray);
}

/* Common */

/* Generates an outgoing camera ray for the given raster position and random inputs.
 * Returns camera sensitivity (used to initialize path throughput). */
ccl_device_inline Spectrum camera_sample(KernelGlobals kg,
                                         const int x,
                                         const int y,
                                         const float2 filter_uv,
                                         const float time,
                                         const float2 lens_uv,
                                         ccl_private Ray *ray,
                                         ccl_private int &r_cache_miss)
{
  float2 raster = make_float2(x, y);

  /* pixel filter */
  if (kernel_data.integrator.pixel_jitter.x == FLT_MAX) {
    const int filter_table_offset = kernel_data.tables.filter_table_offset;
    raster.x += lookup_table_read(kg, filter_uv.x, filter_table_offset, FILTER_TABLE_SIZE);
    raster.y += lookup_table_read(kg, filter_uv.y, filter_table_offset, FILTER_TABLE_SIZE);
  }
  else {
    raster += -kernel_data.integrator.pixel_jitter;
  }

  /* motion blur */
  if (kernel_data.cam.shuttertime == -1.0f) {
    ray->time = 0.5f;
  }
  else {
    /* TODO(sergey): Such lookup is unneeded when there's rolling shutter
     * effect in use but rolling shutter duration is set to 0.0.
     */
    const int shutter_table_offset = kernel_data.cam.shutter_table_offset;
    ray->time = lookup_table_read(kg, time, shutter_table_offset, SHUTTER_TABLE_SIZE);
    /* TODO(sergey): Currently single rolling shutter effect type only
     * where scan-lines are acquired from top to bottom and whole scan-line
     * is acquired at once (no delay in acquisition happens between pixels
     * of single scan-line).
     *
     * Might want to support more models in the future.
     */
    if (kernel_data.cam.rolling_shutter_type) {
      /* Time corresponding to a fully rolling shutter only effect:
       * top of the frame is time 0.0, bottom of the frame is time 1.0.
       */
      const float time = 1.0f - (float)y / kernel_data.cam.height;
      const float duration = kernel_data.cam.rolling_shutter_duration;
      if (duration != 0.0f) {
        /* This isn't fully physical correct, but lets us to have simple
         * controls in the interface. The idea here is basically sort of
         * linear interpolation between how much rolling shutter effect
         * exist on the frame and how much of it is a motion blur effect.
         */
        ray->time = (ray->time - 0.5f) * duration;
        ray->time += (time - 0.5f) * (1.0f - duration) + 0.5f;
      }
      else {
        ray->time = time;
      }
    }
  }

  /* sample */
  r_cache_miss = false;
  if (kernel_data.cam.type == CAMERA_PERSPECTIVE) {
    return camera_sample_perspective(kg, raster, lens_uv, ray);
  }
  if (kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    return camera_sample_orthographic(kg, raster, lens_uv, ray);
  }
  if (kernel_data.cam.type == CAMERA_PANORAMA) {
    const ccl_global DecomposedTransform *cam_motion = kernel_data_array(camera_motion);
    return camera_sample_panorama_kg(kg, &kernel_data.cam, cam_motion, raster, lens_uv, ray);
  }
  if (kernel_data.cam.type == CAMERA_CUSTOM) {
    const ccl_global DecomposedTransform *cam_motion = kernel_data_array(camera_motion);
    return camera_sample_custom(
        kg, &kernel_data.cam, cam_motion, raster, lens_uv, ray, r_cache_miss);
  }
  kernel_assert(false);
  return zero_spectrum();
}

/* Utilities */

ccl_device_inline float3 camera_position(KernelGlobals kg)
{
  const Transform cameratoworld = kernel_data.cam.cameratoworld;
  return make_float3(cameratoworld.x.w, cameratoworld.y.w, cameratoworld.z.w);
}

ccl_device_inline float camera_distance(KernelGlobals kg, const float3 P)
{
  const Transform cameratoworld = kernel_data.cam.cameratoworld;
  const float3 camP = make_float3(cameratoworld.x.w, cameratoworld.y.w, cameratoworld.z.w);

  if (kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    const float3 camD = make_float3(cameratoworld.x.z, cameratoworld.y.z, cameratoworld.z.z);
    return fabsf(dot((P - camP), camD));
  }
  return len(P - camP);
}

ccl_device_inline float camera_z_depth(KernelGlobals kg, const float3 P)
{
  if (kernel_data.cam.type == CAMERA_PERSPECTIVE || kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    const Transform worldtocamera = kernel_data.cam.worldtocamera;
    return transform_point(&worldtocamera, P).z;
  }
  const Transform cameratoworld = kernel_data.cam.cameratoworld;
  const float3 camP = make_float3(cameratoworld.x.w, cameratoworld.y.w, cameratoworld.z.w);
  return len(P - camP);
}

ccl_device_inline float3 camera_direction_from_point(KernelGlobals kg, const float3 P)
{
  const Transform cameratoworld = kernel_data.cam.cameratoworld;

  if (kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    const float3 camD = make_float3(cameratoworld.x.z, cameratoworld.y.z, cameratoworld.z.z);
    return -camD;
  }
  const float3 camP = make_float3(cameratoworld.x.w, cameratoworld.y.w, cameratoworld.z.w);
  return normalize(camP - P);
}

ccl_device_inline float3 camera_world_to_ndc(KernelGlobals kg,
                                             ccl_private ShaderData *sd,
                                             float3 P)
{
  if (kernel_data.cam.type == CAMERA_PERSPECTIVE || kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    /* perspective / ortho */
    if (sd->object == PRIM_NONE && kernel_data.cam.type == CAMERA_PERSPECTIVE) {
      P += camera_position(kg);
    }

    const ProjectionTransform tfm = kernel_data.cam.worldtondc;
    return transform_perspective(&tfm, P);
  }
  /* panorama or custom */
  const Transform tfm = kernel_data.cam.worldtocamera;

  if (sd->object != OBJECT_NONE) {
    P = normalize(transform_point(&tfm, P));
  }
  else {
    P = normalize(transform_direction(&tfm, P));
  }

  if (kernel_data.cam.type == CAMERA_PANORAMA) {
    return make_float3(direction_to_panorama(&kernel_data.cam, P));
  }
  /* TODO: Fall back to camera coordinates until we have inverse mappings for custom cameras. */
  return P;
}

/* Motion vector for motion pass */

ccl_device_forceinline float4 camera_motion_vector(KernelGlobals kg,
                                                   float3 motion_center,
                                                   float3 motion_pre,
                                                   float3 motion_post)
{
  Transform tfm;

  /* camera motion, for perspective/orthographic motion.pre/post will be a
   * world-to-raster matrix, for panorama it's world-to-camera, for custom
   * we fall back to the world position until we have inverse mapping for it */
  if (kernel_data.cam.type == CAMERA_CUSTOM) {
    /* TODO: Custom cameras don't have inverse mappings yet, so we fall back to
     * camera-space vectors here for now. */
    tfm = kernel_data.cam.worldtocamera;
    motion_center = normalize(transform_point(&tfm, motion_center));

    tfm = kernel_data.cam.motion_pass_pre;
    motion_pre = normalize(transform_point(&tfm, motion_pre));

    tfm = kernel_data.cam.motion_pass_post;
    motion_post = normalize(transform_point(&tfm, motion_post));
  }
  else if (kernel_data.cam.type != CAMERA_PANORAMA) {
    /* Perspective and orthographics camera use the world-to-raster matrix. */
    ProjectionTransform projection = kernel_data.cam.worldtoraster;
    motion_center = transform_perspective(&projection, motion_center);

    projection = kernel_data.cam.perspective_pre;
    motion_pre = transform_perspective(&projection, motion_pre);

    projection = kernel_data.cam.perspective_post;
    motion_post = transform_perspective(&projection, motion_post);
  }
  else {
    /* Panorama cameras have their own inverse mappings. */
    tfm = kernel_data.cam.worldtocamera;
    motion_center = normalize(transform_point(&tfm, motion_center));
    motion_center = make_float3(direction_to_panorama(&kernel_data.cam, motion_center));
    motion_center.x *= kernel_data.cam.width;
    motion_center.y *= kernel_data.cam.height;

    tfm = kernel_data.cam.motion_pass_pre;
    motion_pre = normalize(transform_point(&tfm, motion_pre));
    motion_pre = make_float3(direction_to_panorama(&kernel_data.cam, motion_pre));
    motion_pre.x *= kernel_data.cam.width;
    motion_pre.y *= kernel_data.cam.height;

    tfm = kernel_data.cam.motion_pass_post;
    motion_post = normalize(transform_point(&tfm, motion_post));
    motion_post = make_float3(direction_to_panorama(&kernel_data.cam, motion_post));
    motion_post.x *= kernel_data.cam.width;
    motion_post.y *= kernel_data.cam.height;
  }

  motion_pre = motion_pre - motion_center;
  motion_post = motion_center - motion_post;

  return make_float4(motion_pre.x, motion_pre.y, motion_post.x, motion_post.y);
}

ccl_device_forceinline float4 camera_motion_vector_direction(KernelGlobals kg,
                                                             const float3 P,
                                                             const float3 D)
{
  Transform tfm;
  float3 motion_center;
  float3 motion_pre;
  float3 motion_post;

  /* Camera motion, for perspective/orthographic motion.pre/post will be a
   * world-to-raster matrix, for panorama it's world-to-camera, for custom
   * we fall back to the world position until we have inverse mapping for it */
  if (kernel_data.cam.type == CAMERA_CUSTOM) {
    /* TODO: Custom cameras don't have inverse mappings yet, so we fall back to
     * camera-space vectors here for now. */
    tfm = kernel_data.cam.worldtocamera;
    motion_center = normalize(transform_direction(&tfm, D));

    tfm = kernel_data.cam.motion_pass_pre;
    motion_pre = normalize(transform_direction(&tfm, D));

    tfm = kernel_data.cam.motion_pass_post;
    motion_post = normalize(transform_direction(&tfm, D));
  }
  else if (kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) {
    /* For one orthographic camera matrix, all rays meet at the same point at infinity. When
     * rotating the camera, the motion vectors become infinite. To get reasonable values for both
     * translation/zoom and rotation, we use points far away:
     * - Rotation produces very large motion vectors pointing to outside the image, leading to
     * rejection of the history.
     * - Translation/zoom produce valid background motion vectors. */
    float3 point_far = P + D * 1e4f;

    ProjectionTransform projection = kernel_data.cam.worldtoraster;
    motion_center = transform_perspective(&projection, point_far);

    projection = kernel_data.cam.perspective_pre;
    motion_pre = transform_perspective(&projection, point_far);

    projection = kernel_data.cam.perspective_post;
    motion_post = transform_perspective(&projection, point_far);
  }
  else if (kernel_data.cam.type != CAMERA_PANORAMA) {
    /* Perspective and orthographics camera use the world-to-raster matrix. */
    ProjectionTransform projection = kernel_data.cam.worldtoraster;
    motion_center = transform_perspective_direction(&projection, D);

    projection = kernel_data.cam.perspective_pre;
    motion_pre = transform_perspective_direction(&projection, D);

    projection = kernel_data.cam.perspective_post;
    motion_post = transform_perspective_direction(&projection, D);
  }
  else {
    /* Panorama cameras have their own inverse mappings. */
    tfm = kernel_data.cam.worldtocamera;
    motion_center = normalize(transform_direction(&tfm, D));
    motion_center = make_float3(direction_to_panorama(&kernel_data.cam, motion_center));
    motion_center.x *= kernel_data.cam.width;
    motion_center.y *= kernel_data.cam.height;

    tfm = kernel_data.cam.motion_pass_pre;
    motion_pre = normalize(transform_direction(&tfm, D));
    motion_pre = make_float3(direction_to_panorama(&kernel_data.cam, motion_pre));
    motion_pre.x *= kernel_data.cam.width;
    motion_pre.y *= kernel_data.cam.height;

    tfm = kernel_data.cam.motion_pass_post;
    motion_post = normalize(transform_direction(&tfm, D));
    motion_post = make_float3(direction_to_panorama(&kernel_data.cam, motion_post));
    motion_post.x *= kernel_data.cam.width;
    motion_post.y *= kernel_data.cam.height;
  }

  motion_pre = motion_pre - motion_center;
  motion_post = motion_center - motion_post;

  return make_float4(motion_pre.x, motion_pre.y, motion_post.x, motion_post.y);
}

CCL_NAMESPACE_END
