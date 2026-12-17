# Custom Bokeh Multi-Plateforme (Cycles C++)

## Objectif
Implémenter des formes de bokeh personnalisées directement dans le kernel C++ de Cycles, sans dépendance à OSL, pour une compatibilité native sur :
- Windows, Linux et macOS
- CPU, CUDA, OptiX, HIP (AMD) et Metal (Apple Silicon)

## Fichiers cibles à analyser
- Interface & Données Blender : `source/blender/makesdna/DNA_camera_types.h`, `source/blender/makesrna/intern/rna_camera.c` (ou `.cc`), panneau UI `Depth of Field`.
- Synchronisation Cycles : `intern/cycles/scene/camera.h` et `intern/cycles/scene/camera.cpp`.
- Kernel Cycles : `intern/cycles/kernel/camera/camera.h` et structures associées (`kernel_types.h` / `data_template.h`).

## Plan d'implémentation par étapes
1. **Analyse locale** : vérifier les noms exacts de fichiers et de fonctions dans cette branche de Blender avant toute modification.
2. **Prototype procédural** : ajouter un paramètre simple dans *Depth of Field* (ex. *cat's eye* / vignettage optique) implémenté en C++ pur dans le kernel Cycles.
3. **Bokeh custom par image (CDF 2D)** :
   - Charger une texture d'ouverture en niveaux de gris.
   - Précalculer une CDF 2D plate côté CPU dans `camera.cpp` et l'envoyer au GPU sous forme de buffer.
   - Utiliser la CDF 2D pour l'importance sampling de `(lens_u, lens_v)` dans `camera_sample_perspective`.
