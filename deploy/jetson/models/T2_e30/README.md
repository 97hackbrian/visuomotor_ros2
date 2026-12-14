# T2_e30 — paquete de despliegue

- **Modelo:** R1 + 5a (T2) (Diffusion Policy, `relative_ee`).
- **Corrida:** `train_real_v8v9fd_R1_5a_relative_ee_e150`.
- **Época:** 30.
- **Dataset:** `/mnt/c84a8630-b635-4424-b498-49c732650b88/visuomotor_ros2/datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr`.
- **Validación:** 48 demos (`_2026-12-06_val_episodes.json`).
- **Observación:** 2 pasos; acción 16 × 9, 8 ejecutados; 10 pasos DDIM.
- **Estado:** none.
- **Auto-stop de la Jetson:** 0,60 × 5 (no se toca).

**Offline:** este modelo no se ha probado en el robot. Los resultados disponibles son la reproducción offline de las 48 demos de validación con la ruta de la Jetson.

## Contenido

- `model.safetensors`, `config.json` y `training_meta.json` (los tres que necesita `lab.sh model-push`).
- `SHA256SUMS`: verificar con `sha256sum -c SHA256SUMS`.
- `replay_report.json`: reproducción offline de la época elegida.

Reproducción offline de las 48 demos, auto-stop 0,60 × 5: s0: 10 fallas (sin parar 2, prematuras 8), parada si para 17.4 mm; s1: 11 fallas (sin parar 2, prematuras 9), parada si para 16.6 mm; s2: 14 fallas (sin parar 4, prematuras 10), parada si para 18.3 mm. Criterio pre-registrado y tabla completa en `experiments/replay_v8v9fd_T2_T7/README.md` y `summary.md`.

## Subir a la Jetson

```bash
tools/xarm5/real_trials/lab.sh model-push /mnt/wdc/backup_bc/train_dec_v1/deploy_bundles/T2_e30 T2_e30
```
