# T6_e40 — paquete de despliegue

- **Modelo:** R2 + 5b (T6) (Diffusion Policy, `relative_ee`).
- **Corrida:** `train_real_v8v9fd_R2_5b_relative_ee_e150`.
- **Época:** 40.
- **Dataset:** `/mnt/c84a8630-b635-4424-b498-49c732650b88/visuomotor_ros2/datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr`.
- **Validación:** 48 demos (`_2026-12-06_val_episodes.json`).
- **Observación:** 2 pasos; acción 16 × 9, 8 ejecutados; 10 pasos DDIM.
- **Estado:** dropout.
- **Auto-stop de la Jetson:** 0,60 × 5 (no se toca).

**Offline:** este modelo no se ha probado en el robot. Los resultados disponibles son la reproducción offline de las 48 demos de validación con la ruta de la Jetson.

## Contenido

- `model.safetensors`, `config.json` y `training_meta.json` (los tres que necesita `lab.sh model-push`).
- `SHA256SUMS`: verificar con `sha256sum -c SHA256SUMS`.

Reproducción offline de las 48 demos, auto-stop 0,60 × 5. Resultados y comparación en `experiments/replay_v8v9fd_T4_T5_T6/README.md`.

## Subir a la Jetson

```bash
tools/xarm5/real_trials/lab.sh model-push /mnt/wdc/backup_bc/train_dec_v1/deploy_bundles/T6_e40 T6_e40
```
