# T1_e35 — paquete de despliegue

- **Modelo:** R1 (sin estado) (Diffusion Policy, `relative_ee`).
- **Corrida:** `train_real_v8v9fd_R1_relative_ee_e150`.
- **Época:** 35.
- **Dataset:** `datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06.zarr`.
- **Validación:** 48 demos (`_2026-12-06_val_episodes.json`).
- **Estado:** none.
- **Auto-stop de la Jetson:** 0,60 × 5 (no se toca).

**Robot:** ensayos exploratorios el 2026-12-07 (fuera del análisis formal). Offline, 48 demos con la ruta de la Jetson
y auto-stop 0,60 × 5: 9 / 9 / 11 fallas (semillas 0/1/2). Detalle en `experiments/replay_v8v9fd_T1_T3/README.md`.

Origen: `visuomotor_core/outputs/train_real_v8v9fd_R1_relative_ee_e150/checkpoints/epoch_35` (pesos y `config.json`) y el `training_meta.json`
de la corrida. Verificar con `sha256sum -c SHA256SUMS`.
