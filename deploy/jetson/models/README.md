# Modelos de la campaña de evaluación en el robot (2026-12-14)

Una carpeta por modelo, montada en la Jetson como `/ros_ws/models/<ID>` (`docker-compose.yml`, `./models`). Los pesos
(`model.safetensors`) no van a git (> 100 MB): se copian con `tools/xarm5/real_trials/lab.sh models-sync` y se
comprueban con `SHA256SUMS`. e125 sigue en `deploy/jetson/model` (`/ros_ws/model`) y v7 en `deploy/jetson/model_v7`.

**Ninguno se ha probado en el robot en la campaña formal.** Las fallas son de la reproducción offline de las 48 demos
de validación (`_2026-12-06_val_episodes.json`) con la ruta de la Jetson y auto-stop 0,60 × 5, semillas 0/1/2
(sin parar + prematuras > 1 s; menos es mejor). Las diferencias de 1–2 demos entre los T están dentro del ruido.

| Ola | ID | Configuración | Corrida | Época | `model.safetensors` (sha256) | Fallas offline (s0/s1/s2) |
|---|---|---|---|---|---|---|
| W1 | `T7_e30` | R0 + 5a | `train_real_v8v9fd_R0_5a_relative_ee_e150` | 30 | `b2d31f1df538…` | 8 / 7 / 9 |
| W1 | `T1_e35` | R1 | `train_real_v8v9fd_R1_relative_ee_e150` | 35 | `cecba9b0f559…` | 9 / 9 / 11 |
| W1 | `T3_e35` | R2 | `train_real_v8v9fd_R2_relative_ee_e180` | 35 | `925d7b418992…` | 10 / 9 / 12 |
| W1 | `T4_e40` | R0 | `train_real_v8v9fd_R0_relative_ee_e150` | 40 | `23bc43f80c5d…` | 10 / 11 / 11 |
| W2 | `T2_e30` | R1 + 5a | `train_real_v8v9fd_R1_5a_relative_ee_e150` | 30 | `f7d8d46df3f5…` | 10 / 11 / 14 |
| W2 | `T6_e40` | R2 + 5b | `train_real_v8v9fd_R2_5b_relative_ee_e150` | 40 | `fd92bf2d3c37…` | 11 / 12 / 13 |
| W2 | `T5_e40` | R1 + 5b | `train_real_v8v9fd_R1_5b_relative_ee_e150` | 40 | `fda2673f564d…` | 12 / 11 / 15 |
| W3 | e125 | estado completo, solo v8 | `train_real_v8x5_relative_ee_e400` | 125 | `deploy/jetson/model` | 18 (1 semilla) |
| W3 | v7 | estado completo, v7 | `train_real_v7x5v2_relative_ee_e300` | 200 | `deploy/jetson/model_v7` | no medido en estas 48 demos |

- R0 estado completo, R1 sin estado, R2 dropout de z; 5a geometría auxiliar solo en entrenamiento (no cambia la
  inferencia); 5b nube de puntos de entrada (necesita la profundidad alineada, `align_depth:=true`).
- Origen: T2, T4, T5, T6 y T7, paquetes de `/mnt/wdc/backup_bc/train_dec_v1/deploy_bundles/` (verificados con
  `sha256sum -c` en el WD y después de copiarlos). T1 y T3, `checkpoints/epoch_35` de este PC con el
  `training_meta.json` de su corrida.
- Orden de las olas y reglas: `docs/plans/plan_evaluacion_robot_real.md` §4.3.
- Composición de cada T, su respaldo bibliográfico y tabla resumen: `docs/research/modelos_T.md`.

Uso: `MODEL=T7_e30 tools/xarm5/real_trials/run_trial_fast.sh server-start` (o `server-switch` para cambiar de modelo).
