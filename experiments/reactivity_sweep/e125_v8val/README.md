# Temporal-ensemble reactivity sweep

Comando:

```
python3 tools/xarm5/sweep_temporal_ensemble.py --checkpoint visuomotor_core/outputs/train_real_v8x5_relative_ee_e400/checkpoints/epoch_125 --dataset datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr --n-action-steps 3,2 --seeds 0,1,2 --reference-report visuomotor_core/outputs/train_real_v8x5_relative_ee_e400/replay_e125/replay_report.json --out-dir experiments/reactivity_sweep/e125_v8val
```

Checkpoint: `visuomotor_core/outputs/train_real_v8x5_relative_ee_e400/checkpoints/epoch_125`. Dataset: `datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr`. Episodios: 23 (18 alcanzables). Semillas: [0, 1, 2]. Tiempo: 903 s.

Jerk en m/s^3 (media entre episodios; crudo = comando del ensamble, suavizado = tras la réplica del 1-Euro). t50/t90 desde el primer trozo nuevo.

Comprobaciones: (a) 0.0; (b) 0.0 (passed=True); (c) 1.72e-07.

### n_action_steps = 3

| k | t50 (s) | t90 (s) | jerk raw | jerk smoothed | cmd_err mean (mm) | intent_lag p95 (mm) | stop rate (reach) | premature (reach, total) | stop-to-goal median (reach, mm) | tau* (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.300 | 0.600 | 49.1 | 10.7 | 10.43 | 15.69 | 1.00 | 4 | 16.8 | -0.05 |
| 0.05 | 0.300 | 0.600 | 48.8 | 10.7 | 9.31 | 13.45 | 1.00 | 4 | 16.5 | -0.05 |
| 0.1 | 0.150 | 0.600 | 49.1 | 10.8 | 8.26 | 11.30 | 1.00 | 4 | 16.0 | 0.00 |
| 0.2 | 0.150 | 0.450 | 50.6 | 11.1 | 6.52 | 7.71 | 0.96 | 2 | 14.0 | 0.00 |
| 0.3 | 0.000 | 0.300 | 52.3 | 11.5 | 5.31 | 5.19 | 0.98 | 2 | 14.0 | 0.00 |
| 0.5 | 0.000 | 0.150 | 54.7 | 12.0 | 4.03 | 2.45 | 0.98 | 3 | 14.0 | 0.00 |
| 1 | 0.000 | 0.000 | 56.9 | 12.5 | 3.16 | 0.48 | 0.98 | 3 | 13.5 | 0.00 |
| off | 0.000 | 0.000 | 57.6 | 12.6 | 2.96 | 0.00 | 0.98 | 3 | 13.3 | 0.05 |

### n_action_steps = 2

| k | t50 (s) | t90 (s) | jerk raw | jerk smoothed | cmd_err mean (mm) | intent_lag p95 (mm) | stop rate (reach) | premature (reach, total) | stop-to-goal median (reach, mm) | tau* (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.300 | 0.650 | 15.4 | 3.0 | 10.39 | 16.75 | 0.96 | 3 | 15.8 | -0.05 |
| 0.05 | 0.250 | 0.600 | 18.6 | 3.6 | 9.25 | 14.41 | 0.96 | 3 | 16.0 | 0.00 |
| 0.1 | 0.200 | 0.550 | 26.0 | 5.0 | 8.17 | 12.22 | 0.96 | 4 | 15.5 | 0.00 |
| 0.2 | 0.100 | 0.400 | 39.0 | 7.5 | 6.37 | 8.64 | 0.94 | 2 | 14.3 | 0.00 |
| 0.3 | 0.100 | 0.300 | 46.0 | 8.8 | 5.11 | 6.06 | 0.94 | 2 | 11.3 | 0.00 |
| 0.5 | 0.000 | 0.200 | 50.6 | 9.7 | 3.72 | 3.24 | 0.94 | 2 | 11.6 | 0.00 |
| 1 | 0.000 | 0.100 | 52.8 | 10.2 | 2.63 | 0.94 | 0.94 | 2 | 11.8 | 0.05 |
| off | 0.000 | 0.000 | 54.0 | 10.5 | 2.23 | 0.00 | 0.94 | 2 | 12.0 | 0.05 |
