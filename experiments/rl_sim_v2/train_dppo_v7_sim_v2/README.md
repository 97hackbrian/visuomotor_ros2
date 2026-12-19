# Entrenamiento DPPO `dppo_v7_sim_v2` (practicas-Disc, RTX 4090, N = 3)

- Base: `train_500_dataV7_fixed`. Regiones `train_v2`. Una semilla.
- Corrida: 2026-12-18 13:20:57 -03 → 2026-12-19 12:02:32 -03 (22,7 h), sin reanudaciones.
- Corte: `TRAIN_DEADLINE` 2026-12-19 12:00 (STOP 12:00:12). Última iteración 233 de 300 (5 de calentamiento del crítico).
- Extensión a las 15:00: propuesta y descartada (decisión del usuario, 2026-12-19 ~11:20).
- `last/` (iteración 233): `model.safetensors` sha256
  `3a10c5edb6c62493141d70d024586f5c691ab13c4d0358adcdd28a745e80684a`.
  - Llegó por croc al portátil y pasa `sha256sum -c`.
  - Copia de solo lectura en `visuomotor_core/outputs/dppo_v7_sim_v2_laptop/last/` (fuera de git).
  - `rl_state.pt` se conserva en practicas-Disc para reanudar.
- Código: `f931be0`. El `-dirty` de `run_config.json` viene de `rl_sim_session.sh:92–95`, que mira `git status --porcelain`:
  - solo cuentan resultados sin seguimiento y `experiments/experiments.db`; no hay cambios de código;
  - el `install/` usado coincide archivo a archivo con `f931be0` en `visuomotor_ros2`, `visuomotor_core` y `visuomotor_data_collection`
    (revisión de la sesión de practicas-Disc, 2026-12-19).
- `train_logs/`: CSV, `run_config.json` y registros del supervisor (`*.log` y `*.pdf` fuera de git); `SHA256SUMS` cubre todos.
- `summary/`: salida de `tools/sim/summarize_rl_training.py --run-dir …/train_logs --out-dir …/summary`.
