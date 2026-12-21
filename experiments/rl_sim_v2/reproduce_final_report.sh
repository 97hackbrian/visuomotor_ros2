#!/usr/bin/env bash
# Regenera, sin simulación, los valores del análisis de test que reporta informe_final_visuomotor_cd.tex a partir de los
# CSV versionados de experiments/rl_sim_v2/ (evaluación final, validación y registros del entrenamiento), y comprueba
# que coincidan con los del informe (check_reported_values.py y check_other_values.py).
# Uso (desde la raíz del repositorio, dentro del contenedor):
#   docker exec -u 1000 -w /ros visuomotor_ros2 bash experiments/rl_sim_v2/reproduce_final_report.sh
# Escribe en un directorio temporal el análisis completo; solo reescribe los JSON de report_figures/ (mismos valores).
set -euo pipefail
EV=experiments/rl_sim_v2/eval_v1
OUT="$(mktemp -d)"
python3 tools/sim/analyze_rl_eval.py \
  --csv "$EV/base_test/eval_episodes.csv" "$EV/rl_test_derived/eval_episodes_d42_rerun_merged.csv" \
  --split test --reference base_clipxy1.8 --out-dir "$OUT/analysis" > "$OUT/analyze.log" 2>&1
python3 "$EV/report_figures/precision_metrics.py" > "$OUT/precision.log" 2>&1
python3 "$EV/report_figures/data_decisions_sensitivity.py" > "$OUT/sensitivity.log" 2>&1
(cd experiments/rl_sim_v2/eval_2x2_val && python3 analyze_2x2.py > "$OUT/2x2.log" 2>&1)
python3 "$EV/report_figures/check_reported_values.py" "$OUT/analysis"
python3 tools/sim/summarize_rl_training.py --run-dir experiments/rl_sim_v2/train_dppo_v7_sim_v2/train_logs \
  --out-dir "$OUT/train" > "$OUT/train.log" 2>&1
python3 "$EV/report_figures/check_other_values.py" "$OUT/analysis" "$OUT/train"
echo "salida completa en $OUT"
