#!/usr/bin/env bash
# Corre en el host (tmux). Espera el fin de la prueba con GUI del lazo de octubre y la detiene; lanza la escena
# reconstruida (new_world_3_v7layout.usda) con la configuración de la corrida 8/30 (equivalence/2026-12-17:
# RENDER_PROFILE=gui, CAMERA_RESOLUTION=native, una instancia, entorno v2); guarda la vista en HOME en las 10 poses de
# octubre y la compara con v7 y con la escena actual; evalúa la base en las mismas 30 poses ID de validación con los
# mismos argumentos; al final detiene la simulación.
set -u
R=/home/hackbrian/Documents/gits/visuomotor_ros2; cd "$R" || exit 1
D=experiments/rl_sim_v2/diagnostics/2026-12-18_scene_v7layout
G=experiments/rl_sim_v2/gui_october_check/2026-12-18
DIAG=experiments/rl_sim_v2/diagnostics/2026-12-17
ROSENV="source /opt/ros/jazzy/setup.bash && source /ros/install/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42"
log() { echo "$(date '+%F %T') $*" | tee -a "$D/runner.log"; }
fail() { log "ERROR: $*"; echo "RUNNER_EXIT=1 $*" > "$D/runner_exit.txt"; exit 1; }

log "esperando el fin de la prueba con GUI ($G/eval_exit.txt)"
while ! grep -q "EVAL_EXIT=" "$G/eval_exit.txt" 2>/dev/null; do sleep 60; done
log "prueba con GUI terminada: $(tail -1 "$G/eval_exit.txt")"
./tools/sim/run_headless_system.sh stop >> "$D/runner.log" 2>&1
tmux kill-session -t gui_oct 2>/dev/null; tmux kill-session -t gui_oct_sim 2>/dev/null
sleep 15

log "lanzando la escena reconstruida"
tmux new-session -d -s v7l_sim -c "$R" "CAMERA_RESOLUTION=native RENDER_PROFILE=gui SIM_TOPIC_WAIT_S=600 ./tools/sim/run_headless_system.sh sim-only --instances 1 --stage new_world_3_v7layout.usda 2>&1 | tee $D/sim_launch.log; sleep 86400"
ok=0
for _ in $(seq 1 90); do
    grep -q "Pila(s) cinemática(s) cartesiana(s) activa(s)" "$D/sim_launch.log" 2>/dev/null && { ok=1; break; }
    sleep 10
done
[[ $ok == 1 ]] || fail "la simulación no quedó lista en 15 min (ver $D/sim_launch.log)"
docker exec isaac-sim-6.0-wayland grep -a "Abriendo stage USD" /tmp/isaac_headless.log | tail -1 | tee -a "$D/runner.log"
docker exec isaac-sim-6.0-wayland grep -aq "new_world_3_v7layout.usda" /tmp/isaac_headless.log || fail "Isaac no abrió new_world_3_v7layout.usda"

log "vista en HOME en las 10 poses de octubre"
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "$ROSENV && python3 $DIAG/scripts/home_frames.py $DIAG/oct_poses.json $D/home_frames" >> "$D/runner.log" 2>&1 \
    || fail "home_frames.py falló"
docker exec -u 1000 -w /ros visuomotor_ros2 python3 "$D/compare_rebuilt.py" --v7 /tmp/v7frames \
    --now "$DIAG/render_gui_home/oct*.png" --rebuilt "$D/home_frames/oct*.png" --out-dir "$D" >> "$D/runner.log" 2>&1 \
    || fail "compare_rebuilt.py falló"
touch "$D/FRAMES_DONE"; log "vista guardada y comparada"

log "evaluación de la base en las 30 poses ID de validación"
C=$(git rev-parse --short HEAD)
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "set -o pipefail; $ROSENV && python3 tools/sim/eval_policies_sim.py --models base_clipxy1.8=/ros/visuomotor_core/outputs/train_500_dataV7_fixed --poses experiments/rl_sim_v2/eval_poses/v1/eval_poses.json --split val --tiers id --seed 0 --n-action-steps 8 --clip-sample-range-per-dim 1.8,1.8,1,1,1,1,1,1,1 --shadow-clip-range 1.0 --sampling deterministic --n-sim-instances 1 --out-csv $D/eval_episodes.csv --git-commit $C 2>&1 | grep -v WARN > $D/eval.log"
rc=$?
echo "EVAL_EXIT=$rc" > "$D/eval_exit.txt"; log "evaluación terminada (rc=$rc)"
./tools/sim/run_headless_system.sh stop >> "$D/runner.log" 2>&1
tmux kill-session -t v7l_sim 2>/dev/null
echo "RUNNER_EXIT=0" > "$D/runner_exit.txt"; log "simulación detenida"
