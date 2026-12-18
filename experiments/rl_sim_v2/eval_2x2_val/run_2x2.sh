#!/usr/bin/env bash
# Corre en el host (tmux x2_runner). Celdas del diseño 2×2 (README.md) que faltan después de la base en la escena de v7.
set -u
R=/home/hackbrian/Documents/gits/visuomotor_ros2; cd "$R" || exit 1
X=experiments/rl_sim_v2/eval_2x2_val
V=experiments/rl_sim_v2/diagnostics/2026-12-18_scene_v7layout
ROSENV="source /opt/ros/jazzy/setup.bash && source /ros/install/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42"
BASE=base_clipxy1.8=/ros/visuomotor_core/outputs/train_500_dataV7_fixed
log() { echo "$(date '+%F %T') $*" | tee -a "$X/runner.log"; }

stop_sim() { ./tools/sim/run_headless_system.sh stop >> "$X/runner.log" 2>&1; tmux kill-session -t x2_sim 2>/dev/null; sleep 15; }

run_cell() {   # nombre escena modelos
    local name=$1 stage=$2 models=$3 out="$X/$1" attempt ok
    mkdir -p "$out"
    if grep -q "EVAL_EXIT=0" "$out/eval_exit.txt" 2>/dev/null; then log "$name ya está"; return 0; fi
    for attempt in 1 2; do
        log "$name: intento $attempt, escena $stage"
        stop_sim
        tmux new-session -d -s x2_sim -c "$R" "CAMERA_RESOLUTION=native RENDER_PROFILE=gui SIM_TOPIC_WAIT_S=600 ./tools/sim/run_headless_system.sh sim-only --instances 1 --stage $stage 2>&1 | tee $out/sim_launch_$attempt.log; sleep 86400"
        ok=0
        for _ in $(seq 1 90); do
            grep -q "Pila(s) cinemática(s) cartesiana(s) activa(s)" "$out/sim_launch_$attempt.log" 2>/dev/null && { ok=1; break; }
            sleep 10
        done
        [[ $ok == 1 ]] || { log "$name: la simulación no quedó lista"; continue; }
        docker exec isaac-sim-6.0-wayland grep -a "Abriendo stage USD" /tmp/isaac_headless.log | tail -1 | tee -a "$X/runner.log" | grep -q "/$stage\.\.\." \
            || { log "$name: Isaac no abrió $stage"; continue; }
        docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "set -o pipefail; $ROSENV && python3 tools/sim/eval_policies_sim.py --models $models --poses experiments/rl_sim_v2/eval_poses/v1/eval_poses.json --split val --tiers id --seed 0 --n-action-steps 8 --clip-sample-range-per-dim 1.8,1.8,1,1,1,1,1,1,1 --shadow-clip-range 1.0 --sampling deterministic --n-sim-instances 1 --out-csv $out/eval_episodes.csv --git-commit $(git rev-parse --short HEAD) 2>&1 | grep -v WARN >> $out/eval.log"
        local rc=$?
        echo "EVAL_EXIT=$rc" > "$out/eval_exit.txt"; log "$name: evaluación terminada (rc=$rc)"
        [[ $rc == 0 ]] && break
    done
    stop_sim
}

log "esperando el fin de la celda base·v7 ($V/runner_exit.txt)"
while [ ! -f "$V/runner_exit.txt" ]; do sleep 60; done
run_cell base_now new_world_3.usda "$BASE"
log "esperando el modelo DPPO ($X/model_ready.txt)"
while [ ! -s "$X/model_ready.txt" ]; do sleep 60; done
RL="rl=$(head -1 "$X/model_ready.txt")"
run_cell rl_now new_world_3.usda "$RL"
if [ -f "$X/skip_rl_v7layout" ]; then log "rl_v7layout omitida (skip_rl_v7layout)"
else run_cell rl_v7layout new_world_3_v7layout.usda "$RL"; fi
echo "RUNNER_EXIT=0" > "$X/runner_exit.txt"; log "fin"
