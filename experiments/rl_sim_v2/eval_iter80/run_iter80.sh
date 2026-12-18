#!/usr/bin/env bash
# Corre en el host (tmux i80_runner). DPPO iter_80 en las 30 poses ID de validación, en la escena actual y en la de v7,
# con los mismos argumentos que el diseño 2×2 (eval_2x2_val/README.md). Usa el hueco del portátil mientras run_2x2.sh
# espera model_ready.txt: arranca solo después de la celda base_now y se niega si el modelo final ya está listo.
set -u
R=/home/hackbrian/Documents/gits/visuomotor_ros2; cd "$R" || exit 1
X=experiments/rl_sim_v2/eval_iter80
X2=experiments/rl_sim_v2/eval_2x2_val
ROSENV="source /opt/ros/jazzy/setup.bash && source /ros/install/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42"
log() { echo "$(date '+%F %T') $*" | tee -a "$X/runner.log"; }
stop_sim() { ./tools/sim/run_headless_system.sh stop >> "$X/runner.log" 2>&1; tmux kill-session -t i80_sim 2>/dev/null; sleep 15; }

run_cell() {   # nombre escena modelos (misma lógica que run_cell de eval_2x2_val/run_2x2.sh)
    local name=$1 stage=$2 models=$3 out="$X/$1" attempt ok rc
    mkdir -p "$out"
    if grep -q "EVAL_EXIT=0" "$out/eval_exit.txt" 2>/dev/null; then log "$name ya está"; return 0; fi
    for attempt in 1 2; do
        [ -s "$X2/model_ready.txt" ] && { log "$name: model_ready.txt existe; cedo el portátil al 2×2"; return 1; }
        log "$name: intento $attempt, escena $stage"
        stop_sim
        tmux new-session -d -s i80_sim -c "$R" "CAMERA_RESOLUTION=native RENDER_PROFILE=gui SIM_TOPIC_WAIT_S=600 ./tools/sim/run_headless_system.sh sim-only --instances 1 --stage $stage 2>&1 | tee $out/sim_launch_$attempt.log; sleep 86400"
        ok=0
        for _ in $(seq 1 90); do
            grep -q "Pila(s) cinemática(s) cartesiana(s) activa(s)" "$out/sim_launch_$attempt.log" 2>/dev/null && { ok=1; break; }
            sleep 10
        done
        [[ $ok == 1 ]] || { log "$name: la simulación no quedó lista"; continue; }
        docker exec isaac-sim-6.0-wayland grep -a "Abriendo stage USD" /tmp/isaac_headless.log | tail -1 | tee -a "$X/runner.log" | grep -q "/$stage\.\.\." \
            || { log "$name: Isaac no abrió $stage"; continue; }
        docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "set -o pipefail; $ROSENV && python3 tools/sim/eval_policies_sim.py --models $models --poses experiments/rl_sim_v2/eval_poses/v1/eval_poses.json --split val --tiers id --seed 0 --n-action-steps 8 --clip-sample-range-per-dim 1.8,1.8,1,1,1,1,1,1,1 --shadow-clip-range 1.0 --sampling deterministic --n-sim-instances 1 --out-csv $out/eval_episodes.csv --git-commit $(git rev-parse --short HEAD) 2>&1 | grep -v WARN >> $out/eval.log"
        rc=$?
        echo "EVAL_EXIT=$rc" > "$out/eval_exit.txt"; log "$name: evaluación terminada (rc=$rc)"
        [[ $rc == 0 ]] && break
    done
    stop_sim
}

log "esperando el fin de base_now (run_2x2.sh en espera del modelo final) y iter80_ready.txt"
until grep -q "esperando el modelo DPPO" "$X2/runner.log" 2>/dev/null && [ -s "$X/iter80_ready.txt" ]; do sleep 60; done
[ -s "$X2/model_ready.txt" ] && { log "model_ready.txt ya existe; no corro"; echo "RUNNER_EXIT=1 modelo final listo antes" > "$X/runner_exit.txt"; exit 1; }
RL="rl_iter80=$(head -1 "$X/iter80_ready.txt")"
run_cell iter80_now new_world_3.usda "$RL"
run_cell iter80_v7layout new_world_3_v7layout.usda "$RL"
echo "RUNNER_EXIT=0" > "$X/runner_exit.txt"; log "fin"
