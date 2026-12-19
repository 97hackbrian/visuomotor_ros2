#!/usr/bin/env bash
# Corre en el host (tmux i80s_runner). Análisis SECUNDARIO, no pre-registrado: iter_80 y la base en la escena actual
# con el muestreo ESTOCÁSTICO del rollout del RL (eta y std mínimas de rl_training_params.yaml), para ver si la mejora
# de la tasa de éxito del entrenamiento aparece con ese muestreo y no con el determinista del protocolo.
# Espera a run_iter80.sh y cede el portátil si aparece model_ready.txt (2×2, modelo final).
set -u
R=/home/hackbrian/Documents/gits/visuomotor_ros2; cd "$R" || exit 1
X=experiments/rl_sim_v2/eval_iter80
X2=experiments/rl_sim_v2/eval_2x2_val
ROSENV="source /opt/ros/jazzy/setup.bash && source /ros/install/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42"
log() { echo "$(date '+%F %T') $*" | tee -a "$X/runner_stoch.log"; }
stop_sim() { ./tools/sim/run_headless_system.sh stop >> "$X/runner_stoch.log" 2>&1; tmux kill-session -t i80s_sim 2>/dev/null; sleep 15; }

run_cell() {   # nombre escena modelos (misma lógica que run_iter80.sh, con --sampling stochastic)
    local name=$1 stage=$2 models=$3 out="$X/$1" attempt ok rc
    mkdir -p "$out"
    if grep -q "EVAL_EXIT=0" "$out/eval_exit.txt" 2>/dev/null; then log "$name ya está"; return 0; fi
    for attempt in 1 2; do
        [ -s "$X2/model_ready.txt" ] && { log "$name: model_ready.txt existe; cedo el portátil al 2×2"; return 1; }
        log "$name: intento $attempt, escena $stage"
        stop_sim
        tmux new-session -d -s i80s_sim -c "$R" "CAMERA_RESOLUTION=native RENDER_PROFILE=gui SIM_TOPIC_WAIT_S=600 ./tools/sim/run_headless_system.sh sim-only --instances 1 --stage $stage 2>&1 | tee $out/sim_launch_$attempt.log; sleep 86400"
        ok=0
        for _ in $(seq 1 90); do
            grep -q "Pila(s) cinemática(s) cartesiana(s) activa(s)" "$out/sim_launch_$attempt.log" 2>/dev/null && { ok=1; break; }
            sleep 10
        done
        [[ $ok == 1 ]] || { log "$name: la simulación no quedó lista"; continue; }
        docker exec isaac-sim-6.0-wayland grep -a "Abriendo stage USD" /tmp/isaac_headless.log | tail -1 | tee -a "$X/runner_stoch.log" | grep -q "/$stage\.\.\." \
            || { log "$name: Isaac no abrió $stage"; continue; }
        docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "set -o pipefail; $ROSENV && python3 tools/sim/eval_policies_sim.py --models $models --poses experiments/rl_sim_v2/eval_poses/v1/eval_poses.json --split val --tiers id --seed 0 --n-action-steps 8 --clip-sample-range-per-dim 1.8,1.8,1,1,1,1,1,1,1 --shadow-clip-range 1.0 --sampling stochastic --n-sim-instances 1 --out-csv $out/eval_episodes.csv --git-commit $(git rev-parse --short HEAD) 2>&1 | grep -v WARN >> $out/eval.log"
        rc=$?
        echo "EVAL_EXIT=$rc" > "$out/eval_exit.txt"; log "$name: evaluación terminada (rc=$rc)"
        [[ $rc == 0 ]] && break
    done
    stop_sim
}

log "esperando el fin de run_iter80.sh ($X/runner_exit.txt)"
until [ -f "$X/runner_exit.txt" ]; do sleep 60; done
run_cell iter80_now_stoch new_world_3.usda "rl_iter80=$(head -1 "$X/iter80_ready.txt")" || exit 1
run_cell base_now_stoch new_world_3.usda "base_clipxy1.8=/ros/visuomotor_core/outputs/train_500_dataV7_fixed" || exit 1
echo "RUNNER_EXIT=0" > "$X/runner_stoch_exit.txt"; log "fin"
