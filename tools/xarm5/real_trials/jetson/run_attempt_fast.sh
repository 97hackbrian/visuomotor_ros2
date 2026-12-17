#!/usr/bin/env bash
# Flujo rápido, etapa C (DENTRO del contenedor de la Jetson): igual que run_attempt.sh, pero la política ya corre como
# servidor (policy_server.sh start) y el episodio lo inicia el vigilante con /policy_node/start_episode.
# Lo llama tools/xarm5/real_trials/run_trial_fast.sh. Salidas en /tmp/vtrials (mismos nombres que run_attempt.sh).
LOG=${LOG:-/tmp/vtrials/policy_server.log}
pgrep -f 'policy_node .*episode_mode:=service' >/dev/null || { echo "servidor de política apagado: run_trial_fast.sh server-start"; exit 3; }
R=$(timeout 15 ros2 service call /xarm5_bridge/arm std_srvs/srv/Trigger 2>&1 | grep -E "message")
echo "arm: $R"
echo "$R" | grep -q "servo mode" || { echo "ABORTO: el puente no se armó en modo servo"; exit 2; }
OFF=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
QOPT=""; [ "${QUICK:-0}" = 1 ] && QOPT="--quick-precheck"   # QUICK=1: pre-captura y prechequeo mínimo en el vigilante
python3 /tmp/vtrials/monitor.py --log "$LOG" --log-offset "$OFF" --start-episode --max-s "${MAX_S:-45}" --z-min "${Z_MIN:-0.15}" $QOPT
# Desarme redundante (el vigilante ya desarma; esto cubre un fallo del vigilante). No pone frenos.
timeout 10 ros2 service call /xarm5_bridge/disarm std_srvs/srv/Trigger 2>&1 | grep -E "message" | sed 's/^/desarme redundante: /'
timeout 10 ros2 service call /policy_node/stop_episode std_srvs/srv/Trigger 2>&1 | grep -E "message" | sed 's/^/stop_episode: /'
sleep 0.5
tail -c +$((OFF + 1)) "$LOG" > /tmp/vtrials/policy.log
ES=$(timeout 3 ros2 topic echo --once /policy_node/episode_state 2>/dev/null | grep -m1 data)
echo "episode_state tras parar: $ES"
echo "$ES" | grep -q "IDLE" || echo "ERROR: el servidor NO quedó en IDLE tras stop_episode"
timeout 8 ros2 topic echo --once /xarm5_bridge/status 2>/dev/null | head -1
grep -E "CUDA Graph|RESET finalizado|Auto-Stop Neuronal|ERROR" /tmp/vtrials/policy.log | cut -c1-170 | head -8
