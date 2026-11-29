#!/usr/bin/env bash
# Flujo rápido, etapa B (DENTRO del contenedor): como run_dry_run.sh, pero con el servidor de política ya lanzado
# (policy_server.sh start). Puente en dry-run: el brazo no se mueve. Deja el tramo del log en policy_dry_run.log.
LOG=${LOG:-/tmp/vtrials/policy_server.log}
pgrep -f 'policy_node .*episode_mode:=service' >/dev/null || { echo "servidor de política apagado: run_trial_fast.sh server-start"; exit 3; }
ST=$(timeout 8 ros2 topic echo --once /xarm5_bridge/status 2>/dev/null | head -1)
echo "estado: $ST"
echo "$ST" | grep -q "dry_run=True" || { echo "ABORTO: el puente NO está en dry-run"; exit 2; }
echo "$ST" | grep -q " err=0" || { echo "ABORTO: el controlador reporta error"; exit 3; }
timeout 15 ros2 service call /xarm5_bridge/arm std_srvs/srv/Trigger 2>&1 | grep -E "message"
OFF=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
S=$(timeout 15 ros2 service call /policy_node/start_episode std_srvs/srv/Trigger 2>&1 | grep -E "success|message")
echo "start_episode: $S"
if echo "$S" | grep -qE "success=True|success: True"; then
  for i in $(seq 1 30); do tail -c +$((OFF + 1)) "$LOG" | grep -q "RESET finalizado" && break; sleep 1; done
  python3 /tmp/vtrials/record_dry_run.py 25
else
  echo "ABORTO: start_episode no se aceptó"
fi
timeout 10 ros2 service call /policy_node/stop_episode std_srvs/srv/Trigger 2>&1 | grep -E "message" | sed 's/^/stop_episode: /'
sleep 0.5
tail -c +$((OFF + 1)) "$LOG" > /tmp/vtrials/policy_dry_run.log
timeout 15 ros2 service call /xarm5_bridge/disarm std_srvs/srv/Trigger 2>&1 | grep -E "message"
timeout 8 ros2 topic echo --once /xarm5_bridge/status 2>/dev/null | head -1
