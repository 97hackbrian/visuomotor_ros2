#!/usr/bin/env bash
# The whole chain of the real robot (official driver and bridge) against the simulated one, in some trials of an evaluation: check_ros_flow.py with each. To repeat when the world, the expert or a tool changes.
#   tools/sim/celda_xarm5/check_ros_trials.sh experiments/celda_xarm5/evaluation_v11/all_tools.json [ids …]      # without ids, two of each tool: one with the table low and one with it raised
# It opens the cell and the driver, and closes only what it opened. Nothing is recorded, and the real robot is not involved: robot_ip is the virtual box.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"; cd "$REPO"
POS="${1:?positions.json (path in the repository)}"; shift
[ -f "$POS" ] || { echo "no $POS"; exit 1; }
source "$HERE/rutas.sh"
R="${ROS_CONTAINER:-visuomotor_ros2}"; T=/tmp/check_ros_trials
ENVR="export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp PYTHONDONTWRITEBYTECODE=1; unset CYCLONEDDS_URI; source /opt/ros/jazzy/setup.bash; source /tmp/xarm_ws/install/setup.bash; source /ros/install/setup.bash"
ros() { docker exec -u 1000 -w /ros "$R" bash -c "$ENVR; $1"; }
IDS=("$@")
[ "$#" -gt 0 ] || read -ra IDS < <(python3 -c "
import json, sys
T, seen = json.load(open(sys.argv[1]))['trials'], {}
for t in T: seen.setdefault((t['request']['tool'], t['request']['raise_m'] > 0.05), []).append(t['id'])
print(*(v[k % len(v)] for k, v in enumerate(seen.values())))" "$POS")
docker exec "$C" pgrep -f "[/]tmp/celda/(run_cell|record_demos|evaluar_politica|showcase).py" >/dev/null 2>&1 && { echo "a simulator is already running in $C"; exit 1; }
read -r LIN ANG < <(ros "mkdir -p $T; python3 - <<'PY'
import yaml
L = yaml.safe_load(open('tools/sim/celda_xarm5/grabacion_params.yaml'))['limites']
W = yaml.safe_load(open('visuomotor_bringup/config/xarm5/xarm5_wrist_v2_params.yaml'))
W['xarm5_bridge']['ros__parameters']['workspace_z_min'] = L['brida_z_min_m']
yaml.safe_dump(W, open('$T/wrist.yaml', 'w'))
print(L['lineal_m_s'], L['angular_rad_s'])
PY")
stop() { ros "pkill -INT -f '[x]arm5_real.launch.py robot_ip:=127.0.0.5'; true" >/dev/null 2>&1 || true; sleep 2; bash "$HERE/run_cell.sh" stop || true; }
bash "$HERE/run_cell.sh" headless --max-rtf 1.5
trap stop EXIT
docker exec -d -u 1000 -w /ros "$R" bash -c "$ENVR; exec ros2 launch visuomotor_bringup xarm5_real.launch.py robot_ip:=127.0.0.5 dry_run:=false max_linear_speed_m_s:=$LIN max_angular_speed_rad_s:=$ANG \
  extra_params_file:=$T/wrist.yaml > $T/robot.log 2>&1"
for _ in $(seq 60); do ros "timeout 4 ros2 service type /xarm5_bridge/arm" >/dev/null 2>&1 && break; sleep 1; done
bad=0
for k in "${IDS[@]}"; do
  out="$(ros "python3 tools/sim/celda_xarm5/check_ros_flow.py --trial $POS:$k" 2>&1)" || bad=1
  echo "trial $k: $(grep -a "^RESUMEN" <<< "$out" || echo "no answer") | $(grep -a "ambiente:" <<< "$out" | grep -o "[0-9]* herramientas en la mesa; va a [a-z_]*") | $(grep -a "punto de sujeción" <<< "$out" | grep -o "error.*") | $(grep -a "mientras cierra" <<< "$out" | grep -o "[0-9.]* mm.*")"
  grep -a "^\[MAL\]" <<< "$out" || true
done
[ "$bad" = 0 ] && echo "RIGHT: ${#IDS[@]} of ${#IDS[@]}" || { echo WRONG; exit 1; }
