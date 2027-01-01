#!/usr/bin/env bash
# The last check of a trained model before the real robot: the program of the Jetson (policy_node), pose_smoother, the real bridge and the official driver, against the simulated robot and in real time.
#   tools/sim/celda_xarm5/ros_policy_trials.sh <positions.json> <name> <checkpoint> [--ids 0,1,2] [--max-s 45]        (paths inside the repository)
# DECEMBER=1: a model trained with the wrist of December 2026, which only approaches (december_adapter.py); its positions also bring tool_xyz_m, the middle of the tool.
# Here the network runs on this computer, faster than on the Jetson: for the delays of the Jetson, evaluar.sh modelo … --jetson-delays. Results: experiments/celda_xarm5/ros_trials/<name>/
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
POS="${1:?positions.json}"; NAME="${2:?name}"; CKPT="${3:?checkpoint}"; shift 3
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "not a valid name: $NAME"; exit 1; }
[ -f "$REPO/$POS" ] && [ -d "$REPO/$CKPT" ] || { echo "missing $POS or $CKPT"; exit 1; }
OUT="experiments/celda_xarm5/ros_trials/$NAME"; [ ! -e "$REPO/$OUT" ] || { echo "$OUT already exists: use another name"; exit 1; }
R="${ROS_CONTAINER:-visuomotor_ros2}"; T=/tmp/ros_policy_trials
ENVR="export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; unset CYCLONEDDS_URI; source /opt/ros/jazzy/setup.bash; source /tmp/xarm_ws/install/setup.bash; source /ros/install/setup.bash"
ros() { docker exec -u 1000 -w /ros "$R" bash -c "$ENVR; $1"; }
# The speed of the demonstrations, the lowest flange of the simulation and HOME3 of the new wrist, from the same files as the recorder
read -r LIN ANG HX HY HZ HR HP HW < <(ros "mkdir -p $T && python3 - <<'PY'
import sys, yaml
sys.path[:0] = ['tools/sim/celda_xarm5', 'visuomotor_bringup/visuomotor_bringup']
import virtual_control_box as B
L = yaml.safe_load(open('tools/sim/celda_xarm5/grabacion_params.yaml'))['limites']
W = yaml.safe_load(open('visuomotor_bringup/config/xarm5/xarm5_wrist_v2_params.yaml'))
W['xarm5_bridge']['ros__parameters']['workspace_z_min'] = L['brida_z_min_m']
yaml.safe_dump(W, open('$T/wrist.yaml', 'w'))
print(L['lineal_m_s'], L['angular_rad_s'], *(round(float(v), 6) for v in B.forward(W['xarm5_bridge']['ros__parameters']['home3_joints_rad'])))
PY")
stop() {   # only what this program started
  ros "pkill -INT -f '[c]heckpoint_path:=/ros/$CKPT'; pkill -INT -f '[d]ecember_adapter.py'; pkill -INT -f '[x]arm5_real.launch.py robot_ip:=127.0.0.5'; true" >/dev/null 2>&1 || true
  sleep 2; bash "$HERE/run_cell.sh" stop || true
}
bash "$HERE/run_cell.sh" headless --max-rtf 1.0
trap stop EXIT
docker exec -d -u 1000 -w /ros "$R" bash -c "$ENVR; exec ros2 launch visuomotor_bringup xarm5_real.launch.py robot_ip:=127.0.0.5 dry_run:=false max_linear_speed_m_s:=$LIN max_angular_speed_rad_s:=$ANG \
  extra_params_file:=$T/wrist.yaml > $T/robot.log 2>&1"
HOME3="-p home_x:=$HX -p home_y:=$HY -p home_z:=$HZ -p home_roll:=$HR -p home_pitch:=$HP -p home_yaw:=$HW"
if [ -n "${DECEMBER:-}" ]; then   # its own poses, through the adapter
  HOME3="-p ee_frame:=xarm_tcp_december -p reset_rot_tol_deg:=5.0 -r target_frame_raw:=/december/target_frame_raw"; set -- --december "$@"
  docker exec -d -u 1000 -w /ros "$R" bash -c "$ENVR; exec python3 tools/sim/celda_xarm5/december_adapter.py --ros-args -p use_sim_time:=true > $T/adapter.log 2>&1"
fi
docker exec -d -u 1000 -w /ros "$R" bash -c "$ENVR; exec ros2 run visuomotor_ros2 policy_node --ros-args --params-file deploy/jetson/config/jetson_policy_params.yaml -p checkpoint_path:=/ros/$CKPT \
  -p use_sim_time:=true -p episode_mode:=service -p reset_adaptive:=true $HOME3 > $T/policy.log 2>&1"
echo "robot at $LIN m/s and $ANG rad/s; HOME3 $HX $HY $HZ; loading $CKPT"
for _ in $(seq 40); do ros "timeout 4 ros2 service type /policy_node/start_episode" >/dev/null 2>&1 && break; sleep 1; done
ros "timeout 4 ros2 service type /policy_node/start_episode" >/dev/null 2>&1 || { echo "policy_node did not start:"; ros "tail -n 12 $T/policy.log"; exit 1; }
rc=0; ros "python3 tools/sim/celda_xarm5/ros_policy_trials.py $POS $OUT $*" || rc=$?
ros "cp $T/policy.log $T/robot.log $OUT/ 2>/dev/null; true"
exit $rc
