#!/usr/bin/env bash
# The real bridge, the official driver and the virtual control box, on their own (no robot, no Isaac): tools/xarm5/collision/check_bridge.sh [--wild 40]
# Everything stays in a ROS domain of its own inside this computer. CORES=16-17 keeps the driver and the bridge in those cores, to see how they would do in a slower computer such as the Jetson.
set -euo pipefail
R="${ROS_CONTAINER:-visuomotor_ros2}"; D="${DOMAIN:-87}"; LOG=/tmp/self_collision_check; IP="${BOX_IP:-127.0.0.9}"          # not 127.0.0.5: that one is for the cell in Isaac, which may be open
docker exec -u 1000 "$R" mkdir -p $LOG
E="source /opt/ros/jazzy/setup.bash; source /tmp/xarm_ws/install/setup.bash; source /ros/install/setup.bash; export ROS_DOMAIN_ID=$D ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; unset CYCLONEDDS_URI"
stop() {   # only what this script started, by the numbers it wrote down
  docker exec -u 1000 "$R" bash -c "for p in \$(cat $LOG/launch.pid 2>/dev/null); do pkill -INT -P \$p 2>/dev/null; kill -INT \$p 2>/dev/null; done; sleep 3; rm -f $LOG/launch.pid" || true
  docker exec -u 0 "$R" bash -c "kill \$(cat $LOG/box.pid 2>/dev/null) 2>/dev/null; rm -f $LOG/box.pid" || true
}
stop                                                                       # of a run that was cut short
trap stop EXIT
trap 'exit 1' INT TERM
docker exec -d -u 0 "$R" bash -c "echo \$\$ > $LOG/box.pid; exec python3 -B /ros/tools/sim/celda_xarm5/virtual_control_box.py --ip $IP > $LOG/box.log 2>&1"
sleep 2
docker exec "$R" grep -q "caja virtual en $IP" $LOG/box.log || { docker exec "$R" tail -2 $LOG/box.log; exit 1; }
docker exec -d -u 1000 "$R" bash -c "$E; echo \$\$ > $LOG/launch.pid; exec ${CORES:+taskset -c $CORES} ros2 launch visuomotor_bringup xarm5_real.launch.py robot_ip:=$IP use_sim_time:=false dry_run:=false gripper_type:=xarm_gripper start_teleop:=false start_smoother:=false start_rsp:=false \
  max_linear_speed_m_s:=0.15 max_angular_speed_rad_s:=1.0 extra_params_file:=/ros/visuomotor_bringup/config/xarm5/xarm5_wrist_v2_params.yaml > $LOG/launch.log 2>&1"
docker exec -u 1000 "$R" bash -c "$E; timeout 170 python3 -B /ros/tools/xarm5/collision/check_bridge.py --box $IP $*" || { docker exec "$R" bash -c "grep -v INFO $LOG/launch.log | tail -25; tail -3 $LOG/box.log"; exit 1; }
