#!/usr/bin/env bash
# Igual que sysid_oct10 pero desenrollando las juntas (JTC) antes de cada episodio.
# 10 poses del benchmark de octubre, base determinista, 8 acciones, con: cámara nativa, objetivo directo a /target_frame,
# cuaternión del estado con qw>=0, ganancias 10/5 y error_scale 0.25 (ya puestos en el controlador del dominio 42).
OUT=/ros/experiments/rl_sim_v2/diagnostics/2026-12-17/sysid_oct10_unwind
for k in 1 2 3 4 5 6 7 8 9 10; do
  docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp && timeout 150 python3 /tmp/unwind_test.py 6" 2>&1 | grep -v WARN | sed "s/^/oct$k unwind /"
  docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && source install/setup.bash && export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp TARGET_TOPIC=/target_frame CANON=1 && timeout 2400 python3 /tmp/rollout_log.py experiments/rl_sim_v2/diagnostics/2026-12-17/oct_poses.json oct$k $OUT/oct$k 2400 8" 2>&1 | grep '"steps"' | sed "s/^/oct$k /"
done
echo OCT10_FIN
