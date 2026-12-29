#!/usr/bin/env bash
# Mide el RTF por cuadros/s simulados (SIM_RENDER_HZ). Uso: measure_hz.sh 0 30 20 ...   (0 = comportamiento actual)
set -u
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$R" || exit 1
STAGE="${STAGE:-new_world_3_v7layout.usda}"
for hz in "$@"; do
    T=$D/${TAG:-hz}${hz}
    ./tools/sim/run_headless_system.sh stop > /dev/null 2>&1; tmux kill-session -t hz_sim 2>/dev/null; sleep 8
    tmux new-session -d -s hz_sim -c "$R" "SIM_RENDER_HZ=$hz SPEED_PROBE=1 CAMERA_RESOLUTION=native RENDER_PROFILE=gui SIM_TOPIC_WAIT_S=600 ./tools/sim/run_headless_system.sh sim-only --stage $STAGE 2>&1 | tee $T.launcher.log"
    ok=0; for _ in $(seq 1 90); do grep -q "Pila(s) cinemática(s) cartesiana(s) activa(s)" "$T.launcher.log" 2>/dev/null && { ok=1; break; }; sleep 10; done
    [[ $ok == 1 ]] || { echo "hz=$hz: la simulación no quedó lista"; continue; }
    sleep 15
    docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && source install/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42 && python3 tools/sim/measure_sim_rtf.py --duration 40 --warmup 2 --sim-rates" > "$T.rtf" 2>&1
    docker exec isaac-sim-6.0-wayland grep -a -E "SIM_RENDER_HZ|Abriendo stage|^\[SPEED\]" /tmp/isaac_headless.log > "$T.speed.log"
    echo "== hz=$hz"; tail -1 "$T.rtf"; grep SIM_RENDER_HZ "$T.speed.log"; tail -1 "$T.speed.log"
done
./tools/sim/run_headless_system.sh stop > /dev/null 2>&1; tmux kill-session -t hz_sim 2>/dev/null
echo FIN
