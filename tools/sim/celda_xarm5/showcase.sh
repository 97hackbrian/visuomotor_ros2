#!/usr/bin/env bash
# Pictures and videos of the simulated cell, with clear names: the expert with each tool, every scene and every tool as it was rebuilt. It records no demonstrations.
#   tools/sim/celda_xarm5/showcase.sh <folder>        (outside git: the views from outside show the user's own mount, and the repository is public)
# <folder>/images/{case,scene,variation,tool}_*.jpg, all_scenes.jpg, all_tools.jpg, tool_cases_<tool>.jpg …
# <folder>/videos/tool_cases_<tool>.mp4 (each tool pointing each way and on each face, seen close to the wrist), expert_demo_*.mp4, tools_turntable.mp4, simulation_overview.mp4
# and how close the arm gets to itself: arm_clearance_before_and_after.mp4, arm_clearance_random_orders.mp4
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${1:?folder}"; [ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT")" ] || { echo "$OUT is not empty"; exit 1; }
POS="$REPO/experiments/celda_xarm5/evaluacion_sim_v10/posiciones.json"
source "$HERE/rutas.sh"
docker exec "$C" pgrep -f "[/]tmp/celda/(run_cell|record_demos|evaluar_politica).py" >/dev/null 2>&1 && { echo "a simulator is already running in $C"; exit 1; }
RAW="/tmp/showcase_$(date +%s)"
docker exec "$C" mkdir -p /tmp/celda
for f in "$HERE"/{showcase,outside_view,celda_sesion,experts,simulated_bridge,virtual_control_box}.py "$HERE"/{grabacion_params,environment_params}.yaml "$HERE"/usd_python.sh "$REPO"/visuomotor_bringup/visuomotor_bringup/{xarm5_interface,self_collision}.py "$REPO"/visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.{yaml,npz} \
         "$REPO"/visuomotor_bringup/config/xarm5/{xarm5_real_params,xarm5_wrist_v2_params}.yaml; do docker cp "$f" "$C:/tmp/celda/" >/dev/null; done
docker cp "$POS" "$C:/tmp/celda/showcase_positions.json" >/dev/null
docker exec -u 0 "$C" chown -R 1234:1234 /tmp/celda
take() {   # instance, part
  docker exec "$C" bash -c "cd /isaac-sim && export OMNI_KIT_ACCEPT_EULA=YES ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$((88 + $1)) \
    LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:\${LD_LIBRARY_PATH:-}; ./python.sh /tmp/celda/showcase.py $BOX_ISAAC/celda_xarm5.usda /tmp/celda/showcase_positions.json $RAW --instance $1 --part $2" 2>&1 \
    | grep --line-buffered -E "^SHOT|Traceback|^  File|(^|\]: )[A-Za-z]*(Error|Exception)\b" || true
}
(take 0 cases) & (take 1 demos; take 1 clearance; take 1 tools; take 1 scenes) & wait
mkdir -p "$OUT"; T="$(mktemp -d)"
docker cp "$C:$RAW/." "$T/" >/dev/null
python3 "$HERE/showcase_compose.py" "$T" "$OUT"
