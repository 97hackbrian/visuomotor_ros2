#!/usr/bin/env bash
# The catalogue of the demonstrations before recording them: every option with its name, its picture and its percentage of the whole batch, and every combination (PDF and spreadsheet). It records nothing.
#   tools/sim/celda_xarm5/demo_catalog.sh <folder> [demonstrations]        RECIPE=other.yaml for another recipe. PICTURES: which ones to take, "catalog examples" (all), one of them, or "" to keep
#   those already in the folder: the ones of the options do not depend on the percentages, and those of the combinations do
# The folder is outside git: the views from outside show the user's own mount, and the repository is public.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
OUT="$(mkdir -p "${1:?folder}" && cd "$1" && pwd)"; N="${2:-500}"; RECIPE="${RECIPE:-$HERE/demo_recipe.yaml}"
source "$HERE/rutas.sh"
RUN="catalog_$(date +%s)"; POS="$REPO/experiments/celda_xarm5/evaluacion_sim_v10/posiciones.json"
mkdir -p "$OUT/data"
cp "$RECIPE" "$OUT/data/recipe.yaml"
docker run --rm -u "$(id -u):$(id -g)" -v "$REPO":/ros:ro -v "$OUT/data":/out -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/sim/celda_xarm5/demo_plan.py /out/recipe.yaml /out/plan.json --demos "$N"
if [ -n "${PICTURES=catalog examples}" ]; then
  BUSY=$(docker exec "$C" pgrep -fc "python3 [/]tmp/celda/(run_cell|record_demos|evaluar_politica|showcase|try_real_model).py" || true)
  [ "$BUSY" = 0 ] || { echo "a simulator is already running in $C"; exit 1; }
  docker exec "$C" mkdir -p /tmp/celda
  for f in "$HERE"/{showcase,outside_view,celda_sesion,experts,simulated_bridge,virtual_control_box}.py "$HERE"/{grabacion_params,environment_params}.yaml "$REPO"/visuomotor_bringup/visuomotor_bringup/{xarm5_interface,self_collision}.py \
           "$REPO"/visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.{yaml,npz} "$REPO"/visuomotor_bringup/config/xarm5/{xarm5_real_params,xarm5_wrist_v2_params}.yaml; do docker cp "$f" "$C:/tmp/celda/" >/dev/null; done
  docker cp "$POS" "$C:/tmp/celda/showcase_positions.json" >/dev/null; docker cp "$OUT/data/plan.json" "$C:/tmp/celda/$RUN.json" >/dev/null
  docker exec -u 0 "$C" chown -R 1234:1234 /tmp/celda
  take() {   # simulator, part, share
    docker exec "$C" bash -c "cd /isaac-sim && export OMNI_KIT_ACCEPT_EULA=YES ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$((88 + $1)) \
      LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:\${LD_LIBRARY_PATH:-}; ./python.sh /tmp/celda/showcase.py $BOX_ISAAC/celda_xarm5.usda /tmp/celda/showcase_positions.json /tmp/$RUN --instance $1 --part $2 --share $3 \
      --plan /tmp/celda/$RUN.json" 2>&1 | grep --line-buffered -E "^SHOT|py stderr\]:.*(  File|Error|Exception)|^[A-Za-z]*(Error|Exception)\b" || true
  }
  for k in 0 1; do (for part in $PICTURES; do take $k "$part" $k/2; done) & done; wait
  docker cp "$C:/tmp/$RUN/." "$OUT/data/" >/dev/null; docker exec "$C" rm -rf "/tmp/$RUN" "/tmp/celda/$RUN.json"
fi
python3 "$HERE/demo_catalog.py" "$OUT"
