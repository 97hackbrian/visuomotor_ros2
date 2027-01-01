#!/usr/bin/env bash
# A model trained with the real robot, in the simulated cell: does it go to the tool as it did in the laboratory? (try_real_model.py in Isaac; the network, in the ROS 2 container). It records no demonstrations.
#   tools/sim/celda_xarm5/try_real_model.sh <trials.json> <output folder> <checkpoint> [--film 0,3] [--free] [--look] …        (paths inside the repository)
# WRISTS: one or two of today, unseen and december (try_real_model.py), each in its own simulator and folder; with only one, SIMULATORS=2 shares its trials between two. At most two simulators on the laptop.
# The pictures and the films stay out of git: the views from outside show the user's own mount.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
TRIALS="${1:?trials.json}"; OUT="${2:?output folder}"; CKPT="${3:?checkpoint}"; shift 3
[ -f "$REPO/$TRIALS" ] && [ -d "$REPO/$CKPT" ] || { echo "missing $TRIALS or $CKPT"; exit 1; }
read -ra WRIST <<< "${WRISTS:-today december}"
if [ ${#WRIST[@]} = 1 ]; then N="${SIMULATORS:-1}"; else N=${#WRIST[@]}; fi
for w in "${WRIST[@]}"; do [ ! -e "$REPO/$OUT/$w/trials.jsonl" ] || { echo "$OUT/$w already has results: use another folder"; exit 1; }; done
source "$HERE/rutas.sh"
FIRST="${FIRST:-0}"                                                             # number of the first simulator, for a second launch next to another one
exec 9> "${TMPDIR:-/tmp}/try_real_model_$FIRST.lock"; flock -n 9 || { echo "another try_real_model.sh is already starting or running with FIRST=$FIRST"; exit 1; }
R="${ROS_CONTAINER:-visuomotor_ros2}"; PORT="${PORT:-$((5791 + 10 * FIRST))}"; RUN="real_model_$(date +%s%N)"
BUSY=$(docker exec "$C" pgrep -fc "python3 [/]tmp/celda/(run_cell|record_demos|evaluar_politica|showcase|try_real_model).py" || true)
[ $((BUSY + N)) -le "${MAX_SIMULATORS:-2}" ] || { echo "$BUSY simulators are already running in $C"; exit 1; }
docker exec "$C" nvidia-smi -L >/dev/null 2>&1 || { echo "Isaac's container does not see the GPU (see record_catalogs.sh)"; exit 1; }
docker exec "$C" mkdir -p /tmp/celda
for f in "$HERE"/{try_real_model,december_wrist,outside_view,celda_sesion,experts,simulated_bridge,virtual_control_box}.py "$HERE"/{grabacion_params,environment_params}.yaml "$REPO"/visuomotor_bringup/visuomotor_bringup/{xarm5_interface,self_collision}.py \
         "$REPO"/visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.{yaml,npz} "$REPO"/visuomotor_bringup/config/xarm5/{xarm5_real_params,xarm5_wrist_v2_params}.yaml "$REPO"/deploy/jetson/config/jetson_policy_params.yaml; do
  docker cp "$f" "$C:/tmp/celda/" >/dev/null; done
docker cp "$REPO/$TRIALS" "$C:/tmp/celda/$RUN.json" >/dev/null
docker exec -u 0 "$C" chown -R 1234:1234 /tmp/celda
stop() {   # only what this program started
  for k in $(seq 0 $((N - 1))); do docker exec "$R" pkill -f "politica_servidor.py .*--puerto $((PORT + k))" 2>/dev/null || true; done
  mkdir -p "$REPO/$OUT"; docker cp "$C:/tmp/$RUN/." "$REPO/$OUT/" >/dev/null 2>&1 && docker exec "$C" rm -rf "/tmp/$RUN" "/tmp/celda/$RUN.json" || true
}
trap stop EXIT
if [[ " $* " != *" --look "* ]]; then
  for k in $(seq 0 $((N - 1))); do p=$((PORT + k)); docker exec -d -e PYTHONDONTWRITEBYTECODE=1 -w /ros "$R" bash -c "exec python3 tools/sim/celda_xarm5/politica_servidor.py --checkpoint $CKPT --puerto $p > /tmp/politica_servidor_$p.log 2>&1"; done
  for k in $(seq 0 $((N - 1))); do p=$((PORT + k))
    for _ in $(seq 120); do docker exec "$R" grep -qE "^LISTA|Error" /tmp/politica_servidor_$p.log 2>/dev/null && break; sleep 0.5; done
    docker exec "$R" grep -q "^LISTA" /tmp/politica_servidor_$p.log || { docker exec "$R" tail -20 /tmp/politica_servidor_$p.log; exit 1; }
  done
fi
take() {   # simulator, wrist, share, options
  docker exec "$C" bash -c "cd /isaac-sim && export OMNI_KIT_ACCEPT_EULA=YES ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$((88 + FIRST + $1)) \
    LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:\${LD_LIBRARY_PATH:-}; ./python.sh /tmp/celda/try_real_model.py $BOX_ISAAC/${WORLD:-celda_xarm5.usda} /tmp/celda/$RUN.json /tmp/$RUN/$2 --instance $((FIRST + $1)) --wrist $2 --share $3 --port $((PORT + $1)) ${*:4}" 2>&1 \
    | sed -u "s/^TRIAL/TRIAL $2/" | grep --line-buffered -E "^TRIAL|Traceback|^  File|(^|\]: )[A-Za-z]*(Error|Exception)\b" || true
}
for k in $(seq 0 $((N - 1))); do if [ ${#WRIST[@]} = 1 ]; then take "$k" "${WRIST[0]}" "$k/$N" "$@" & else take "$k" "${WRIST[$k]}" 0/1 "$@" & fi; done; wait
