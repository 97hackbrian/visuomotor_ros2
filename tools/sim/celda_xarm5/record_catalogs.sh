#!/usr/bin/env bash
# Records the catalogues of demonstrations of a plan, with several simulators at once, and leaves them checked in datasets/raw_sim/<plan>_<catalogue>/ (outside git). ONLY when the user says so.
#   COMPUTER=laptop  tools/sim/celda_xarm5/record_catalogs.sh experiments/celda_xarm5/catalogs_v1              # its share of the five catalogues (grabacion_params.yaml, computers)
#   COMPUTER=desktop tools/sim/celda_xarm5/record_catalogs.sh experiments/celda_xarm5/catalogs_v1              # the rest, on the other computer
#   tools/sim/celda_xarm5/record_catalogs.sh experiments/celda_xarm5/catalogs_v1 sickle sprayer                # two catalogues, whole
#   PART=0:10 REHEARSAL=1 …                                                                                    # goes through those and keeps nothing. ONLY=all: those with the five tools on the table
# The plan comes from plan_catalogs.sh. How many of each thing: python3 tools/sim/celda_xarm5/demo_recipe.py --per-tool 400; what was really recorded: <folder>/recipe_report.txt.
# If it is cut short, the same command goes on where it was: a whole episode is never recorded again. No ROS is needed.
# RAM: each simulator takes some 6 GB. On the laptop (31 GB), 2 at most (SIMULATORS); it does not start if there is no room. Disk: some 56 MB per demonstration.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PLAN="$(cd "${1:?folder of the plan}" && pwd)/plan.json"; shift
[ -f "$PLAN" ] || { echo "no $PLAN: make it with plan_catalogs.sh"; exit 1; }
N="${SIMULATORS:-2}"; WORLD="${WORLD:-celda_xarm5.usda}"                     # WORLD: another world of the same folder, for trials
read -r COUNT EVERY < <(python3 -c "import json, sys; p = json.load(open(sys.argv[1])); print(p['per_tool'], ' '.join(p['catalogs']))" "$PLAN")
CATALOGS=("$@"); [ "$#" -gt 0 ] || read -ra CATALOGS <<< "$EVERY"
for t in "${CATALOGS[@]}"; do [[ " $EVERY " == *" $t "* ]] || { echo "the plan has no catalogue $t; it has $EVERY"; exit 1; }; done
if [ -n "${COMPUTER:-}" ]; then                                             # each catalogue is shared between the computers: no tool is tied to one of them
  PART="$(python3 -c "import sys, yaml; c, n = yaml.safe_load(open(sys.argv[1]))['computers'], int(sys.argv[3]); a = sum(v for k, v in list(c.items())[:list(c).index(sys.argv[2])]); print(f'{round(a * n / 100)}:{round((a + c[sys.argv[2]]) * n / 100)}')" "$HERE/grabacion_params.yaml" "$COMPUTER" "$COUNT")"
fi
PART="${PART:-0:$COUNT}"                                                     # which demonstrations of each catalogue are recorded here
[[ "$PART" =~ ^[0-9]+:[0-9]+$ ]] && [ "${PART#*:}" -le "$COUNT" ] && [ "${PART%:*}" -lt "${PART#*:}" ] || { echo "wrong PART: $PART of $COUNT"; exit 1; }
TOTAL=$((${PART#*:} - ${PART%:*}))
source "$HERE/rutas.sh"
[ -f "$HOST_ISAAC/$WORLD" ] || { echo "no $HOST_ISAAC/$WORLD"; exit 1; }
FREE=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$FREE" -ge $((N * 6 + 3)) ] || { echo "$FREE GB of free RAM, and $N simulators ask for $((N * 6 + 3)): lower SIMULATORS"; exit 1; }
docker start "$C" >/dev/null
docker exec "$C" pgrep -f "[/]tmp/celda/(run_cell|record_demos|evaluar_politica).py" >/dev/null 2>&1 && { echo "a cell, a recorder or an evaluator is already running in $C"; exit 1; }
# An open container loses the GPU when systemd reloads its services (NVML: Unknown Error) and the simulator would draw nothing: restarting it is enough
if ! docker exec "$C" nvidia-smi -L >/dev/null 2>&1; then
  echo "the container lost the GPU: restarting it"
  docker restart -t 5 "$C" >/dev/null
  sleep 2
  docker exec "$C" nvidia-smi -L >/dev/null 2>&1 || { echo "it still does not see the GPU: check nvidia-smi on the computer"; exit 1; }
fi
docker exec "$C" mkdir -p /tmp/celda
for f in "$HERE"/{record_demos,demo_writer,demo_recipe,world_fingerprint,experts,simulated_bridge,virtual_control_box}.py "$HERE"/{grabacion_params,environment_params}.yaml "$HERE"/usd_python.sh "$PLAN" \
         "$REPO"/visuomotor_bringup/visuomotor_bringup/{xarm5_interface,self_collision}.py "$REPO"/visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.{yaml,npz} \
         "$REPO"/visuomotor_bringup/config/xarm5/{xarm5_real_params,xarm5_wrist_v2_params}.yaml; do docker cp "$f" "$C:/tmp/celda/" >/dev/null; done
docker exec -u 0 "$C" chown -R 1234:1234 /tmp/celda
COMMIT="$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet -- tools/sim visuomotor_bringup experiments/celda_xarm5 || echo +changes)"
count() { find "$DST" -name 'episode_*.json' | wc -l; }
collect() {   # takes to the repository what is complete (the .json is written last) and deletes from the way station only what was copied and checked
  local j s
  [ -z "${REHEARSAL:-}" ] || return 0
  [ -e "$DST/batch.json" ] || cp "$SRC/batch.json" "$DST/" 2>/dev/null || true
  for j in "$SRC"/episode_*.json; do
    [ -s "$j" ] || continue                                                 # empty: it is already there, and nobody has to record it again
    s="$(basename "$j" .json)"
    [ -e "$DST/$s.json" ] && continue
    cp "$SRC/$s.npz" "$SRC/$s.sha256" "$DST/" && (cd "$DST" && sha256sum -c --quiet "$s.sha256") && cp "$j" "$DST/" && rm -f "$SRC/$s.npz" "$SRC/$s.sha256" "$SRC/$s.json" && : > "$SRC/$s.json"
  done
}
finish() {   # however it ends, it leaves no simulator running and loses nothing that was recorded
  local code=$?
  trap - EXIT INT TERM
  docker exec -u 0 "$C" pkill -TERM -f "[/]tmp/celda/record_demos.py" && echo "stopping the simulators (what was recorded stays)" && sleep 6 || true
  [ -z "${DST:-}" ] || collect || true
  exit "$code"
}
trap finish EXIT
trap 'exit 130' INT TERM
short=0
for T in "${CATALOGS[@]}"; do
  NAME="$(basename "$(dirname "$PLAN")")_$T"
  DST="$REPO/datasets/raw_sim/$NAME"; SRC="$HOST_ISAAC/demos_sim/$NAME"
  args=(--plan /tmp/celda/plan.json --catalog "$T" --demos "$PART")
  if [ -n "${REHEARSAL:-}" ]; then
    echo "== $T: rehearsal of $PART${ONLY:+, only those with $ONLY} ($(date +%H:%M)); nothing is kept"
    args+=(--rehearsal ${ONLY:+--only "$ONLY"})
  else
    mkdir -p "$DST"
    left=$((TOTAL - $(count)))
    echo "== $T: $PART, $left to go ($(date +%H:%M))"
    [ "$left" -gt 0 ] || continue
    DISK=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc 0-9)
    [ "$DISK" -ge $((left * 7 / 100 + 20)) ] || { echo "$DISK GB of disk left; $left demonstrations take some $((left * 6 / 100)) GB: move the finished catalogues to the other computer first"; exit 1; }
    docker exec -u 0 "$C" bash -c "mkdir -p $BOX_ISAAC/demos_sim/$NAME && chmod 777 $BOX_ISAAC/demos_sim $BOX_ISAAC/demos_sim/$NAME && chown 1234:1234 $BOX_ISAAC/demos_sim/$NAME"
    [ ! -f "$DST/batch.json" ] || docker cp "$DST/batch.json" "$C:$BOX_ISAAC/demos_sim/$NAME/batch.json" >/dev/null      # the plan it started with: the recorder does not go on with another
    collect
    find "$SRC" -maxdepth 1 -name 'episode_*.taken' -delete                  # turns left by a run that was cut short
  fi
  pids=()
  for k in $(seq 0 $((N - 1))); do
    docker exec "$C" bash -c "cd /isaac-sim && export OMNI_KIT_ACCEPT_EULA=YES ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$((80 + k)) VISUOMOTOR_GIT_COMMIT=$COMMIT \
      LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:\${LD_LIBRARY_PATH:-}; exec ./python.sh /tmp/celda/record_demos.py $BOX_ISAAC/$WORLD $BOX_ISAAC/demos_sim/$NAME \
      ${args[*]} --take-turns --share $k/$N --instance $k > /tmp/celda/record_$k.log 2>&1" &
    pids+=($!)
    sleep "${STAGGER_S:-10}"
  done
  t0=$SECONDS; n0=0; [ -n "${REHEARSAL:-}" ] || n0=$(count); last=0
  while kill -0 "${pids[@]}" 2>/dev/null || pgrep -P $$ docker >/dev/null; do
    sleep 5; collect
    m=$(((SECONDS - t0) / 60))
    [ -n "${REHEARSAL:-}" ] || [ "$m" -le "$last" ] || { last=$m; n=$(count); printf '%s  %s: %d of %d saved, %d per hour\n' "$(date +%H:%M)" "$T" "$n" "$TOTAL" $(((n - n0) * 3600 / (SECONDS - t0))); }
  done
  collect
  docker exec "$C" bash -c "for k in \$(seq -s ' ' 0 $((N - 1))); do grep -ah '^TOTAL\|Traceback\|Error: \|holds another batch\|the plan \|rebuild the world\|\"problem\": \"[^\"]' /tmp/celda/record_\$k.log; done | cut -c1-260" || true
  [ -z "${REHEARSAL:-}" ] || continue
  cp "$SRC/attempts.jsonl" "$DST/attempts.jsonl" 2>/dev/null || true
  # what was recorded against what was asked for; in the ROS container if the computer itself has no numpy
  [ ! -f "$DST/batch.json" ] || python3 "$HERE/demo_recipe.py" --report "$DST" > "$DST/recipe_report.txt" 2>/dev/null ||
    docker exec -w /ros "${ROS_CONTAINER:-visuomotor_ros2}" python3 "${HERE#"$REPO"/}/demo_recipe.py" --report "${DST#"$REPO"/}" > "$DST/recipe_report.txt" || true
  if [ "$(count)" -ge "$TOTAL" ]; then echo "$T: $(count) of $TOTAL saved in $DST"; else short=1; echo "$T: $((TOTAL - $(count))) missing; why, in attempts.jsonl. The same command tries them again"; fi
done
[ "$short" = 0 ] && echo DONE || exit 1
