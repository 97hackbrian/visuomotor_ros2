#!/usr/bin/env bash
# Graba demostraciones en simulación con varios simuladores a la vez y las deja verificadas en datasets/raw_sim/<nombre>/ (fuera de git).
#   tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v1 500                         # el lote entero, con 2 simuladores (portátil)
#   RECIPE=otra.yaml INSTANCIAS=3 tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v2 300   # con otros porcentajes
#   ONLY=250:500 tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v1 500            # la segunda mitad del mismo lote, en otro equipo (misma receta y misma cantidad)
# Cuántas de cada cosa (herramientas, mesa elevada, sol, ArUco tapado…) lo dice la receta, demo_recipe.yaml, en porcentajes exactos sobre el lote. Verlo antes, sin grabar:
#   python3 tools/sim/celda_xarm5/demo_recipe.py --demos 500                                                    y lo grabado de verdad, con --report datasets/raw_sim/<nombre>
# Si se corta, el mismo comando sigue donde quedó: los episodios completos no se repiten. Opciones: las de record_demos.py. Nada de ROS hace falta.
# RAM: cada simulador usa unos 6 GB. En la portátil (31 GB), 2 como máximo; el script no arranca si no hay lugar.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
NAME="${1:?nombre del crudo}"; BATCH="${2:?cantidad del lote}"; shift 2
N="${INSTANCIAS:-2}"
ONLY="${ONLY:-0:$BATCH}"                      # qué demostraciones del lote se graban aquí: para repartirlo entre dos equipos
[[ "$BATCH" =~ ^[0-9]+$ && "$ONLY" =~ ^[0-9]+:[0-9]+$ ]] && [ "${ONLY#*:}" -le "$BATCH" ] && [ "${ONLY%:*}" -lt "${ONLY#*:}" ] || { echo "cantidad o ONLY inválidos: $BATCH, $ONLY"; exit 1; }
TOTAL=$((${ONLY#*:} - ${ONLY%:*}))
RECIPE="${RECIPE:-$HERE/demo_recipe.yaml}"
python3 "$HERE/demo_recipe.py" --recipe "$RECIPE" --demos "$BATCH" | sed -n 1p || exit 1      # una receta mal escrita se ve aquí
WORLD="${MUNDO:-celda_xarm5.usda}"            # otro mundo de la misma carpeta, para ensayos
source "$HERE/rutas.sh"
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "nombre inválido: $NAME"; exit 1; }
[ -f "$HOST_ISAAC/$WORLD" ] || { echo "no existe $HOST_ISAAC/$WORLD"; exit 1; }
FREE=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$FREE" -ge $((N * 6 + 3)) ] || { echo "hay $FREE GB de RAM libres y $N simuladores piden $((N * 6 + 3)): bajar INSTANCIAS"; exit 1; }
DISK=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc 0-9)
[ "$DISK" -ge $((TOTAL / 10 + 20)) ] || { echo "quedan $DISK GB de disco; $TOTAL demostraciones piden ~$((TOTAL / 13)) GB y otros tantos de paso"; exit 1; }
docker start "$C" >/dev/null
docker exec "$C" pgrep -f "[/]tmp/celda/(run_cell|record_demos).py" >/dev/null 2>&1 && { echo "ya hay una celda o un grabador corriendo en $C"; exit 1; }
# Un contenedor abierto pierde la GPU si systemd recarga sus servicios (NVML: Unknown Error) y el simulador dibujaría todo vacío: se arregla reiniciándolo
if ! docker exec "$C" nvidia-smi -L >/dev/null 2>&1; then
  echo "el contenedor perdió la GPU: lo reinicio"
  docker restart -t 5 "$C" >/dev/null
  sleep 2
  docker exec "$C" nvidia-smi -L >/dev/null 2>&1 || { echo "sigue sin ver la GPU: revisar nvidia-smi en el equipo"; exit 1; }
fi
docker exec "$C" mkdir -p /tmp/celda
for f in "$HERE"/{record_demos,demo_writer,demo_recipe,world_fingerprint,pose_draw,experts,simulated_bridge,virtual_control_box}.py "$HERE"/{grabacion_params,environment_params}.yaml "$HERE"/usd_python.sh "$REPO"/visuomotor_bringup/visuomotor_bringup/{xarm5_interface,self_collision}.py "$REPO"/visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.{yaml,npz} \
         "$REPO"/visuomotor_bringup/config/xarm5/{xarm5_real_params,xarm5_wrist_v2_params}.yaml; do docker cp "$f" "$C:/tmp/celda/" >/dev/null; done
docker cp "$RECIPE" "$C:/tmp/celda/demo_recipe.yaml" >/dev/null
docker exec -u 0 "$C" chown -R 1234:1234 /tmp/celda
docker exec -u 0 "$C" bash -c "mkdir -p $BOX_ISAAC/demos_sim/$NAME && chmod 777 $BOX_ISAAC/demos_sim $BOX_ISAAC/demos_sim/$NAME && chown 1234:1234 $BOX_ISAAC/demos_sim/$NAME"
DST="$REPO/datasets/raw_sim/$NAME"; SRC="$HOST_ISAAC/demos_sim/$NAME"
mkdir -p "$DST"
[ ! -f "$DST/batch.json" ] || docker cp "$DST/batch.json" "$C:$BOX_ISAAC/demos_sim/$NAME/batch.json" >/dev/null      # el plan con que empezó: el grabador no sigue con otro
COMMIT="$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet -- tools/sim visuomotor_bringup || echo +cambios)"
collect() {   # pasa al repo lo que ya está completo (el .json se escribe al final) y borra de la carpeta de paso solo lo copiado y verificado
  local j s
  [ -e "$DST/batch.json" ] || cp "$SRC/batch.json" "$DST/" 2>/dev/null || true
  for j in "$SRC"/episode_*.json; do
    [ -e "$j" ] || continue
    s="$(basename "$j" .json)"
    [ -e "$DST/$s.json" ] && continue
    cp "$SRC/$s.npz" "$SRC/$s.sha256" "$DST/" && (cd "$DST" && sha256sum -c --quiet "$s.sha256") && cp "$j" "$DST/" && rm -f "$SRC/$s.npz" "$SRC/$s.sha256" "$SRC/$s.json" && : > "$SRC/$s.json"      # el .json vacío le dice al grabador que ese ya está
  done
}
count() { find "$DST" -name 'episode_*.json' | wc -l; }
collect
find "$SRC" -maxdepth 1 -name 'episode_*.taken' -delete      # turnos que dejó una corrida cortada
finish() {   # termine como termine, no deja simuladores corriendo ni pierde lo grabado
  local code=$?
  trap - EXIT INT TERM
  docker exec -u 0 "$C" pkill -TERM -f "[/]tmp/celda/record_demos.py" && echo "detengo los simuladores (lo grabado queda)" && sleep 6 || true
  collect || true
  echo "guardadas: $(count) de $TOTAL en $DST"
  exit "$code"
}
trap finish EXIT
trap 'exit 130' INT TERM
pids=()
for k in $(seq 0 $((N - 1))); do
  docker exec "$C" bash -c "cd /isaac-sim && export OMNI_KIT_ACCEPT_EULA=YES ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$((80 + k)) VISUOMOTOR_GIT_COMMIT=$COMMIT \
    LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:\${LD_LIBRARY_PATH:-}; exec ./python.sh /tmp/celda/record_demos.py $BOX_ISAAC/$WORLD $BOX_ISAAC/demos_sim/$NAME \
    --batch $BATCH --demos $ONLY --take-turns --instance $k $* > /tmp/celda/grabar_$k.log 2>&1" &
  pids+=($!)
  sleep 10
done
t0=$SECONDS; n0=$(count)
last=0
while kill -0 "${pids[@]}" 2>/dev/null || pgrep -P $$ docker >/dev/null; do
  sleep 10; collect
  n=$(count); m=$(((SECONDS - t0) / 60))
  [ "$m" -gt "$last" ] && last=$m && printf '%s  %d de %d guardadas, %d por hora\n' "$(date +%H:%M)" "$n" "$TOTAL" $(((n - n0) * 3600 / (SECONDS - t0)))
done
collect
docker exec "$C" bash -c "for k in \$(seq -s ' ' 0 $((N - 1))); do grep -ah '^TOTAL\|Traceback\|Error: \|holds another batch\|the world has no\|rebuild the world' /tmp/celda/grabar_\$k.log; done | cut -c1-220" || true
cp "$SRC/attempts.jsonl" "$DST/attempts.jsonl" 2>/dev/null || true
[ ! -f "$DST/batch.json" ] || python3 "$HERE/demo_recipe.py" --report "$DST" > "$DST/recipe_report.txt" || true
[ "$(count)" -ge "$TOTAL" ] && echo LISTO || echo "faltan $((TOTAL - $(count))): el motivo de cada una está en attempts.jsonl; el mismo comando las vuelve a intentar"
