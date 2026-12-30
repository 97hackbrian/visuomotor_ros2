#!/usr/bin/env bash
# Graba demostraciones en simulación con varios simuladores a la vez y las deja verificadas en datasets/raw_sim/<nombre>/ (fuera de git).
#   tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v1 500                         # 2 simuladores (portátil); las 5 herramientas se turnan
#   INSTANCIAS=3 tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v1 500 --elevada 0.3 --herramientas rociador,hoz
#   DESDE=250 tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v1 250              # la segunda mitad de un lote de 500, en otro equipo
# Si se corta, el mismo comando sigue donde quedó: los episodios completos no se repiten. Opciones: las de record_demos.py. Nada de ROS hace falta.
# RAM: cada simulador usa unos 6 GB. En la portátil (31 GB), 2 como máximo; el script no arranca si no hay lugar.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
NAME="${1:?nombre del crudo}"; TOTAL="${2:?cantidad}"; shift 2
N="${INSTANCIAS:-2}"
FROM="${DESDE:-0}"                            # primer número de demostración: para repartir un lote entre dos equipos
[[ "$FROM" =~ ^[0-9]+$ ]] || { echo "DESDE inválido: $FROM"; exit 1; }
WORLD="${MUNDO:-celda_xarm5.usda}"            # otro mundo de la misma carpeta, para ensayos
C="${ISAAC_CONTAINER:-$(docker ps -a --format '{{.Names}}' | grep '^isaac-sim-6.0' | head -1)}"
HOST_ISAAC="$(cd "${ROBO_IMITATE_DIR:-$REPO/../robo_imitate}/xarm_bringup/isaac" && pwd)"
BOX_ISAAC=/workspace/robo_imitate/xarm_bringup/isaac
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "nombre inválido: $NAME"; exit 1; }
[ -f "$HOST_ISAAC/$WORLD" ] || { echo "no existe $HOST_ISAAC/$WORLD"; exit 1; }
[ -n "$C" ] || { echo "no hay contenedor isaac-sim-6.0*"; exit 1; }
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
for f in "$HERE"/{record_demos,demo_writer,experts,simulated_bridge,virtual_control_box}.py "$HERE"/grabacion_params.yaml "$HERE"/usd_python.sh "$REPO"/visuomotor_bringup/visuomotor_bringup/xarm5_interface.py \
         "$REPO"/visuomotor_bringup/config/xarm5/{xarm5_real_params,xarm5_wrist_v2_params}.yaml; do docker cp "$f" "$C:/tmp/celda/" >/dev/null; done
docker exec -u 0 "$C" chown -R 1234:1234 /tmp/celda
docker exec -u 0 "$C" bash -c "mkdir -p $BOX_ISAAC/demos_sim/$NAME && chmod 777 $BOX_ISAAC/demos_sim $BOX_ISAAC/demos_sim/$NAME && chown 1234:1234 $BOX_ISAAC/demos_sim/$NAME"
DST="$REPO/datasets/raw_sim/$NAME"; SRC="$HOST_ISAAC/demos_sim/$NAME"
mkdir -p "$DST"
COMMIT="$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet -- tools/sim visuomotor_bringup || echo +cambios)"
collect() {   # pasa al repo lo que ya está completo (el .json se escribe al final) y borra de la carpeta de paso solo lo copiado y verificado
  local j s
  for j in "$SRC"/episode_*.json; do
    [ -e "$j" ] || continue
    s="$(basename "$j" .json)"
    [ -e "$DST/$s.json" ] && continue
    cp "$SRC/$s.npz" "$SRC/$s.sha256" "$DST/" && (cd "$DST" && sha256sum -c --quiet "$s.sha256") && cp "$j" "$DST/" && rm -f "$SRC/$s.npz" "$SRC/$s.sha256" "$SRC/$s.json" && : > "$SRC/$s.json"      # el .json vacío le dice al grabador que ese ya está
  done
}
count() { find "$DST" -name 'episode_*.json' | wc -l; }
collect
find "$SRC" -maxdepth 1 -name 'episode_*.tomada' -delete      # turnos que dejó una corrida cortada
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
    --demos $FROM:$((FROM + TOTAL)) --turnos --instancia $k $* > /tmp/celda/grabar_$k.log 2>&1" &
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
docker exec "$C" bash -c 'grep -ah "^TOTAL\|Traceback\|Error: " /tmp/celda/grabar_*.log | cut -c1-220' || true
cp "$SRC/resumen.jsonl" "$DST/resumen.jsonl" 2>/dev/null || true
[ "$(count)" -ge "$TOTAL" ] && echo LISTO || echo "faltan $((TOTAL - $(count))): el motivo de cada una está en resumen.jsonl; el mismo comando las vuelve a intentar"
