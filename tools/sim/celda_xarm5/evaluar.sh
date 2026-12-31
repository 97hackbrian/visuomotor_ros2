#!/usr/bin/env bash
# Evalúa una política en la celda simulada (evaluar_politica.py dentro de Isaac; la política en el contenedor de ROS 2). No graba demostraciones.
#   tools/sim/celda_xarm5/evaluar.sh preparar experiments/celda_xarm5/evaluacion_sim_v1/posiciones.json --por-celda 10     # una vez
#   tools/sim/celda_xarm5/evaluar.sh experto  experiments/.../posiciones.json <nombre>                       # «política perfecta»: ~100 %
#   tools/sim/celda_xarm5/evaluar.sh quieta   experiments/.../posiciones.json <nombre>                       # no se mueve: 0 %
#   tools/sim/celda_xarm5/evaluar.sh modelo   experiments/.../posiciones.json <nombre> <checkpoint>          # una política entrenada
# Opciones extra (al final): las de evaluar_politica.py, p. ej. --solo 0:20. Resultados en experiments/celda_xarm5/evaluaciones/<nombre>/.
# Si se corta, el mismo comando sigue donde quedó. Un simulador a la vez: no arranca si hay una celda o un grabador abiertos.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
MODE="${1:?preparar|experto|quieta|modelo}"; POS="${2:?posiciones.json (ruta del repo)}"; shift 2
WORLD="${MUNDO:-celda_xarm5.usda}"
PORT="${PUERTO:-5791}"
C="${ISAAC_CONTAINER:-$(docker ps -a --format '{{.Names}}' | grep '^isaac-sim-6.0' | head -1)}"
R="${ROS_CONTAINER:-visuomotor_ros2}"
HOST_ISAAC="$(cd "${ROBO_IMITATE_DIR:-$REPO/../robo_imitate}/xarm_bringup/isaac" && pwd)"
BOX_ISAAC=/workspace/robo_imitate/xarm_bringup/isaac
[ -f "$HOST_ISAAC/$WORLD" ] || { echo "no existe $HOST_ISAAC/$WORLD"; exit 1; }
docker exec "$C" pgrep -f "[/]tmp/celda/(run_cell|record_demos|evaluar_politica).py" >/dev/null 2>&1 && { echo "ya hay una celda, un grabador o un evaluador corriendo en $C"; exit 1; }
docker exec "$C" nvidia-smi -L >/dev/null 2>&1 || { echo "el contenedor de Isaac no ve la GPU (ver grabar.sh)"; exit 1; }
docker exec "$C" mkdir -p /tmp/celda
for f in "$HERE"/{evaluar_politica,celda_sesion,experts,simulated_bridge,virtual_control_box}.py "$HERE"/{grabacion_params,evaluacion_params}.yaml \
         "$REPO"/visuomotor_bringup/visuomotor_bringup/xarm5_interface.py "$REPO"/visuomotor_bringup/config/xarm5/{xarm5_real_params,xarm5_wrist_v2_params}.yaml \
         "$REPO"/deploy/jetson/config/jetson_policy_params.yaml; do docker cp "$f" "$C:/tmp/celda/" >/dev/null; done
docker exec -u 0 "$C" chown -R 1234:1234 /tmp/celda
EV="$HOST_ISAAC/evaluaciones"; mkdir -p "$EV"; chmod 777 "$EV"
run_isaac() {   # argumentos de evaluar_politica.py
  docker exec "$C" bash -c "cd /isaac-sim && export OMNI_KIT_ACCEPT_EULA=YES ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=88 \
    LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:\${LD_LIBRARY_PATH:-}; ./python.sh /tmp/celda/evaluar_politica.py $BOX_ISAAC/$WORLD $*" 2>&1 \
    | grep --line-buffered -E "^(PREPARADAS|INTENTO|RESUMEN)|Traceback|^[A-Za-z]*(Error|Exception)\b|^  File " || true
}
if [ "$MODE" = preparar ]; then
  [ -e "$REPO/$POS" ] && { echo "ya existe $POS: las posiciones de una evaluación no se reescriben"; exit 1; }
  rm -f "$EV/posiciones_tmp.json"
  run_isaac preparar "$BOX_ISAAC/evaluaciones/posiciones_tmp.json" "$@"
  mkdir -p "$(dirname "$REPO/$POS")"
  cp "$EV/posiciones_tmp.json" "$REPO/$POS" && rm -f "$EV/posiciones_tmp.json" && echo "escrito $POS"
  exit 0
fi
NAME="${1:?nombre de la evaluación}"; shift
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "nombre inválido: $NAME"; exit 1; }
[ -f "$REPO/$POS" ] || { echo "no existe $POS"; exit 1; }
cp "$REPO/$POS" "$EV/$NAME.posiciones.json"
OUT="$EV/$NAME"; DST="$REPO/experiments/celda_xarm5/evaluaciones/$NAME"
mkdir -p "$OUT" "$DST"; chmod 777 "$OUT"
[ -f "$DST/intentos.csv" ] && [ ! -f "$OUT/intentos.csv" ] && cp -r "$DST/." "$OUT/"          # seguir donde quedó
SERVER=""
stop_server() { [ -n "$SERVER" ] && docker exec "$R" pkill -f "politica_servidor.py .*--puerto $PORT" 2>/dev/null || true; }
trap 'stop_server; cp -r "$OUT/." "$DST/" 2>/dev/null || true' EXIT
case "$MODE" in
  experto) run_isaac evaluar "$BOX_ISAAC/evaluaciones/$NAME.posiciones.json" "$BOX_ISAAC/evaluaciones/$NAME" --politica experto "$@" ;;
  quieta|modelo)
    if [ "$MODE" = quieta ]; then SARGS="--quieta"; else SARGS="--checkpoint ${1:?checkpoint}"; shift; fi
    docker exec -d -w /ros "$R" bash -c "exec python3 tools/sim/celda_xarm5/politica_servidor.py $SARGS --puerto $PORT > /tmp/politica_servidor_$PORT.log 2>&1"
    SERVER=1
    for _ in $(seq 1 120); do docker exec "$R" grep -q "^LISTA" /tmp/politica_servidor_$PORT.log 2>/dev/null && break; sleep 1; done
    docker exec "$R" grep "^LISTA" /tmp/politica_servidor_$PORT.log || { docker exec "$R" tail -20 /tmp/politica_servidor_$PORT.log; exit 1; }
    run_isaac evaluar "$BOX_ISAAC/evaluaciones/$NAME.posiciones.json" "$BOX_ISAAC/evaluaciones/$NAME" --politica servidor --puerto "$PORT" --etiqueta "$MODE" "$@" ;;
  *) echo "modo desconocido: $MODE"; exit 1 ;;
esac
cp "$REPO/$POS" "$DST/posiciones.json"
echo "resultados en $DST"
