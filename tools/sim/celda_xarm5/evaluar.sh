#!/usr/bin/env bash
# Evalúa una política en la celda simulada (evaluar_politica.py dentro de Isaac; la política en el contenedor de ROS 2). No graba demostraciones.
#   tools/sim/celda_xarm5/evaluar.sh preparar experiments/celda_xarm5/evaluacion_sim_v10/posiciones.json --por-celda 10     # una vez
#   tools/sim/celda_xarm5/evaluar.sh experto  experiments/.../posiciones.json <nombre>                       # «política perfecta»: ~100 %
#   tools/sim/celda_xarm5/evaluar.sh quieta   experiments/.../posiciones.json <nombre>                       # no se mueve: 0 %
#   tools/sim/celda_xarm5/evaluar.sh modelo   experiments/.../posiciones.json <nombre> <checkpoint>          # una política entrenada
# Opciones extra (al final): las de evaluar_politica.py, p. ej. --solo 0:20. Resultados en experiments/celda_xarm5/evaluaciones/<nombre>/.
# Si se corta, el mismo comando sigue donde quedó. INSTANCIAS=2 reparte los intentos entre dos simuladores (portátil: 2 como mucho; escritorio: 3). No arranca si hay
# una celda, un grabador u otra evaluación abiertos.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
MODE="${1:?preparar|experto|quieta|modelo}"; POS="${2:?posiciones.json (ruta del repo)}"; shift 2
WORLD="${MUNDO:-celda_xarm5.usda}"
PORT="${PUERTO:-5791}"
N="${INSTANCIAS:-1}"
source "$HERE/rutas.sh"
R="${ROS_CONTAINER:-visuomotor_ros2}"
[ -f "$HOST_ISAAC/$WORLD" ] || { echo "no existe $HOST_ISAAC/$WORLD"; exit 1; }
docker exec "$C" pgrep -f "[/]tmp/celda/(run_cell|record_demos|evaluar_politica).py" >/dev/null 2>&1 && { echo "ya hay una celda, un grabador o un evaluador corriendo en $C"; exit 1; }
docker exec "$C" nvidia-smi -L >/dev/null 2>&1 || { echo "el contenedor de Isaac no ve la GPU (ver grabar.sh)"; exit 1; }
docker exec "$C" mkdir -p /tmp/celda
for f in "$HERE"/{evaluar_politica,jetson_loop,celda_sesion,demo_recipe,world_fingerprint,experts,simulated_bridge,virtual_control_box}.py "$HERE"/{grabacion_params,evaluacion_params,demo_recipe,environment_params}.yaml "$HERE"/usd_python.sh \
         "$REPO"/visuomotor_bringup/visuomotor_bringup/{xarm5_interface,self_collision}.py "$REPO"/visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.{yaml,npz} "$REPO"/visuomotor_bringup/config/xarm5/{xarm5_real_params,xarm5_wrist_v2_params}.yaml \
         "$REPO"/deploy/jetson/config/jetson_policy_params.yaml; do docker cp "$f" "$C:/tmp/celda/" >/dev/null; done
docker exec -u 0 "$C" chown -R 1234:1234 /tmp/celda
EV="$HOST_ISAAC/evaluaciones"; mkdir -p "$EV"; chmod 777 "$EV"
run_isaac() {   # argumentos de evaluar_politica.py; falla si el programa terminó con un error
  local log; log="$(mktemp)"
  docker exec "$C" bash -c "cd /isaac-sim && export OMNI_KIT_ACCEPT_EULA=YES ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=88 \
    LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:\${LD_LIBRARY_PATH:-}; ./python.sh /tmp/celda/evaluar_politica.py $BOX_ISAAC/$WORLD $*" 2>&1 \
    | grep --line-buffered -E "^(PREPARADAS|INTENTO|RESUMEN)|Traceback|(^|stderr\]: )[A-Za-z]*(Error|Exception)\b|^  File " | tee "$log" || true
  if grep -q Traceback "$log"; then rm -f "$log"; return 1; fi
  rm -f "$log"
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
stop_server() { [ -z "$SERVER" ] || for k in $(seq 0 $((N - 1))); do docker exec "$R" pkill -f "politica_servidor.py .*--puerto $((PORT + k))" 2>/dev/null || true; done; }
run_all() {   # los intentos, repartidos entre N simuladores
  local k pids=() mal=0
  for k in $(seq 0 $((N - 1))); do run_isaac evaluar "$BOX_ISAAC/evaluaciones/$NAME.posiciones.json" "$BOX_ISAAC/evaluaciones/$NAME" --instancia "$k" --de "$N" "$@" & pids+=($!); done
  for k in "${pids[@]}"; do wait "$k" || mal=1; done
  [ "$mal" = 0 ] || { echo "la evaluación terminó con un error: los resultados no valen"; exit 1; }
}
trap 'stop_server; cp -r "$OUT/." "$DST/" 2>/dev/null || true' EXIT
case "$MODE" in
  experto) run_all --politica experto "$@" ;;
  quieta|modelo)
    if [ "$MODE" = quieta ]; then SARGS="--quieta"; else SARGS="--checkpoint ${1:?checkpoint}"; shift; fi
    SERVER=1
    for k in $(seq 0 $((N - 1))); do
      p=$((PORT + k))
      docker exec -d -w /ros "$R" bash -c "exec python3 tools/sim/celda_xarm5/politica_servidor.py $SARGS --puerto $p > /tmp/politica_servidor_$p.log 2>&1"
      for _ in $(seq 1 120); do docker exec "$R" grep -q "^LISTA" /tmp/politica_servidor_$p.log 2>/dev/null && break; sleep 1; done
      docker exec "$R" grep "^LISTA" /tmp/politica_servidor_$p.log || { docker exec "$R" tail -20 /tmp/politica_servidor_$p.log; exit 1; }
    done
    run_all --politica servidor --puerto "$PORT" --etiqueta "$MODE" "$@" ;;
  *) echo "modo desconocido: $MODE"; exit 1 ;;
esac
cp "$REPO/$POS" "$DST/posiciones.json"
echo "resultados en $DST"
