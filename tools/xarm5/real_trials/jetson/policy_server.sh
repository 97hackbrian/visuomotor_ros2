#!/usr/bin/env bash
# Flujo rápido (DENTRO del contenedor de la Jetson): servidor de política que se lanza UNA vez por sesión.
#   policy_server.sh start|stop|status
# El policy_node arranca en modo servicio (queda en IDLE); cada ensayo inicia su episodio con /policy_node/start_episode.
# Variables: MODEL_DIR, PARAMS, RESET_MAX_S (tope del RESET adaptativo), SERVER_TIMEOUT (espera de arranque), LOG.
# POLICY_EXTRA_ARGS: pares extra "-p nombre:=valor ..." al final de la línea de policy_node (p. ej. "-p temporal_ensemble_k:=0.1
# -p n_action_steps:=2"). Solo se aceptan pares -p (nombre [A-Za-z0-9_.]+, valor sin espacios, comillas ni ;|&$`).
# Al arrancar se escribe ENV_FILE (por defecto /tmp/vtrials/policy_server.env) con la configuración del servidor.
MODEL_DIR=${MODEL_DIR:-/ros_ws/model}
PARAMS=${PARAMS:-/ros_ws/install/visuomotor_ros2/share/visuomotor_ros2/config/policy_params.yaml}
RESET_MAX_S=${RESET_MAX_S:-5.0}
SERVER_TIMEOUT=${SERVER_TIMEOUT:-180}
LOG=${LOG:-/tmp/vtrials/policy_server.log}
POLICY_EXTRA_ARGS=${POLICY_EXTRA_ARGS:-}
ENV_FILE=${ENV_FILE:-/tmp/vtrials/policy_server.env}
PAT='policy_node .*episode_mode:=service'
# Valida POLICY_EXTRA_ARGS: solo pares "-p nombre:=valor"; deja los tokens en el arreglo EXTRA
EXTRA=()
check_extra_args() {
  local -a toks; read -r -a toks <<< "$POLICY_EXTRA_ARGS"
  local i=0 n=${#toks[@]}
  while [ "$i" -lt "$n" ]; do
    if [ "${toks[$i]}" != "-p" ] || [ $((i + 1)) -ge "$n" ] \
       || ! [[ ${toks[$((i + 1))]} =~ ^[A-Za-z0-9_.]+:=[^[:space:]\"\'\;\|\&\$\`]+$ ]]; then
      echo "ERROR: POLICY_EXTRA_ARGS inválido (solo pares '-p nombre:=valor' sin comillas ni ;|&\$\`): '$POLICY_EXTRA_ARGS'"
      return 1
    fi
    EXTRA+=("-p" "${toks[$((i + 1))]}"); i=$((i + 2))
  done
}
extra_text() { [ -n "${POLICY_EXTRA_ARGS// /}" ] && echo "$POLICY_EXTRA_ARGS" || echo "ninguno"; }
case "${1:-}" in
  start)
    if pgrep -f "$PAT" >/dev/null; then echo "servidor de política ya corriendo (pids: $(pgrep -f "$PAT" | tr '\n' ' '))"; exit 0; fi
    check_extra_args || exit 2
    mkdir -p "$(dirname "$LOG")" "$(dirname "$ENV_FILE")"
    printf 'MODEL_DIR=%s\nRESET_MAX_S=%s\nPOLICY_EXTRA_ARGS=%s\nDATE=%s\n' "$MODEL_DIR" "$RESET_MAX_S" \
        "$POLICY_EXTRA_ARGS" "$(date -Iseconds)" > "$ENV_FILE"
    # setsid + nohup + stdin/salida redirigidos: el proceso sobrevive al fin del docker exec que lo lanzó
    setsid nohup ros2 run visuomotor_ros2 policy_node --ros-args --params-file "$PARAMS" \
        -p checkpoint_path:="$MODEL_DIR" -p episode_mode:=service -p reset_adaptive:=true \
        -p reset_duration_s:="$RESET_MAX_S" "${EXTRA[@]}" < /dev/null > "$LOG" 2>&1 &
    PID=$!
    for i in $(seq 1 "$SERVER_TIMEOUT"); do
      grep -q "Servidor de política listo" "$LOG" 2>/dev/null && break
      if ! kill -0 "$PID" 2>/dev/null && ! pgrep -f "$PAT" >/dev/null; then
        echo "ERROR: el servidor murió durante el arranque; fin del log:"; tail -n 25 "$LOG"; exit 1; fi
      sleep 1
    done
    if ! grep -q "Servidor de política listo" "$LOG" 2>/dev/null; then
      echo "ERROR: el servidor no quedó listo en ${SERVER_TIMEOUT} s; fin del log:"; tail -n 25 "$LOG"; exit 1; fi
    grep -E "Arranque:|CUDA Graph capturado" "$LOG" | cut -c1-200
    echo "servidor de política listo (modelo $MODEL_DIR)"
    echo "parámetros extra: $(extra_text)"
    ;;
  stop)
    pids=$(pgrep -f "$PAT" | tr '\n' ' ')
    [ -z "$pids" ] && { echo "servidor de política no estaba corriendo"; exit 0; }
    kill -TERM $pids 2>/dev/null
    for i in $(seq 1 20); do pgrep -f "$PAT" >/dev/null || break; sleep 0.5; done
    if pgrep -f "$PAT" >/dev/null; then echo "forzando cierre del servidor"; kill -KILL $(pgrep -f "$PAT") 2>/dev/null; fi
    echo "servidor de política detenido"
    ;;
  status)
    if pgrep -f "$PAT" >/dev/null; then
      echo "servidor de política: CORRIENDO"
      echo "parámetros extra: $(grep -m1 '^POLICY_EXTRA_ARGS=' "$ENV_FILE" 2>/dev/null | cut -d= -f2- | sed 's/^$/ninguno/' || echo ninguno)"
      echo "episode_state: $(timeout 3 ros2 topic echo --once /policy_node/episode_state 2>/dev/null | grep -m1 data)"
      tail -n 8 "$LOG" 2>/dev/null | cut -c1-200
    else
      echo "servidor de política: APAGADO"; exit 1
    fi
    ;;
  *) echo "uso: policy_server.sh start|stop|status"; exit 2 ;;
esac
