#!/usr/bin/env bash
# Un intento de la política en el xArm5 real, FLUJO RÁPIDO: el servidor de política se lanza una vez por sesión y cada
# ensayo inicia su episodio con un servicio (sin relanzar policy_node: ahorra ~11 s o más por ensayo).
# ADVERTENCIA: flujo rápido: SIN PROBAR en la Jetson (2026-11-29); respaldo: run_trial.sh
#   tools/xarm5/real_trials/run_trial_fast.sh server-start            # una vez por sesión (MODEL_DIR, RESET_MAX_S, TE_K, N_ACTION_STEPS, DONE_MODE, POLICY_EXTRA_ARGS)
#   tools/xarm5/real_trials/run_trial_fast.sh server-status | server-stop
#   tools/xarm5/real_trials/run_trial_fast.sh server-switch           # server-stop + server-start (cambiar de modelo: MODEL=T5 ...)
#   tools/xarm5/real_trials/run_trial_fast.sh home   # vuelve a HOME3 con go_home3 (puente desarmado; sirve también para run_trial.sh)
#   tools/xarm5/real_trials/run_trial_fast.sh --dry-run               # etapa B (puente en dry-run, no mueve)
#   tools/xarm5/real_trials/run_trial_fast.sh trial ["c5 +90"]     # (QUICK=1 o 'trial --quick ["c5 +90"]': sin chequeo previo, ver abajo) siguiente número automático; etiqueta opcional (recomendado: celda y orientación como en las demos v8)
#   tools/xarm5/real_trials/run_trial_fast.sh next                  # qué número toca (también para run_trial.sh)
#   tools/xarm5/real_trials/run_trial_fast.sh N ["label"]           # número explícito (como antes)
#   tools/xarm5/real_trials/run_trial_fast.sh stop                  # termina SUAVEMENTE el intento en curso (otra terminal; desarma, no mueve)
# Requisitos: iguales a run_trial.sh (brazo en HOME3, puente lanzado por el usuario, cámara, parada de emergencia).
# Variables: JETSON, CONTAINER, SESSION, MAX_S, Z_MIN (como run_trial.sh) y MODEL_DIR (/ros_ws/model), RESET_MAX_S (5.0),
# MODEL = alias del modelo (e125, v7, ID completo T7_e30 o forma corta T7; ver model_alias.sh; si MODEL_DIR también está, deben coincidir).
# Si MODEL o MODEL_DIR están fijados, 'trial' comprueba antes de armar que el servidor corra con ese modelo; si no, solo informa.
# QUICK=1 (o --quick tras 'trial'): arranque lo antes posible, SIN chequeo previo. Se saltan preflight.py, grab_home3.py y
# run_config.py antes del intento (run_config.py corre DESPUÉS; la configuración de los nodos no cambia). Se mantiene la
# comprobación del modelo del servidor. El prechequeo mínimo (imagen y TCP a <= 20 mm de HOME3) y la pre-captura
# (pre.png, pre_depth.png, camera_info.json, pre_tcp_pose.json) los hace el vigilante ya armado, con el brazo quieto; si falla,
# no inicia el episodio y desarma. Imprime «orden -> primera acción» (aproximado: relojes PC y Jetson pueden diferir).
# SERVER_TIMEOUT (180). Solo en server-start (parámetros de policy_node; sin ellas queda el YAML):
#   TE_K=0.1 (temporal_ensemble_k), N_ACTION_STEPS=2 (n_action_steps), DONE_MODE=stop|free (free = el done no detiene:
#   enable_neural_auto_stop:=false), POLICY_EXTRA_ARGS="-p nombre:=valor ..." (genérica). Cada intento guarda run_config.json.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
JETSON=${JETSON:-jetson@172.16.35.107}; CONTAINER=${CONTAINER:-visuomotor_orin_inference}
SESSION=${SESSION:-$REPO/experiments/xarm5_real_trials/$(date +%F)}
source "$HERE/model_alias.sh"
MODEL_SET=0; { [ -n "${MODEL:-}" ] || [ -n "${MODEL_DIR:-}" ]; } && MODEL_SET=1
resolve_model_dir || exit 2
MODEL_DIR=${MODEL_DIR:-/ros_ws/model}; RESET_MAX_S=${RESET_MAX_S:-5.0}; SERVER_TIMEOUT=${SERVER_TIMEOUT:-180}
# Siguiente número de intento: 1 + el mayor trial_NNN de la sesión (base 10: trial_008 no es octal), o 1 si no hay
next_trial() {
  local m=0 d n
  for d in "$SESSION"/trial_[0-9]*; do
    [ -d "$d" ] || continue
    n=${d##*/trial_}; [[ $n =~ ^[0-9]+$ ]] || continue
    (( 10#$n > m )) && m=$((10#$n))
  done
  echo $((m + 1))
}
usage() { sed -n '2,20p' "$0" | grep -E '^#   tools' >&2; }
# Argumentos: se resuelven antes de tocar la Jetson (la etiqueta va siempre después de 'trial' o de N)
N=""; LABEL=""
case "${1:-}" in
  next) echo "siguiente intento: $(next_trial) (sesión: ${SESSION#$REPO/})"; exit 0 ;;
  server-start|server-stop|server-status|server-switch|home|--dry-run|stop) ;;
  trial) N=$(next_trial); shift
     if [ "${1:-}" = --quick ]; then QUICK=1; shift; fi
     LABEL="$*" ;;
  ''|*[!0-9]*) usage; exit 2 ;;
  *) N=$((10#$1)); shift; LABEL="$*"
     if [ -f "$SESSION/trial_$(printf %03d "$N")/monitor.json" ]; then
       echo "el intento $N ya existe; usa 'trial' o 'next'"; exit 1; fi ;;
esac
LABEL=${LABEL:-unlabeled}; QUICK=${QUICK:-0}
J="ssh -n -o BatchMode=yes $JETSON"
# Parada suave: un solo ssh, sin copiar scripts (se puede correr mientras 'trial' está en curso)
if [ "${1:-}" = stop ]; then
  $J "docker exec $CONTAINER touch /tmp/vtrials/STOP_TRIAL" && echo "parada suave pedida (el vigilante desarma y termina el intento)" \
    || { echo "no se pudo pedir la parada"; exit 1; }
  exit 0
fi
# Parámetros extra de policy_node (solo server-start): se combinan en POLICY_EXTRA_ARGS
PEA=""
if [ -n "${TE_K:-}" ]; then PEA="$PEA -p temporal_ensemble_k:=$TE_K"; fi
if [ -n "${N_ACTION_STEPS:-}" ]; then PEA="$PEA -p n_action_steps:=$N_ACTION_STEPS"; fi
case "${DONE_MODE:-stop}" in
  stop) ;;
  free) PEA="$PEA -p enable_neural_auto_stop:=false" ;;
  *) echo "DONE_MODE inválido: ${DONE_MODE} (stop|free)"; exit 2 ;;
esac
if [ -n "${POLICY_EXTRA_ARGS:-}" ]; then PEA="$PEA $POLICY_EXTRA_ARGS"; fi
PEA=${PEA# }
BEEP=$HERE/.beeps; [ -f "$BEEP/inicio.wav" ] || python3 "$HERE/make_beeps.py" "$BEEP"
play() { paplay "$1" 2>/dev/null || aplay -q "$1" 2>/dev/null || printf '\a'; }
# Todos los scripts de jetson/ al contenedor (sin reconstruir la imagen)
$J "rm -rf /tmp/vtrials_src && mkdir -p /tmp/vtrials_src" || { echo "sin conexión con $JETSON"; exit 1; }
scp -q -o BatchMode=yes "$HERE"/jetson/*.py "$HERE"/jetson/*.sh "$JETSON":/tmp/vtrials_src/ || { echo "sin conexión con $JETSON"; exit 1; }
$J "docker exec $CONTAINER mkdir -p /tmp/vtrials && docker cp /tmp/vtrials_src/. $CONTAINER:/tmp/vtrials/"
DX="docker exec -e MAX_S=${MAX_S:-45} -e Z_MIN=${Z_MIN:-0.15} -e MODEL_DIR=$MODEL_DIR -e RESET_MAX_S=$RESET_MAX_S -e QUICK=$QUICK -e SERVER_TIMEOUT=$SERVER_TIMEOUT -e 'POLICY_EXTRA_ARGS=$PEA' $CONTAINER /ros_ws/entrypoint.sh"
case "${1:-}" in
  server-start)
    timeout $((SERVER_TIMEOUT + 60)) $J "$DX bash /tmp/vtrials/policy_server.sh start" 2>&1 | grep -vE "UserWarning|warn\(|^$"
    exit "${PIPESTATUS[0]}" ;;
  server-switch)
    timeout 60 $J "$DX bash /tmp/vtrials/policy_server.sh stop" 2>&1 | grep -vE "UserWarning|warn\(|^$"
    timeout $((SERVER_TIMEOUT + 60)) $J "$DX bash /tmp/vtrials/policy_server.sh start" 2>&1 | grep -vE "UserWarning|warn\(|^$"
    exit "${PIPESTATUS[0]}" ;;
  server-stop)   timeout 60 $J "$DX bash /tmp/vtrials/policy_server.sh stop" 2>&1 | grep -vE "UserWarning|warn\(|^$"; exit 0 ;;
  server-status) timeout 60 $J "$DX bash /tmp/vtrials/policy_server.sh status" 2>&1 | grep -vE "UserWarning|warn\(|^$"; exit 0 ;;
  home)
    # MUEVE EL BRAZO: lo ejecuta el usuario a mano, una vez por vuelta a HOME3 (puente desarmado)
    play "$BEEP/inicio.wav"; timeout 120 $J "$DX python3 /tmp/vtrials/go_home3.py" 2>&1 | grep -vE "UserWarning|warn\(|^$"
    RC=${PIPESTATUS[0]}; play "$BEEP/fin.wav"; exit "$RC" ;;
  --dry-run)
    play "$BEEP/inicio.wav"; timeout 240 $J "$DX bash /tmp/vtrials/run_dry_run_fast.sh" 2>&1 | grep -vE "UserWarning|warn\(|^$"
    # Trae el registro y el log del dry-run al PC (quedaban solo dentro del contenedor)
    DR=$SESSION/dry_run_$(date +%H%M%S); mkdir -p "$DR"
    for f in dry_run_record.json policy_dry_run.log; do
      $J "docker cp $CONTAINER:/tmp/vtrials/$f /tmp/vtrials_$f" && scp -q -o BatchMode=yes "$JETSON:/tmp/vtrials_$f" "$DR/$f"; done
    echo "dry-run guardado en: $DR"
    play "$BEEP/fin.wav"; exit 0 ;;
esac
ORDER_T=$(date +%s.%N); date "+ORDEN intento $N %H:%M:%S.%3N"
T=$SESSION/trial_$(printf %03d "$N"); mkdir -p "$T"
if [ "$QUICK" = 1 ]; then echo "== intento $N ($LABEL): flujo rápido SIN chequeo previo (QUICK=1)"
else echo "== intento $N ($LABEL): chequeo previo (flujo rápido)"; fi
# Coherencia servidor <-> modelo pedido (antes de armar y sin gastar número de intento); un solo ssh para ambos datos
SRV=$(timeout 30 $J "docker exec $CONTAINER grep -E '^MODEL_(DIR|SHA256)=' /tmp/vtrials/policy_server.env" 2>/dev/null | tr -d '\r')
SRV_DIR=$(echo "$SRV" | grep -m1 '^MODEL_DIR=' | cut -d= -f2-)
SRV_SHA=$(echo "$SRV" | grep -m1 '^MODEL_SHA256=' | cut -d= -f2-)
if [ "$MODEL_SET" -eq 1 ]; then
  if [ "$SRV_DIR" != "$MODEL_DIR" ]; then
    echo "ABORTO: el servidor corre con ${SRV_DIR:-<desconocido>}; pediste $MODEL_DIR. Usa server-switch"
    rmdir "$T" 2>/dev/null; play "$BEEP/fin.wav"; exit 2; fi
  echo "modelo del servidor: $SRV_DIR (sha256 ${SRV_SHA:0:12})"
else
  echo "AVISO: modelo no fijado; el servidor corre con ${SRV_DIR:-<desconocido>} (sha256 ${SRV_SHA:0:12})"
fi
# Configuración REAL de los nodos (si falla, se avisa y se sigue); en modo rápido va DESPUÉS del intento
save_run_config() {
  if RC_JSON=$(timeout 30 $J "$DX python3 /tmp/vtrials/run_config.py" 2>/dev/null | grep -E '^\{') && [ -n "$RC_JSON" ]; then
    echo "$RC_JSON" > "$T/run_config.json"
  else
    echo "AVISO: no se pudo guardar run_config.json (sigue el intento)"
  fi
}
if [ "$QUICK" != 1 ]; then
PRE=$(timeout 60 $J "$DX python3 /tmp/vtrials/preflight.py --policy-server" 2>&1); RC=$?
echo "$PRE" | grep -vE "UserWarning|warn\("
if [ "$RC" -ne 0 ]; then
  echo "ABORTO: el chequeo previo falló (código $RC): no se arma nada"; rmdir "$T" 2>/dev/null; play "$BEEP/fin.wav"; exit 1; fi
timeout 60 $J "$DX python3 /tmp/vtrials/grab_home3.py >/dev/null 2>&1; docker cp $CONTAINER:/tmp/vtrials/pre.png /tmp/vtrials_pre.png" \
  && scp -q -o BatchMode=yes "$JETSON":/tmp/vtrials_pre.png "$T/pre.png"
# Profundidad alineada, camera_info y pose del TCP previos (opcionales: si faltan, el intento sigue)
for f in pre_depth.png camera_info.json pre_tcp_pose.json; do
  $J "docker cp $CONTAINER:/tmp/vtrials/$f /tmp/vtrials_$f" 2>/dev/null && scp -q -o BatchMode=yes "$JETSON:/tmp/vtrials_$f" "$T/$f" || echo "AVISO: sin $f"; done
save_run_config
fi
play "$BEEP/inicio.wav"; date "+INICIO intento $N %H:%M:%S"
timeout $((${MAX_S:-45} + 120)) $J "$DX bash /tmp/vtrials/run_attempt_fast.sh" 2>&1 | grep -E "arm:|vigilante|ABORTO|forzando|episode_state|stop_episode|servidor|armed=|Auto-Stop|ERROR" | cut -c1-180
date "+FIN intento $N %H:%M:%S"; play "$BEEP/fin.wav"
FILES="final.png tcp.npy policy.log monitor.json timeseries.npz final_depth.png final_tcp_pose.json tcp_pose.npy"
if [ "$QUICK" = 1 ]; then   # lo que en modo normal se trajo antes del intento (la pre-captura la hizo el vigilante)
  save_run_config; FILES="$FILES pre.png pre_depth.png camera_info.json pre_tcp_pose.json"; fi
for f in $FILES; do
  $J "docker cp $CONTAINER:/tmp/vtrials/$f /tmp/vtrials_$f" && scp -q -o BatchMode=yes "$JETSON:/tmp/vtrials_$f" "$T/$f"; done
# Orden -> primera acción (sello ROS de policy.log menos la hora de la orden en el PC; aproximado si los relojes difieren)
FA=$(grep -m1 "Primera acción del episodio" "$T/policy.log" 2>/dev/null | sed -n 's/.*\[INFO\] \[\([0-9][0-9]*\.[0-9]*\)\].*/\1/p')
if [ -n "$FA" ]; then echo "orden -> primera acción: $(awk -v a="$FA" -v b="$ORDER_T" 'BEGIN{printf "%.2f", a-b}') s (aprox.: relojes PC y Jetson pueden diferir)"
else echo "orden -> primera acción: no calculable"; fi
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "python3 tools/xarm5/real_trial_metrics.py --session '${SESSION#$REPO/}' --trial $N --label '$LABEL' 2>&1 | tail -2 && python3 tools/xarm5/plot_real_trial.py '${T#$REPO/}'"
