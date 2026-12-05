#!/usr/bin/env bash
# Caracterización por junta del Free-Drive (modo 2) del xArm5, desde el PC, en UNA sola entrada al modo libre. Mide qué
# tan libre (o dura) siente cada junta: el operador mueve UNA junta por tramo, con la voz como guía, y la sonda
# fd_probe.py (modo move, con el latido que exige el vigilante) graba todo el tramo. Después fd_joint_report.py calcula
# por junta el rango, el movimiento cruzado, la velocidad (mediana/p90/máx), las transiciones mover/quieto y un veredicto.
# El script NO arma ni mueve el brazo: solo pide entrar y salir del modo manual, con las manos del operador en el brazo.
# Requiere el puente ya corriendo (real, desarmado, free_drive_enabled:=true), p. ej. con fd_session.sh up.
#
#   tools/xarm5/freedrive/fd_joint_test.sh [--joints "1 2 3 4 5"] [--seconds 15] [--drift-seconds 15] [--sens N] [--yes]
#
#   --joints "L"        juntas a probar, en orden (defecto "1 2 3 4 5")
#   --seconds S         duración de cada tramo de junta (defecto 15)
#   --drift-seconds S   deriva SIN tocar el brazo al inicio (defecto 15; 0 = omitir)
#   --sens N            1..5, opcional: se fija en el driver antes de entrar (/xarm/set_teach_sensitivity + set_state 0,
#                       como fd_j5_test.sh); sin él manda el puente (free_drive_teach_sensitivity en cada ~/free_drive_on)
#   --max-free-s S      tope del modo libre del puente (defecto 180 = free_drive_max_duration_s); si la duración total
#                       estimada no queda por debajo, el script falla ANTES de empezar
#   --yes               no pregunta antes de entrar (la parada de emergencia debe estar a mano igual)
#
# Marcas: cada inicio/fin de tramo se sella con la HORA DE LA JETSON (date +%s.%N por ssh) para alinear con la columna
# recv del CSV de la sonda (también corre en la Jetson). Salidas, que NUNCA se sobrescriben (sufijo _HHMMSS), en
# experiments/freedrive_sessions/<fecha>/probe/:  fd_joint_<HHMMSS>.csv, fd_joint_marks_<HHMMSS>.json,
# fd_joint_report_<HHMMSS>.json.
# Variables: JETSON (jetson@172.16.35.107), CONTAINER (visuomotor_orin_inference), FD_DRYRUN=1 (imprime los comandos
#   remotos y locales en vez de ejecutarlos; sin red).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
JETSON=${JETSON:-jetson@172.16.35.107}; CONTAINER=${CONTAINER:-visuomotor_orin_inference}
DRY=${FD_DRYRUN:-0}
SSHO="-o BatchMode=yes -o ConnectTimeout=5"
BRIDGE_NS=/xarm5_bridge
PROBE_SRC=$HERE/fd_probe.py
JOINTS="1 2 3 4 5"; SECONDS_FD=15; DRIFT_S=15; SENS=""; YES=0; MAX_FREE_S=180
VOICE_EST=5          # segundos que se estiman por frase de voz (spd-say -w bloquea hasta terminar)
TS=$(date +%H%M%S)
OUT_DIR=$REPO/experiments/freedrive_sessions/$(date +%F)/probe
CSV_NAME=fd_joint_$TS.csv; MARKS=$OUT_DIR/fd_joint_marks_$TS.json; REPORT=$OUT_DIR/fd_joint_report_$TS.json
declare -A DESC=([1]="gire la base" [2]="mueva el hombro, suba y baje el brazo completo" [3]="doble el codo"
                 [4]="incline la muñeca arriba y abajo" [5]="gire la herramienta")

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
err() { echo "ERROR: $*" >&2; }
note_dry() { echo "[DRYRUN] $*" >&2; }

while [ $# -gt 0 ]; do
  case $1 in
    --joints) JOINTS=${2:?falta valor de --joints}; shift 2 ;;
    --seconds) SECONDS_FD=${2:?falta valor de --seconds}; shift 2 ;;
    --drift-seconds) DRIFT_S=${2:?falta valor de --drift-seconds}; shift 2 ;;
    --sens) SENS=${2:?falta valor de --sens}; shift 2 ;;
    --max-free-s) MAX_FREE_S=${2:?falta valor de --max-free-s}; shift 2 ;;
    --yes) YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) err "argumento desconocido: $1"; usage; exit 2 ;;
  esac
done
[[ $SECONDS_FD =~ ^[0-9]+$ && $SECONDS_FD -gt 0 ]] || { err "--seconds debe ser un entero > 0"; exit 2; }
[[ $DRIFT_S =~ ^[0-9]+$ ]] || { err "--drift-seconds debe ser un entero >= 0"; exit 2; }
[[ $MAX_FREE_S =~ ^[0-9]+$ ]] || { err "--max-free-s debe ser un entero"; exit 2; }
[ -z "$SENS" ] || [[ $SENS =~ ^[1-5]$ ]] || { err "--sens inválida: $SENS (rango 1..5)"; exit 2; }
for j in $JOINTS; do [[ $j =~ ^[1-5]$ ]] || { err "junta inválida: $j (1..5)"; exit 2; }; done
NJ=$(wc -w <<<"$JOINTS")
[ "$NJ" -gt 0 ] || { err "--joints vacío"; exit 2; }

# Duración estimada del modo libre: voz de inicio + deriva (con su voz) + cada junta (voz + tramo) + voz final + 2 s
EST_FREE=$(( VOICE_EST + (DRIFT_S > 0 ? VOICE_EST + DRIFT_S : 0) + NJ * (SECONDS_FD + VOICE_EST) + VOICE_EST + 2 ))
if [ "$EST_FREE" -ge "$MAX_FREE_S" ]; then
  err "duración estimada del modo libre $EST_FREE s >= tope del puente ${MAX_FREE_S} s (free_drive_max_duration_s): reduzca --seconds, --drift-seconds o las juntas"
  exit 2
fi
# Latido de la sonda: todo el tramo estimado + margen generoso (la voz y las llamadas ssh varían); al terminar se corta con SIGINT
PROBE_DUR=$(( EST_FREE + 40 ))

voz() {
  echo "[VOZ] $1"
  if [ "$DRY" = 1 ]; then return 0; fi
  if command -v spd-say >/dev/null; then spd-say -l es -r 0 -w "$1" 2>/dev/null || true; fi
}
espera() { if [ "$DRY" = 1 ]; then note_dry "sleep $1"; else sleep "$1"; fi; }
jh() {
  if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON: $*"; return 0; fi
  command ssh -n $SSHO "$JETSON" "$@"
}
jc() {
  if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -s <<'EOS'"; sed 's/^/[DRYRUN]   /' <<<"$1" >&2; return 0; fi
  printf '%s\n' "$1" | command ssh $SSHO "$JETSON" "docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -s"
}
kv() { local k=$1 t=${2//[\'\"]/}; tr ' ' '\n' <<<"$t" | grep -m1 "^$k=" | cut -d= -f2- || true; }
trigger() { jc "timeout 15 ros2 service call $BRIDGE_NS/$1 std_srvs/srv/Trigger '{}' 2>&1 | tail -3" || true; }
setint() {  # $1 servicio  $2 valor
  local o
  o=$(jc "timeout 15 ros2 service call $1 xarm_msgs/srv/SetInt16 '{data: $2}' 2>&1 | tail -3" || true)
  echo "  $1 data=$2 -> $o" >&2
  grep -o 'ret[=:] *-\?[0-9]\+' <<<"$o" | head -1 | grep -o '\-\?[0-9]\+$' || true
}
# Hora de la Jetson (epoch con ns) para alinear con la columna recv del CSV
jnow() { if [ "$DRY" = 1 ]; then echo "DRYRUN"; else jh "date +%s.%N" | tr -d '[:space:]'; fi; }

SEGS=()          # entradas JSON de los tramos
T_ON=""; T_OFF=""
write_marks() {
  [ "$DRY" = 1 ] && { note_dry "escribe $MARKS"; return 0; }
  mkdir -p "$OUT_DIR"
  local segs; segs=$(IFS=,; echo "${SEGS[*]:-}")
  printf '{\n "tool": "fd_joint_test.sh", "jetson": "%s", "seconds": %s, "drift_seconds": %s, "sens": "%s",\n "free_drive_on": %s, "free_drive_off": %s,\n "segments": [%s]\n}\n' \
    "$JETSON" "$SECONDS_FD" "$DRIFT_S" "$SENS" "${T_ON:-null}" "${T_OFF:-null}" "$segs" >"$MARKS"
}
# seg NOMBRE T0 T1
add_seg() { SEGS+=("{\"name\": \"$1\", \"t_start\": $2, \"t_end\": $3}"); }

FD_ON=0
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "$FD_ON" = 1 ]; then
    echo "Saliendo: cierro el modo libre (free_drive_off)" >&2
    trigger free_drive_off >/dev/null 2>&1 || true
    FD_ON=0
  fi
  write_marks 2>/dev/null || true
  jobs -p | xargs -r kill 2>/dev/null || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------------------------------------------------
echo "== Plan: juntas [$JOINTS] x ${SECONDS_FD} s; deriva ${DRIFT_S} s; modo libre estimado ${EST_FREE} s (tope ${MAX_FREE_S} s); latido de la sonda ${PROBE_DUR} s"
echo "== Chequeos (solo lectura)"
if [ "$DRY" = 1 ]; then
  note_dry "se comprueba: ssh; estado del puente; free_drive_enabled=True armed=False err=0 free_drive=False; mt_brake/mt_able = 31"
  jh true
  jc "timeout 6 ros2 topic echo --once $BRIDGE_NS/status --field data 2>/dev/null | grep -v '^WARNING' | head -1"
else
  jh true >/dev/null 2>&1 || { err "la Jetson no responde por ssh ($JETSON)"; exit 1; }
  ST=$(jc "timeout 6 ros2 topic echo --once $BRIDGE_NS/status --field data 2>/dev/null | grep -v '^WARNING' | head -1" || true)
  [ -n "$ST" ] || { err "el puente no publica $BRIDGE_NS/status (¿corre? fd_session.sh up)"; exit 1; }
  echo "  estado: $ST"
  bad=0
  chk() {  # clave esperado(s, separados por |)
    local v; v=$(kv "$1" "$ST")
    if [[ "|$2|" == *"|$v|"* ]]; then echo "  OK     $1=$v"; else echo "  FALLA  $1=${v:-<ausente>} (se esperaba $2)"; bad=1; fi
  }
  chk free_drive_enabled "True|true"
  chk armed "False|false"
  chk err "0"
  chk free_drive "False|false"
  for k in mt_brake mt_able; do
    v=$(kv $k "$ST"); v=${v//[^0-9bx]/}
    n=""; if [[ $v == 0b* ]]; then n=$((2#${v#0b})); elif [[ $v =~ ^(0x)?[0-9a-fA-F]+$ ]]; then n=$((v)); fi
    if [ "$n" = 31 ]; then echo "  OK     $k=$v (0b11111)"
    else echo "  FALLA  $k=${v:-<ausente>} (se esperaba 0b11111 = 31)"; bad=1; fi
  done
  if [ "$bad" = 1 ]; then err "chequeos fallidos: no se cambia nada"; exit 1; fi
fi
echo "== Versión de firmware (log del puente)"
FW=$(jc "grep -h 'VERSION' /tmp/vtrials/bridge_*.log 2>/dev/null | grep 'ROBOT_IP' | tail -1" || true)
if [ "$DRY" = 1 ]; then :; elif [ -n "$FW" ]; then echo "  $FW"; else echo "  (no encontrada en /tmp/vtrials/bridge_*.log)"; fi

echo "== Sonda al contenedor"
if [ "$DRY" = 1 ]; then
  note_dry "scp $PROBE_SRC $JETSON:/tmp/fd_probe.py"
  jh "docker cp /tmp/fd_probe.py $CONTAINER:/tmp/fd_probe.py"
  note_dry "mkdir -p $OUT_DIR"
else
  command scp -q $SSHO "$PROBE_SRC" "$JETSON:/tmp/fd_probe.py"
  jh "docker cp /tmp/fd_probe.py $CONTAINER:/tmp/fd_probe.py"
  mkdir -p "$OUT_DIR"
fi

if [ "$YES" = 0 ] && [ "$DRY" != 1 ]; then
  read -r -p "Entrar en Free-Drive (manos FUERA del brazo, parada de emergencia a mano)? [s/N] " r
  case $r in s|S) ;; *) echo "  cancelado"; exit 0 ;; esac
fi

if [ -n "$SENS" ]; then
  ret=$(setint /xarm/set_teach_sensitivity "$SENS")
  if [ "$DRY" != 1 ] && [ "$ret" != 0 ]; then err "set_teach_sensitivity $SENS devolvió ret=${ret:-?}; se aborta"; exit 1; fi
  ret=$(setint /xarm/set_state 0)
  if [ "$DRY" != 1 ] && [ "$ret" != 0 ]; then err "set_state 0 devolvió ret=${ret:-?}; se aborta"; exit 1; fi
  espera 2
fi

CSV_REMOTE=/tmp/$CSV_NAME; LOG=$(mktemp)
PROBE_CMD="docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -c 'python3 /tmp/fd_probe.py move --duration $PROBE_DUR --out $CSV_REMOTE'"
voz "Suelte el brazo."
if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON (segundo plano): $PROBE_CMD"; PID=""
else command ssh -n $SSHO "$JETSON" "$PROBE_CMD" >"$LOG" 2>&1 & PID=$!; fi
espera 2
FD_ON=1
out=$(trigger free_drive_on)
echo "  free_drive_on: $out"
if [ "$DRY" != 1 ] && ! grep -qi 'success[=:] *True' <<<"$out"; then
  voz "El modo libre no respondió. Abortando."
  trigger free_drive_off >/dev/null 2>&1 || true; FD_ON=0
  err "free_drive_on no devolvió success=True; se aborta"; exit 1
fi
T_ON=$(jnow)
T0=$SECONDS

if [ "$DRIFT_S" -gt 0 ]; then
  voz "No toque el brazo."
  t0=$(jnow); espera "$DRIFT_S"; t1=$(jnow)
  add_seg drift "${t0:-null}" "${t1:-null}"
fi

for J in $JOINTS; do
  # Salvaguarda: si no cabe otro tramo bajo el tope del puente, se detiene (el vigilante saldría del modo a los 180 s)
  if [ "$DRY" != 1 ] && [ $(( SECONDS - T0 + SECONDS_FD + 2 * VOICE_EST + 8 )) -ge "$MAX_FREE_S" ]; then
    echo "AVISO: sin tiempo bajo el tope del puente para J$J y las siguientes; se cierra el modo libre" >&2; break
  fi
  voz "Junta $J: ${DESC[$J]}."
  t0=$(jnow); espera "$SECONDS_FD"; t1=$(jnow)
  add_seg "J$J" "${t0:-null}" "${t1:-null}"
done

voz "Suelte el brazo."
espera 2
trigger free_drive_off >/dev/null; FD_ON=0
T_OFF=$(jnow)
voz "Modo libre cerrado."
# Detiene la sonda (el CSV se escribe al terminar) en vez de esperar el margen del latido
jc "pkill -INT -f '^python3 /tmp/fd_probe.py' 2>/dev/null || true" || true
if [ -n "$PID" ]; then wait "$PID" || true; fi
write_marks

echo "-- salida de la sonda"
cat "$LOG"; rm -f "$LOG"
jh "docker cp $CONTAINER:$CSV_REMOTE $CSV_REMOTE"
if [ "$DRY" = 1 ]; then
  note_dry "scp $JETSON:$CSV_REMOTE $OUT_DIR/$CSV_NAME"
  note_dry "python3 $HERE/fd_joint_report.py --csv $OUT_DIR/$CSV_NAME --marks $MARKS --out $REPORT"
  exit 0
fi
command scp -q $SSHO "$JETSON:$CSV_REMOTE" "$OUT_DIR/$CSV_NAME" || { err "no se pudo traer el CSV"; exit 1; }
echo; echo "== Informe"
python3 "$HERE/fd_joint_report.py" --csv "$OUT_DIR/$CSV_NAME" --marks "$MARKS" --out "$REPORT"
echo "CSV: $OUT_DIR/$CSV_NAME"; echo "Marcas: $MARKS"
