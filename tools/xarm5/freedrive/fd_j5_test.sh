#!/usr/bin/env bash
# Diagnóstico de la J5 (giro del TCP) del xArm5 en Free-Drive (modo 2), desde el PC. En el brazo real la J5 tomó solo
# 2 valores distintos en 63 s de modo libre mientras las otras juntas se movían. Hipótesis: sensibilidad de enseñanza
# baja (rango 1-5, defecto UFACTORY 3; el puente hoy no la fija). Para cada sensibilidad de la lista: la fija en el
# driver (/xarm/set_teach_sensitivity + set_state 0), entra en modo libre, el operador gira SOLO la muñeca y la sonda
# fd_probe.py (modo move, con el latido que exige el vigilante) mide el rango de cada junta.
# El script NO arma ni mueve el brazo: solo pide entrar y salir del modo manual, con las manos del operador en el brazo.
# Requiere el puente ya corriendo (real, desarmado, free_drive_enabled:=true), p. ej. con fd_session.sh up.
#
#   tools/xarm5/freedrive/fd_j5_test.sh [--sens "3 5"] [--seconds 25] [--yes]
#
#   --sens "L"    lista de sensibilidades (1..5), en orden (defecto "3 5")
#   --seconds S   duración del modo libre por sensibilidad (defecto 25)
#   --yes         no pregunta antes de cada entrada (la parada de emergencia debe estar a mano igual)
#
# Veredicto por sensibilidad según el rango de J5: >= 5 grados "J5 LIBERADA", < 1 grado "J5 BLOQUEADA", si no "DUDOSO".
# CSV de cada prueba (nunca se sobrescriben: sufijo de hora): experiments/freedrive_sessions/<fecha>/probe/fd_j5_sensN_HHMMSS.csv
# Variables: JETSON (jetson@172.16.35.107), CONTAINER (visuomotor_orin_inference), FD_DRYRUN=1 (imprime los comandos
#   remotos y locales en vez de ejecutarlos; sin red).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
JETSON=${JETSON:-jetson@172.16.35.107}; CONTAINER=${CONTAINER:-visuomotor_orin_inference}
DRY=${FD_DRYRUN:-0}
SSHO="-o BatchMode=yes -o ConnectTimeout=5"
BRIDGE_NS=/xarm5_bridge
PROBE_SRC=$HERE/fd_probe.py
SENS="3 5"; SECONDS_FD=25; YES=0
TS=$(date +%H%M%S)
OUT_DIR=$REPO/experiments/freedrive_sessions/$(date +%F)/probe

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
err() { echo "ERROR: $*" >&2; }
note_dry() { echo "[DRYRUN] $*" >&2; }

while [ $# -gt 0 ]; do
  case $1 in
    --sens) SENS=${2:?falta valor de --sens}; shift 2 ;;
    --seconds) SECONDS_FD=${2:?falta valor de --seconds}; shift 2 ;;
    --yes) YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) err "argumento desconocido: $1"; usage; exit 2 ;;
  esac
done
[[ $SECONDS_FD =~ ^[0-9]+$ ]] || { err "--seconds debe ser un entero"; exit 2; }
for n in $SENS; do [[ $n =~ ^[1-5]$ ]] || { err "sensibilidad inválida: $n (rango 1..5)"; exit 2; }; done

voz() {
  echo "[VOZ] $1"
  if [ "$DRY" = 1 ]; then return 0; fi
  if command -v spd-say >/dev/null; then spd-say -l es -r 0 -w "$1" 2>/dev/null || true; fi
}
# Pausa que en dry-run no espera
espera() { if [ "$DRY" = 1 ]; then note_dry "sleep $1"; else sleep "$1"; fi; }
# Remoto: jh en el host de la Jetson; jc dentro del contenedor con el entorno ROS (script por stdin)
jh() {
  if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON: $*"; return 0; fi
  command ssh -n $SSHO "$JETSON" "$@"
}
jc() {
  if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -s <<'EOS'"; sed 's/^/[DRYRUN]   /' <<<"$1" >&2; return 0; fi
  printf '%s\n' "$1" | command ssh $SSHO "$JETSON" "docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -s"
}
kv() { local k=$1 t=${2//[\'\"]/}; tr ' ' '\n' <<<"$t" | grep -m1 "^$k=" | cut -d= -f2- || true; }
# Llama un servicio Trigger del puente; imprime la respuesta
trigger() { jc "timeout 15 ros2 service call $BRIDGE_NS/$1 std_srvs/srv/Trigger '{}' 2>&1 | tail -3" || true; }
# Servicio SetInt16 del driver; devuelve el ret por stdout ("" si no se pudo leer)
setint() {  # $1 servicio  $2 valor
  local o
  o=$(jc "timeout 15 ros2 service call $1 xarm_msgs/srv/SetInt16 '{data: $2}' 2>&1 | tail -3" || true)
  echo "  $1 data=$2 -> $o" >&2
  grep -o 'ret[=:] *-\?[0-9]\+' <<<"$o" | head -1 | grep -o '\-\?[0-9]\+$' || true
}

FD_ON=0
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "$FD_ON" = 1 ]; then
    echo "Saliendo: cierro el modo libre (free_drive_off)" >&2
    trigger free_drive_off >/dev/null 2>&1 || true
    FD_ON=0
  fi
  jobs -p | xargs -r kill 2>/dev/null || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------------------------------------------------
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
else
  command scp -q $SSHO "$PROBE_SRC" "$JETSON:/tmp/fd_probe.py"
  jh "docker cp /tmp/fd_probe.py $CONTAINER:/tmp/fd_probe.py"
fi
if [ "$DRY" = 1 ]; then note_dry "mkdir -p $OUT_DIR"; else mkdir -p "$OUT_DIR"; fi

declare -A RANGE VERDICT
ORDER=()
for N in $SENS; do
  echo; echo "== Sensibilidad $N"
  if [ "$YES" = 0 ]; then
    read -r -p "Entrar en Free-Drive con sensibilidad $N (manos FUERA del brazo, parada de emergencia a mano)? [s/N] " r
    case $r in s|S) ;; *) echo "  se omite $N"; continue ;; esac
  fi
  ORDER+=("$N")
  ret=$(setint /xarm/set_teach_sensitivity "$N")
  if [ "$DRY" != 1 ] && [ "$ret" != 0 ]; then err "set_teach_sensitivity $N devolvió ret=${ret:-?}; se aborta"; exit 1; fi
  ret=$(setint /xarm/set_state 0)
  if [ "$DRY" != 1 ] && [ "$ret" != 0 ]; then err "set_state 0 devolvió ret=${ret:-?}; se aborta"; exit 1; fi
  espera 2

  voz "Prueba de la muñeca con sensibilidad $N. Suelte el brazo."
  CSV=/tmp/fd_j5_sens${N}_$TS.csv; LOG=$(mktemp)
  PROBE_CMD="docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -c 'python3 /tmp/fd_probe.py move --duration $((SECONDS_FD + 6)) --out $CSV'"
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
  T0=$SECONDS
  espera 1.5
  voz "Ahora gire solo la muñeca, la última junta, despacio a un lado y al otro. No mueva las otras juntas."
  if [ "$DRY" = 1 ]; then note_dry "sleep hasta $SECONDS_FD s desde free_drive_on"
  else rest=$((SECONDS_FD - (SECONDS - T0))); [ "$rest" -gt 0 ] && sleep "$rest"; fi
  voz "Suelte el brazo."
  espera 2
  trigger free_drive_off >/dev/null; FD_ON=0
  voz "Modo libre cerrado."
  if [ -n "$PID" ]; then wait "$PID" || true; fi

  echo "-- salida de la sonda (sens $N)"
  cat "$LOG"
  r5=$(grep -m1 '^ *J5:' "$LOG" | sed -n 's/.*(rango \([-0-9.]*\)).*/\1/p' || true)
  if [ -z "$r5" ]; then RANGE[$N]="n/d"; VERDICT[$N]="SIN DATOS (¿entró al modo 2?)"
  else
    RANGE[$N]=$r5
    VERDICT[$N]=$(awk -v r="$r5" 'BEGIN{ if (r>=5) print "J5 LIBERADA"; else if (r<1) print "J5 BLOQUEADA"; else print "DUDOSO" }')
  fi
  rm -f "$LOG"
  jh "docker cp $CONTAINER:$CSV $CSV"
  if [ "$DRY" = 1 ]; then note_dry "scp $JETSON:$CSV $OUT_DIR/fd_j5_sens${N}_$TS.csv"
  else command scp -q $SSHO "$JETSON:$CSV" "$OUT_DIR/fd_j5_sens${N}_$TS.csv" || err "no se pudo traer el CSV de $N"; fi
done

echo; echo "== Resumen"
printf '  %-6s %-14s %s\n' "sens" "rango J5 (gr)" "veredicto"
MIN_OK=""
for N in "${ORDER[@]}"; do
  [ "$DRY" = 1 ] && { RANGE[$N]="(dry-run)"; VERDICT[$N]="-"; }
  printf '  %-6s %-14s %s\n' "$N" "${RANGE[$N]}" "${VERDICT[$N]}"
  if [ "${VERDICT[$N]}" = "J5 LIBERADA" ] && { [ -z "$MIN_OK" ] || [ "$N" -lt "$MIN_OK" ]; }; then MIN_OK=$N; fi
done
echo
if [ -n "$MIN_OK" ]; then
  echo "Recomendación: fijar free_drive_teach_sensitivity: $MIN_OK en visuomotor_bringup/config/xarm5/xarm5_real_params.yaml"
elif [ "$DRY" = 1 ]; then echo "(dry-run: sin recomendación)"
else
  echo "Recomendación: ninguna sensibilidad liberó J5. Probar en UFACTORY Studio con el puente APAGADO (Manual Mode:"
  echo "¿gira J5?). Si tampoco gira allí, sospechar del controlador o del firmware (versión arriba)."
fi
