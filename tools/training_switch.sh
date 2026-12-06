#!/usr/bin/env bash
# Cambio condicionado de entrenamiento (regla del usuario, 2026-12-06).
#
# A la hora de decisión revisa si la VALIDACIÓN del entrenamiento en curso sigue mejorando:
#   - si no mejora, lo detiene LIMPIO al cerrar su siguiente evaluación (checkpoint + training_state.pt, sin época a
#     medias ni evaluación final extra) y lanza la cola siguiente con tools/run_training_queue.sh;
#   - si mejora, le da UNA prórroga (--extend-min) y después cambia igual.
# Opcional: plazo duro para el primer entrenamiento de la cola siguiente (--next-run/--next-deadline): a esa hora, si
# sigue corriendo, se detiene con el mismo STOP limpio y se deja la marca DEADLINE_STOP, que run_training_queue.sh
# acepta como fin válido (la cola sigue con la entrada siguiente).
#
#   tools/training_switch.sh --run <run_actual> --decide-at "AAAA-MM-DD HH:MM" --queue <archivo_cola> \
#       [--extend-min 60] [--window-min 60] [--min-rel 0.01] [--min-f1 0.01] [--require <ruta>]... \
#       [--next-run <run> --next-deadline "AAAA-MM-DD HH:MM"] [--dry-run]
#
# Mejora = en las evaluaciones de validación de la ventana (--window-min antes de la decisión; si no hay ninguna, la
# última) el ADE o el FDE bajan al menos --min-rel (relativo) respecto del mejor anterior, o el F1 del término sube al
# menos --min-f1 (absoluto). Las horas se dan en hora LOCAL; eval_metrics.csv está en UTC (reloj del contenedor).
# --require: rutas que deben existir antes de detener el entrenamiento actual (p. ej. el dataset congelado que usa la
# cola siguiente); mientras falte alguna, el actual sigue entrenando (la GPU no queda ociosa).
# --dry-run: decide con los datos de ahora y muestra lo que haría, sin esperar, detener ni lanzar nada.
# Registro: visuomotor_core/outputs/training_switch.log
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
C=${CONTAINER:-visuomotor_ros2}
OUT=visuomotor_core/outputs
LOG=$OUT/training_switch.log
BOUNDARY_MAX_S=${SWITCH_BOUNDARY_MAX_S:-3600}   # espera máxima por la siguiente evaluación antes de detener igual

RUN=""; DECIDE=""; QUEUE=""; EXTEND=60; WINDOW=60; MIN_REL=0.01; MIN_F1=0.01; NEXT_RUN=""; NEXT_DL=""; DRY=0
REQUIRE=()
while [ $# -gt 0 ]; do
  case "$1" in
    --run) RUN=$2; shift 2 ;;
    --decide-at) DECIDE=$2; shift 2 ;;
    --queue) QUEUE=$2; shift 2 ;;
    --extend-min) EXTEND=$2; shift 2 ;;
    --window-min) WINDOW=$2; shift 2 ;;
    --min-rel) MIN_REL=$2; shift 2 ;;
    --min-f1) MIN_F1=$2; shift 2 ;;
    --require) REQUIRE+=("$2"); shift 2 ;;
    --next-run) NEXT_RUN=$2; shift 2 ;;
    --next-deadline) NEXT_DL=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "argumento desconocido: $1 (ver la cabecera de $0)"; exit 1 ;;
  esac
done
[ -n "$RUN" ] && [ -n "$DECIDE" ] && [ -n "$QUEUE" ] || { echo "faltan --run, --decide-at o --queue"; exit 1; }
[ -f "$QUEUE" ] || { echo "no existe la cola: $QUEUE"; exit 1; }
[ -f "$OUT/$RUN/eval_metrics.csv" ] || { echo "no existe $OUT/$RUN/eval_metrics.csv"; exit 1; }
if [ -n "$NEXT_RUN" ] || [ -n "$NEXT_DL" ]; then
  [ -n "$NEXT_RUN" ] && [ -n "$NEXT_DL" ] || { echo "--next-run y --next-deadline van juntos"; exit 1; }
  date -d "$NEXT_DL" +%s >/dev/null || exit 1
fi
DECIDE_TS=$(date -d "$DECIDE" +%s)

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
running() { docker exec "$C" pgrep -f "[t]rain.py.*out_dir /ros/$OUT/$1( |$)" >/dev/null 2>&1; }
sleep_until() {                       # <epoch_s>
  local now
  while now=$(date +%s); [ "$now" -lt "$1" ]; do sleep $(( $1 - now > 60 ? 60 : $1 - now )); done
}
val_rows() { local n; n=$(grep -c ',val,' "$OUT/$1/eval_metrics.csv" 2>/dev/null) || true; echo "${n:-0}"; }

# Regla de mejora sobre eval_metrics.csv (filas split=val con sello <= hora de decisión). Sale 0 = mejora, 1 = estancado,
# 2 = sin datos suficientes (se trata como estancado: no hay evidencia de mejora).
improvement() {                       # <run> <hasta_epoch_s>
  python3 - "$OUT/$1/eval_metrics.csv" "$2" "$((WINDOW * 60))" "$MIN_REL" "$MIN_F1" <<'PY'
import csv, sys, datetime as dt
path, until, window_s, min_rel, min_f1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
rows = []
for r in csv.DictReader(open(path)):
    if r.get("split") != "val":
        continue
    t = dt.datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
    if t <= until:
        rows.append((t, int(r["epoch"]), float(r["ade_mm"]), float(r["fde_mm"]), float(r["done_f1"])))
win = [x for x in rows if x[0] > until - window_s] or rows[-1:]
base = [x for x in rows if x not in win]
if not win or not base:
    print(f"SIN DATOS: {len(rows)} evaluaciones de validación hasta la hora de decisión")
    sys.exit(2)
bA, bF, bD = min(x[2] for x in base), min(x[3] for x in base), max(x[4] for x in base)
wA, wF, wD = min(x[2] for x in win), min(x[3] for x in win), max(x[4] for x in win)
gA, gF, gD = (bA - wA) / bA, (bF - wF) / bF, wD - bD
imp = gA >= min_rel or gF >= min_rel or gD >= min_f1
print(f"{'MEJORA' if imp else 'ESTANCADO'}: épocas {[x[1] for x in win]} frente al mejor anterior | "
      f"ADE {wA:.3f} vs {bA:.3f} mm ({100 * gA:+.2f} %) | FDE {wF:.3f} vs {bF:.3f} mm ({100 * gF:+.2f} %) | "
      f"F1 término {wD:.4f} vs {bD:.4f} ({gD:+.4f}) | umbral: {100 * min_rel:.1f} % en ADE/FDE o +{min_f1} en F1")
sys.exit(0 if imp else 1)
PY
}

# Detiene <run> limpio: espera su siguiente fila de validación (fin de época con evaluación y checkpoint) y crea STOP;
# train.py termina de guardar ese checkpoint y training_state.pt y sale al empezar la época siguiente.
stop_at_boundary() {                  # <run> <motivo>
  local run=$1 why=$2 n0 t_max
  if ! running "$run"; then log "$run ya no corre: nada que detener"; return 0; fi
  n0=$(val_rows "$run"); t_max=$(( $(date +%s) + BOUNDARY_MAX_S ))
  log "$why: $run se detendrá al cerrar su próxima evaluación (van $n0 de validación)"
  while running "$run" && [ "$(val_rows "$run")" -le "$n0" ] && [ "$(date +%s)" -lt "$t_max" ]; do sleep 10; done
  touch "$OUT/$run/STOP"
  log "STOP creado en $OUT/$run (validaciones: $(val_rows "$run"))"
  while running "$run"; do sleep 15; done
  mv "$OUT/$run/STOP" "$OUT/$run/STOP.$(date +%Y%m%dT%H%M%S)" 2>/dev/null || true
  log "$run detenido. Último checkpoint: $(ls "$OUT/$run/checkpoints" 2>/dev/null | sort -t_ -k2 -n | tail -1); " \
      "training_state.pt $(date -r "$OUT/$run/training_state.pt" '+%F %T' 2>/dev/null || echo 'NO EXISTE')." \
      "Reanudar: tools/train_with_monitor.sh $run --resume"
}

log "== cambio condicionado: $RUN -> cola $QUEUE | decisión $DECIDE (prórroga $EXTEND min, ventana $WINDOW min)" \
    "| requiere: ${REQUIRE[*]:-nada} | plazo de ${NEXT_RUN:-ninguno}: ${NEXT_DL:-ninguno} | dry-run=$DRY"
if [ "$DRY" = 1 ]; then
  rc=0; improvement "$RUN" "$DECIDE_TS" || rc=$?
  echo "(dry-run) código $rc -> $([ $rc = 0 ] && echo "prórroga hasta $(date -d "@$((DECIDE_TS + EXTEND * 60))" '+%F %T') y luego cambio" || echo "cambio en $DECIDE")"
  for p in "${REQUIRE[@]}"; do echo "(dry-run) requiere $p: $([ -e "$p" ] && echo existe || echo FALTA)"; done
  echo "(dry-run) cola siguiente:"; grep -vE '^\s*(#|$)' "$QUEUE" | cut -c1-160
  exit 0
fi

sleep_until "$DECIDE_TS"
rc=0; msg=$(improvement "$RUN" "$DECIDE_TS") || rc=$?
log "decisión: $msg"
if [ "$rc" = 0 ]; then
  SWITCH_TS=$((DECIDE_TS + EXTEND * 60))
  log "mejora: prórroga de $EXTEND min (cambio a las $(date -d "@$SWITCH_TS" '+%T'))"
  sleep_until "$SWITCH_TS"
fi
for p in "${REQUIRE[@]}"; do
  [ -e "$p" ] || log "esperando $p (mientras tanto $RUN sigue entrenando)"
  while [ ! -e "$p" ]; do sleep 60; done
done
stop_at_boundary "$RUN" "cambio"

setsid nohup tools/run_training_queue.sh "$QUEUE" >> "$OUT/training_queue.nohup.log" 2>&1 < /dev/null &
log "cola lanzada (PID $!): $QUEUE"

if [ -n "$NEXT_RUN" ]; then
  t0=$(date +%s)
  until running "$NEXT_RUN"; do
    [ $(( $(date +%s) - t0 )) -lt 900 ] || { log "ERROR: $NEXT_RUN no arrancó en 15 min: sin plazo"; exit 1; }
    sleep 20
  done
  log "$NEXT_RUN corriendo; plazo duro: $NEXT_DL"
  sleep_until "$(date -d "$NEXT_DL" +%s)"
  if running "$NEXT_RUN"; then
    echo "plazo $NEXT_DL (tools/training_switch.sh)" > "$OUT/$NEXT_RUN/DEADLINE_STOP"
    touch "$OUT/$NEXT_RUN/STOP"
    log "plazo: STOP creado en $OUT/$NEXT_RUN"
    while running "$NEXT_RUN"; do sleep 15; done
    mv "$OUT/$NEXT_RUN/STOP" "$OUT/$NEXT_RUN/STOP.$(date +%Y%m%dT%H%M%S)" 2>/dev/null || true
    log "$NEXT_RUN detenido por plazo. Último checkpoint: $(ls "$OUT/$NEXT_RUN/checkpoints" 2>/dev/null | sort -t_ -k2 -n | tail -1)"
  else
    log "$NEXT_RUN ya había terminado antes del plazo"
  fi
fi
log "== fin del cambio condicionado"
