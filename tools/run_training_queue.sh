#!/usr/bin/env bash
# Cola de entrenamientos: los corre UNO TRAS OTRO (regla de un entrenamiento pesado a la vez, AGENTS.md §22) con
# tools/train_with_monitor.sh, esperando a que termine el anterior. Pensado para encadenar corridas largas (p. ej. T1 ->
# T3 -> T6 del plan de alturas) sin que nadie tenga que estar mirando.
#
#   tools/run_training_queue.sh <archivo_cola> [--dry-run]
#
# Archivo de cola, una entrada por línea (las vacías y las que empiezan con # se ignoran):
#   wait  <run> [:: --epoch N]                   espera a que termine un entrenamiento YA lanzado (no lo lanza); con
#                                                --epoch exige además su checkpoint final (si no, la cola se detiene)
#   train <run> :: <argumentos de train.py sin --out_dir>
#   smoke <nombre> :: <argumentos de train.py sin --out_dir>   corrida corta en primer plano; si falla, la cola SALTA la
#                                                              siguiente entrada «train» (la que depende de ella)
#
# Una entrada «train» se considera exitosa si, al terminar el proceso, existe <run>/checkpoints/epoch_<N> con N = --epoch,
# o si se detuvo limpio por plazo (marca <run>/DEADLINE_STOP de tools/training_switch.sh y training_state.pt guardado).
# Si una entrada «train» o «wait» falla, la cola se DETIENE (no se encadenan entrenamientos sobre un fallo).
# Para cancelar lo que falta: touch visuomotor_core/outputs/QUEUE_STOP (se revisa entre entradas; la corrida en curso
# sigue: se para con su propio archivo STOP).
# Registro: visuomotor_core/outputs/training_queue.log (y la salida de cada corrida en su carpeta, como siempre).
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
QUEUE=${1:?falta el archivo de cola}
DRY=0; [ "${2:-}" = "--dry-run" ] && DRY=1
C=${CONTAINER:-visuomotor_ros2}
OUT=visuomotor_core/outputs
LOG=$OUT/training_queue.log
POLL_S=${QUEUE_POLL_S:-120}

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
running() { docker exec "$C" pgrep -f "[t]rain.py.*out_dir /ros/$OUT/$1( |$)" >/dev/null 2>&1; }
wait_run() {                       # espera a que termine el entrenamiento <run>
  while running "$1"; do sleep "$POLL_S"; done
}
final_epoch_ok() {                 # <run> <epoch>: ¿existe el checkpoint de la última época?
  [ -d "$OUT/$1/checkpoints/epoch_$2" ]
}
epoch_of() { grep -oE -- '--epoch[ =]+[0-9]+' <<<"$1" | grep -oE '[0-9]+$' || echo ""; }

[ -f "$QUEUE" ] || { echo "no existe la cola: $QUEUE"; exit 1; }
log "== cola $QUEUE (dry-run=$DRY)"
skip_next_train=0
while IFS= read -r line || [ -n "$line" ]; do
  line=${line%%$'\r'}
  [[ -z "${line// }" || "$line" =~ ^[[:space:]]*# ]] && continue
  if [ -f "$OUT/QUEUE_STOP" ]; then log "QUEUE_STOP encontrado: la cola se detiene"; exit 0; fi
  kind=${line%% *}; rest=${line#* }
  name=${rest%% ::*}; name=${name// /}
  args=""; [[ "$rest" == *"::"* ]] && args=${rest#*:: }
  case "$kind" in
    wait)
      log "esperando a que termine $name"
      [ "$DRY" = 1 ] && continue
      wait_run "$name"
      ep=$(epoch_of "$args")
      if [ -n "$ep" ] && ! final_epoch_ok "$name" "$ep"; then
        log "ERROR: $name terminó sin checkpoints/epoch_$ep (¿parada o falla?): la cola se detiene"; exit 1
      fi
      log "terminó $name"
      ;;
    smoke)
      log "prueba corta $name: train.py $args"
      if [ "$DRY" = 1 ]; then continue; fi
      if docker exec -u 1000 -w /ros "$C" bash -c "python3 visuomotor_core/train.py $args --out_dir /ros/$OUT/$name" \
           > "$OUT/$name.stdout" 2>&1; then
        log "prueba $name OK"
        find "$OUT/$name" \( -name '*.safetensors' -o -name 'training_state.pt' \) -delete 2>/dev/null || true
      else
        log "prueba $name FALLÓ (ver $OUT/$name.stdout): se salta la siguiente entrada train"
        skip_next_train=1
      fi
      ;;
    train)
      if [ "$skip_next_train" = 1 ]; then log "se salta $name (falló su prueba previa)"; skip_next_train=0; continue; fi
      ep=$(epoch_of "$args"); [ -n "$ep" ] || { log "ERROR: $name sin --epoch"; exit 1; }
      log "lanzando $name ($ep épocas): $args"
      if [ "$DRY" = 1 ]; then continue; fi
      # shellcheck disable=SC2086
      TRAIN_TMUX_SESSION="$name" tools/train_with_monitor.sh "$name" -- $args >> "$LOG" 2>&1
      sleep 60
      running "$name" || { log "ERROR: $name no arrancó (ver $OUT/$name.stdout)"; exit 1; }
      wait_run "$name"
      if final_epoch_ok "$name" "$ep"; then log "$name terminó OK (epoch_$ep)"
      elif [ -f "$OUT/$name/DEADLINE_STOP" ] && [ -f "$OUT/$name/training_state.pt" ]; then
        # parada limpia por plazo (tools/training_switch.sh --next-deadline): fin válido, la cola sigue
        log "$name detenido por plazo ($(cat "$OUT/$name/DEADLINE_STOP")): se considera terminado"
      else log "ERROR: $name terminó sin checkpoints/epoch_$ep (¿parada o falla?): la cola se detiene"; exit 1; fi
      ;;
    *) log "ERROR: entrada desconocida: $line"; exit 1 ;;
  esac
done < "$QUEUE"
log "== cola terminada"
