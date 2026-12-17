#!/usr/bin/env bash
# trial_menu.sh: menú de una tecla para tomar intentos del xArm5 real sin el agente (panel inferior de tmux).
#
# Uso (panel inferior de la sesión de ensayos; ver el diff propuesto en el informe para trial_tmux.sh):
#   tools/xarm5/real_trials/trial_menu.sh
# Con un intento en curso (lanzado por el menú o por el agente con trial_tmux.sh run) solo atiende S = parada suave
# (igual que stop_key.sh). En reposo: N siguiente fila | M modelo | T libre | H home | V vista | E estado | P avance |
# I último inválido | D modo del done (stop/libre) | Q salir. Todo movimiento del brazo (home, intento) pide s/n.
#
# Variables: SCHEDULE (programa CSV; defecto campaign_2026-12/h0_10_schedule.csv), MAX_S (120), Z_MIN (nominal de la
#   fila; 0.15 en intentos libres), SESSION (carpeta de intentos; defecto la del día, como run_trial_fast.sh),
#   TRIAL_TMUX_SESSION, MENU_LINES (alto del panel, 16), ANNOUNCE_NO_VOICE=1.
# Modo del done: D alterna stop (el done detiene el brazo) y libre (el done solo se lee; terminas con S). En libre, N no
#   corre filas del programa y T registra siempre como exploratorio.
# Sustitutos para pruebas en seco (sin Jetson): RUN_FAST, LAB, TRIAL_TMUX, STOP_CMD, CAMPAIGN, VIEWCELLS, DONE_QUERY
#   (comando que imprime la salida de server-status o la línea POLICY_EXTRA_ARGS=...).
# La seguridad no cambia: el brazo solo se mueve por run_trial_fast.sh (puente, piso y vigilante intactos).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
cd "$REPO" || exit 1
RUN_FAST=${RUN_FAST:-$HERE/run_trial_fast.sh}
LAB=${LAB:-$HERE/lab.sh}
TRIAL_TMUX=${TRIAL_TMUX:-$HERE/trial_tmux.sh}
CAMPAIGN=${CAMPAIGN:-$HERE/campaign_log.py}
VIEWCELLS=${VIEWCELLS:-$HERE/view_cells.py}
STOP_CMD=${STOP_CMD:-$RUN_FAST stop}
SCHEDULE=${SCHEDULE:-$REPO/experiments/xarm5_real_trials/campaign_2026-12/h0_10_schedule.csv}
MAX_S=${MAX_S:-120}
export SESSION=${SESSION:-$REPO/experiments/xarm5_real_trials/$(date +%F)}
TS=${TRIAL_TMUX_SESSION:-}
[ -z "$TS" ] && [ -n "${TMUX:-}" ] && TS=$(tmux display-message -p '#S' 2>/dev/null)
TS=${TS:-xarm_trials}
export TRIAL_TMUX_SESSION=$TS
RUNNING=/tmp/xarm_trials_${TS}.running; DONE=/tmp/xarm_trials_${TS}.done
STATE_MODEL=/tmp/xarm_menu_${TS}.model
STATE_DONE=/tmp/xarm_menu_${TS}.done_mode
DONE_QUERY=${DONE_QUERY:-$RUN_FAST server-status}
source "$HERE/announce.sh"
[ -n "${TMUX:-}" ] && tmux resize-pane -y "${MENU_LINES:-16}" 2>/dev/null

# ---------- utilidades
rel() { echo "${1#$REPO/}"; }
flush_keys() { local _d; while IFS= read -rsn1 -t 0.05 _d; do :; done; }   # descarta teclas pulsadas mientras el menú estaba ocupado
limpiar_texto() { # quita secuencias de escape, caracteres de control y espacios de los extremos
  printf '%s' "$1" | LC_ALL=C sed -E $'s#\e\\[[0-9;?]*[ -/]*[@-~]##g; s#\eO.##g' | tr -d '[:cntrl:]' | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//'
}
leer_texto() { # $1 = pregunta; deja el texto limpio en TXT (readline en /dev/tty: sirve dentro de $( ))
  local t; flush_keys
  IFS= read -e -r -p "$1" t >/dev/tty 2>&1 || t=""
  TXT=$(limpiar_texto "$t")
}
jget() { python3 -c 'import sys,json; v=json.load(sys.stdin).get(sys.argv[1]); print("" if v is None else v)' "$1"; }
yn() { # pregunta s/n; devuelve 0 si s
  local k; flush_keys; printf '%s (s/n) ' "$1"; IFS= read -rsn1 k || return 1; echo "$k"
  [ "$k" = s ] || [ "$k" = S ]
}
orient_txt() {
  case "$1" in
    0) echo "hojas hacia arriba en la imagen (lejos de la base)" ;;
    +90|90) echo "hojas a la derecha" ;;
    -90) echo "hojas a la izquierda" ;;
    180) echo "hojas hacia la base" ;;
    *) echo "orientación $1" ;;
  esac
}
orient_voz() {
  case "$1" in
    0) echo "hojas lejos de la base" ;; +90|90) echo "hojas a la derecha" ;;
    -90) echo "hojas a la izquierda" ;; 180) echo "hojas hacia la base" ;; *) echo "orientación $1" ;;
  esac
}
last_trial_n() {
  local m=0 d n
  for d in "$SESSION"/trial_[0-9]*; do
    [ -d "$d" ] || continue; n=${d##*/trial_}; [[ $n =~ ^[0-9]+$ ]] || continue
    (( 10#$n > m )) && m=$((10#$n))
  done; echo "$m"
}
trial_dir_n() { printf '%s/trial_%03d' "$SESSION" "$1"; }
server_model() { # id del modelo del servidor (consulta; si no se puede, el último que fijó el menú)
  local p id=""
  p=$("$RUN_FAST" server-status </dev/null 2>/dev/null | grep -o '/ros_ws/model[A-Za-z0-9_./-]*' | head -1)
  case "$p" in
    "") ;; /ros_ws/model) id=e125 ;; /ros_ws/model_v7) id=v7 ;; /ros_ws/models/*) id=${p#/ros_ws/models/}; id=${id%%/*} ;;
  esac
  [ -z "$id" ] && [ -f "$STATE_MODEL" ] && id=$(cat "$STATE_MODEL")
  echo "$id"
}
model_ids() { printf "e125\nv7\n"; ls "$REPO/deploy/jetson/models" 2>/dev/null | grep -v '\.md$'; }
done_cached() { local m; m=$(cat "$STATE_DONE" 2>/dev/null); [ "$m" = free ] && echo free || echo stop; }
done_mode() { # stop|free: consulta al servidor; si no puede, el archivo de estado; por defecto stop
  local o; o=$(bash -c "$DONE_QUERY" </dev/null 2>/dev/null)
  if echo "$o" | grep -qE 'parámetros extra|POLICY_EXTRA_ARGS='; then
    if echo "$o" | grep -q 'enable_neural_auto_stop:=false'; then echo free; else echo stop; fi
  else done_cached; fi
}
switch_model() { # $1 = id; conserva el modo del done actual
  announce "Cambiando el servidor de política a $1"
  if DONE_MODE=$(done_mode) MODEL="$1" "$RUN_FAST" server-switch </dev/null; then echo "$1" > "$STATE_MODEL"; else announce "Falló el cambio de modelo"; return 1; fi
}

# ---------- parada suave y espera
parar() { printf '\033[1;31mdeteniendo...\033[0m\n'; bash -c "$STOP_CMD" </dev/null; }
esperar_fin() { # mientras haya un intento en curso solo atiende S
  [ -e "$RUNNING" ] || return 0
  printf '\033[1;33mINTENTO EN CURSO. S = parada suave\033[0m\n'
  local k rc
  while [ -e "$RUNNING" ]; do
    IFS= read -rsn1 -t 1 k; rc=$?
    [ $rc -gt 128 ] && continue
    if [ $rc -ne 0 ]; then sleep 1; continue; fi   # sin entrada: no hacer espera activa
    case "$k" in s|S) parar ;; esac
  done
  local n=0; while [ ! -e "$DONE" ] && [ $n -lt 10 ]; do sleep 1; n=$((n+1)); done
}
resumen_trial() { # $1 = carpeta; imprime y deja VOZ_FIN con la frase del final
  local T=$1 mj=$1/monitor.json
  VOZ_FIN=""
  if [ ! -f "$mj" ]; then echo "(sin monitor.json en $(rel "$T"))"; return; fi
  python3 - "$mj" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
for k in ("reason", "autostop_s", "inference_s", "z_min", "done_max", "done_cross_s", "auto_stop_enabled"):
    print(f"  {k}: {m.get(k)}")
PY
  VOZ_FIN=$(python3 - "$mj" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])); r = str(m.get("reason", "")).lower(); a = m.get("autostop_s")
if "autom" in r and a is not None: print(f"parada automática a {float(a):.0f} segundos")
elif "piso" in r or "vigilante" in r or "z" == r[:1]: print("parada por el piso")
elif "tiempo" in r or "max" in r: print("tiempo máximo")
else: print(r or "fin sin motivo registrado")
PY
)
}
CAUSAS=("cámara" "puente/driver" "herramienta movida" "modelo equivocado" "red" "S por error" "otra")
pedir_causa() {
  local i k c
  echo "Causa del intento inválido:" >&2
  for i in "${!CAUSAS[@]}"; do echo "  $((i+1)) ${CAUSAS[$i]}" >&2; done
  flush_keys; printf 'número: ' >&2; IFS= read -rsn1 k; echo "$k" >&2
  if [[ $k =~ ^[1-7]$ ]]; then c=${CAUSAS[$((k-1))]}; else c=otra; fi
  if [ "$c" = otra ]; then leer_texto 'describe: '; c=${TXT:-otra}; fi
  echo "$c"
}
registrar() { # row dir status model label [cause]
  python3 "$CAMPAIGN" record --schedule "$SCHEDULE" --row "$1" --trial-dir "$(rel "$2")" --status "$3" \
    --model "$4" --label "$5" --cause "${6:-}" --operator user
}
validar() { # row dir model label : pregunta si es válido y registra
  announce "¿Intento válido? Enter para sí, i para inválido"
  local k cause; flush_keys; IFS= read -rsn1 k
  if [ "$k" = i ] || [ "$k" = I ]; then cause=$(pedir_causa); registrar "$1" "$2" invalid "$3" "$4" "$cause"
  else registrar "$1" "$2" valid "$3" "$4"; fi
}

# ---------- vista
hacer_vista() { # $1 = celda a resaltar (opcional)
  local o p; o=$("$LAB" view </dev/null 2>&1); echo "$o" | tail -2
  p=$(echo "$o" | sed -n 's/.*vista guardada: //p' | tail -1)
  [ -n "$p" ] && [ -f "$p" ] || { echo "sin vista"; return 1; }
  local q=${p%.png}_cells.png
  python3 "$VIEWCELLS" "$p" "$q" ${1:+--highlight "$1"} && p=$q
  echo "vista: $(rel "$p")"
  [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null && { setsid -f xdg-open "$p" >/dev/null 2>&1; }
  return 0
}

# ---------- lanzar un intento en el panel de arriba y esperar
lanzar() { # model z_min label ; deja LANZADO_DIR (vacío si no se creó carpeta) y EXIT_CODE
  local before; before=$(last_trial_n)
  MODEL="$1" Z_MIN="$2" MAX_S="$MAX_S" "$TRIAL_TMUX" run "$3" </dev/null || { LANZADO_DIR=""; return 1; }
  sleep 1; esperar_fin
  EXIT_CODE=$(cat "$DONE" 2>/dev/null || echo "?")
  local after; after=$(last_trial_n)
  if (( 10#$after > 10#$before )); then LANZADO_DIR=$(trial_dir_n "$after"); else LANZADO_DIR=""; fi
  return 0
}

# ---------- opciones
opt_next() {
  if [ "$(done_mode)" = free ]; then
    echo "Modo libre activo: el programa se corre con parada por el done. Vuelve con D, o usa T para un intento exploratorio."; return
  fi
  local j; j=$(python3 "$CAMPAIGN" next --schedule "$SCHEDULE" --json) || return
  local row; row=$(echo "$j" | jget row)
  [ -z "$row" ] && { announce "Programa completo"; return; }
  local wave model label cell ori zmin changed why
  wave=$(echo "$j" | jget wave); model=$(echo "$j" | jget model); label=$(echo "$j" | jget label)
  cell=$(echo "$j" | jget cell); ori=$(echo "$j" | jget orientation); zmin=$(echo "$j" | jget z_min)
  changed=$(echo "$j" | jget config_changed); why=$(echo "$j" | jget why)
  echo "----"; echo "fila $row ($why) | ola $wave | modelo $model | etiqueta '$label' | Z_MIN ${Z_MIN:-$zmin} m"
  if [ "$changed" = True ]; then
    ANNOUNCE_BIG=1 announce "COLOCA LA HERRAMIENTA: celda ${cell#c}, orientación $ori: $(orient_txt "$ori")"
    say "Coloca la herramienta en la celda ${cell#c}, $(orient_voz "$ori")"
    local k
    while true; do
      flush_keys; printf 'V = ver la vista con las celdas | Enter = ya está colocada | n = cancelar: '; IFS= read -rsn1 k; echo
      case "$k" in v|V) hacer_vista "$cell" ;; n|N) return ;; '') break ;; esac
    done
  else
    ANNOUNCE_BIG=1 announce "MISMA POSICIÓN, no muevas la herramienta (celda ${cell#c}, orientación $ori)"
  fi
  local cur; cur=$(server_model)
  if [ "$cur" != "$model" ]; then
    echo "El servidor corre: ${cur:-desconocido}; la fila pide $model."
    yn "¿Cambiar el servidor a $model?" && switch_model "$model" || { echo "Cancelado."; return; }
  fi
  say "¿Mover a home tres?"
  if yn "¿Mover a HOME3?"; then "$RUN_FAST" home </dev/null || { announce "HOME3 falló"; return; }; fi
  say "¿Lanzar el intento?"
  yn "¿Lanzar el intento (fila $row, $model, Z_MIN ${Z_MIN:-$zmin}, MAX_S $MAX_S)?" || { echo "Cancelado."; return; }
  announce "Intento en marcha. S detiene"
  lanzar "$model" "${Z_MIN:-$zmin}" "$label" || return
  if [ -z "$LANZADO_DIR" ]; then announce "Intento abortado antes de armar; no se registra"; return; fi
  resumen_trial "$LANZADO_DIR"
  local n=${LANZADO_DIR##*trial_}; n=$((10#$n))
  say "intento $n terminado: ${VOZ_FIN:-sin resumen}"
  validar "$row" "$LANZADO_DIR" "$model" "$label"
}
opt_model() {
  local ids i k; mapfile -t ids < <(model_ids)
  for i in "${!ids[@]}"; do echo "  $((i+1)) ${ids[$i]}"; done
  flush_keys; printf 'número (otra tecla = cancelar): '; IFS= read -rsn1 k; echo
  [[ $k =~ ^[1-9]$ ]] && [ -n "${ids[$((k-1))]:-}" ] || { echo "Cancelado."; return; }
  yn "¿Cambiar el servidor a ${ids[$((k-1))]}? (reinicia policy_node)" && switch_model "${ids[$((k-1))]}"
}
opt_free() {
  local cur label m z row
  cur=$(server_model); [ -z "$cur" ] && { echo "Modelo del servidor desconocido: usa M primero."; return; }
  local libre=0; [ "$(done_mode)" = free ] && libre=1
  leer_texto 'Etiqueta (p. ej. "H0 c5 0"): '; label=$TXT; [ -z "$label" ] && { echo "Cancelado."; return; }
  [ $libre = 1 ] && case "$label" in *done-free*) ;; *) label="$label done-free" ;; esac
  z=${Z_MIN:-0.15}
  m=""; [ $libre = 0 ] && m=$(python3 "$CAMPAIGN" match --schedule "$SCHEDULE" --model "$cur" --label "$label" --json | jget row)
  row=""
  if [ $libre = 1 ]; then
    ANNOUNCE_BIG=1 announce "MODO LIBRE: el brazo NO se detiene por el done. Termínalo tú con S."
    say "Modo libre: el brazo no se detiene por el done. Termínalo tú con S."
  fi
  if [ -n "$m" ]; then
    yn "Coincide con la fila pendiente $m de $cur. ¿Registrarlo contra ella?" && { row=$m; z=${Z_MIN:-$(python3 "$CAMPAIGN" match --schedule "$SCHEDULE" --model "$cur" --label "$label" --json | jget z_min)}; }
  fi
  yn "¿Mover a HOME3?" && { "$RUN_FAST" home </dev/null || { announce "HOME3 falló"; return; }; }
  yn "¿Lanzar el intento (modelo $cur, '$label', Z_MIN $z, MAX_S $MAX_S)?" || { echo "Cancelado."; return; }
  announce "Intento en marcha. S detiene"
  lanzar "$cur" "$z" "$label" || return
  [ -z "$LANZADO_DIR" ] && { announce "Intento abortado antes de armar; no se registra"; return; }
  resumen_trial "$LANZADO_DIR"; local n=${LANZADO_DIR##*trial_}; say "intento $((10#$n)) terminado: ${VOZ_FIN:-sin resumen}"
  if [ -n "$row" ]; then validar "$row" "$LANZADO_DIR" "$cur" "$label"
  else registrar 0 "$LANZADO_DIR" exploratory "$cur" "$label"; fi
}
opt_done() {
  local cur new
  cur=$(done_mode)
  if [ "$cur" = free ]; then echo "Modo del done: LIBRE (el done solo se lee, terminas con S)"; new=stop
  else echo "Modo del done: stop (el done detiene el brazo)"; new=free; fi
  local mod; mod=$(server_model); [ -z "$mod" ] && { echo "Modelo del servidor desconocido: usa M primero."; return; }
  yn "¿Cambiar a $new? (reinicia el servidor con el mismo modelo, ~20 s)" || { echo "Cancelado."; return; }
  announce "Cambiando el modo del done a $new"
  if DONE_MODE="$new" MODEL="$mod" "$RUN_FAST" server-switch </dev/null; then
    echo "$new" > "$STATE_DONE"
    if [ "$new" = free ]; then announce "Modo libre activo: el done no detiene el brazo"; else announce "Modo stop activo: el done detiene el brazo"; fi
  else announce "Falló el cambio de modo del done"; fi
}
opt_home() { yn "¿Mover a HOME3? (mueve el brazo)" && "$RUN_FAST" home </dev/null; }
opt_status() { "$LAB" stack status </dev/null 2>&1 | tail -15; "$RUN_FAST" server-status </dev/null 2>&1 | tail -8; }
opt_invalid() {
  local j d row m l cause; j=$(python3 "$CAMPAIGN" last --schedule "$SCHEDULE" --json)
  d=$(echo "$j" | jget trial_dir); [ -z "$d" ] && { echo "Sin registros."; return; }
  row=$(echo "$j" | jget row); m=$(echo "$j" | jget model); l=$(echo "$j" | jget label)
  echo "Último: $d fila ${row:--} '$l' ($(echo "$j" | jget status))"
  yn "¿Marcarlo inválido?" || return
  cause=$(pedir_causa); registrar "${row:-0}" "$REPO/$d" invalid "$m" "$l" "$cause"
}

# ---------- bucle principal
nuevo=1
m0=$(done_mode); echo "$m0" > "$STATE_DONE"   # modo real del servidor al abrir el menú (la línea del menú usa esta caché)
while true; do
  if [ -e "$RUNNING" ]; then
    # intento lanzado por el agente (o por otro menú): solo S; al terminar, se muestra el resumen
    n0=$(last_trial_n); esperar_fin; n1=$(last_trial_n); nuevo=1
    if (( 10#$n1 > 0 )); then echo "Intento terminado (código $(cat "$DONE" 2>/dev/null || echo ?)); registro a cargo de quien lo lanzó."; resumen_trial "$(trial_dir_n "$n1")"; [ -n "${VOZ_FIN:-}" ] && say "intento $n1 terminado: $VOZ_FIN"; fi
    continue
  fi
  if [ "$nuevo" = 1 ]; then
    dm=$(done_cached); if [ "$dm" = free ]; then dtxt='\033[1;31m[done: LIBRE]\033[0m'; else dtxt='[done: stop]'; fi
    printf "\n\033[1mMENÚ\033[0m $dtxt  N siguiente | M modelo | T libre | H home | V vista | E estado | P avance | I inválido | D done | Q salir\n"; nuevo=0
  fi
  IFS= read -rsn1 -t 1 k; rc=$?
  [ $rc -gt 128 ] && continue
  [ $rc -ne 0 ] && break
  case "$k" in
    n|N) opt_next; nuevo=1 ;; m|M) opt_model; nuevo=1 ;; t|T) opt_free; nuevo=1 ;;
    h|H) opt_home; nuevo=1 ;; v|V) hacer_vista; nuevo=1 ;; e|E) opt_status; nuevo=1 ;;
    p|P) python3 "$CAMPAIGN" show --schedule "$SCHEDULE"; nuevo=1 ;; i|I) opt_invalid; nuevo=1 ;; d|D) opt_done; nuevo=1 ;;
    q|Q) echo "Menú cerrado (no se detuvo nada)."; exit 0 ;;
  esac
done
