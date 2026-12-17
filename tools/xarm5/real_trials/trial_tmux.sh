#!/usr/bin/env bash
# trial_tmux.sh: sesión tmux visible para los ensayos del xArm5 real, con una tecla de parada suave.
#
# Uso:
#   trial_tmux.sh up                 crea la sesión (panel de arriba = intento, panel de abajo = stop_key.sh)
#                                    y abre una terminal gráfica adjunta (idempotente)
#   trial_tmux.sh run "<etiqueta>"   lanza UN intento en el panel de arriba (no bloquea)
#   trial_tmux.sh wait [timeout_s]   espera en silencio (600 s por defecto) a que termine el intento;
#                                    imprime las últimas 20 líneas y sale con el código del intento (124 = tiempo)
#   trial_tmux.sh status             sesión, clientes, paneles e intento en curso
#   trial_tmux.sh down               cierra la sesión y borra marcadores
#
# Variables:
#   TRIAL_TMUX_SESSION     sesión (defecto xarm_trials)
#   TRIAL_TMUX_NO_TERMINAL=1  no abre terminal gráfica (pruebas)
#   TRIAL_CMD              comando del intento (defecto <repo>/tools/xarm5/real_trials/run_trial_fast.sh trial);
#                          recibe la etiqueta como último argumento
#   TRIAL_FILTER           regex de líneas a mostrar (vacío = todo)
#   MAX_S Z_MIN MODEL MODEL_DIR SESSION JETSON CONTAINER RESET_MAX_S QUICK   se pasan al intento si están definidas
#   STOP_CMD               comando de parada del panel inferior (ver stop_key.sh)
# No mueve el robot por sí mismo: solo lanza lo que indique TRIAL_CMD.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
S="${TRIAL_TMUX_SESSION:-xarm_trials}"
TRIAL_CMD="${TRIAL_CMD:-$REPO/tools/xarm5/real_trials/run_trial_fast.sh trial}"
TRIAL_FILTER="${TRIAL_FILTER-chequeo|INICIO|vigilante|Auto-Stop|FIN|success_over|ERROR|ABORTO|AVISO|FALLA|RESUMEN}"
DONE="/tmp/xarm_trials_${S}.done"
RUNNING="/tmp/xarm_trials_${S}.running"
STOP_PANE="$S:0.1"
RUN_PANE="$S:0.0"

existe() { tmux has-session -t "=$S" 2>/dev/null; }
clientes() { tmux list-clients -t "=$S" 2>/dev/null | wc -l; }

abrir_terminal() {
  [ "${TRIAL_TMUX_NO_TERMINAL:-0}" = 1 ] && return 0
  [ "$(clientes)" -gt 0 ] && return 0
  if [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    echo "Sin entorno gráfico. Adjunta a mano:  tmux attach -t $S"; return 0
  fi
  if command -v gnome-terminal >/dev/null; then
    setsid -f gnome-terminal --title="Ensayo xArm5 ($S)" -- tmux attach -t "$S" >/dev/null 2>&1
  elif command -v x-terminal-emulator >/dev/null; then
    setsid -f x-terminal-emulator -e tmux attach -t "$S" >/dev/null 2>&1
  elif command -v kitty >/dev/null; then
    setsid -f kitty --title "Ensayo xArm5 ($S)" tmux attach -t "$S" >/dev/null 2>&1
  else
    echo "No hay terminal gráfica. Adjunta a mano:  tmux attach -t $S"
  fi
}

# Comando del panel de parada: el servidor tmux no hereda el entorno de quien llama, así que se pasan explícitas
cmd_stop_panel() {
  local c="env" v
  for v in STOP_CMD JETSON CONTAINER; do
    [ -n "${!v+x}" ] && c+=" $v=$(printf '%q' "${!v}")"
  done
  echo "$c ${PANEL_CMD:-$REPO/tools/xarm5/real_trials/stop_key.sh}"
}

lanzar_stop() {
  tmux respawn-pane -k -t "$STOP_PANE" -c "$REPO" "$(cmd_stop_panel)"
}

cmd_up() {
  if ! existe; then
    tmux new-session -d -s "$S" -n ensayo -c "$REPO" -x 200 -y 50
    tmux split-window -v -l 6 -t "$RUN_PANE" -c "$REPO" "$(cmd_stop_panel)"
    tmux send-keys -t "$RUN_PANE" "clear; echo 'Aquí corre el intento; lo lanza el agente. Abajo: S = parada suave.'" Enter
    tmux select-pane -t "$STOP_PANE"
    echo "Sesión $S creada."
  else
    # Si el panel de parada murió, se relanza
    if [ "$(tmux display-message -p -t "$STOP_PANE" '#{pane_dead}' 2>/dev/null)" = 1 ] \
       || ! tmux list-panes -t "$S:0" -F '#{pane_index}' | grep -qx 1; then
      tmux list-panes -t "$S:0" -F '#{pane_index}' | grep -qx 1 \
        || tmux split-window -v -l 6 -t "$RUN_PANE" -c "$REPO"
      lanzar_stop; echo "Panel de parada relanzado."
    else
      echo "Sesión $S ya existe; panel de parada vivo."
    fi
  fi
  abrir_terminal
}

cmd_run() {
  local etiqueta="${1:-}"
  existe || { echo "ERROR: no existe la sesión $S; ejecuta primero: $0 up" >&2; return 1; }
  local cmd; cmd="$(tmux display-message -p -t "$RUN_PANE" '#{pane_current_command}')"
  case "$cmd" in bash|zsh|sh|fish|dash) ;; *)
    echo "ERROR: el panel de arriba está ocupado ($cmd)" >&2; return 1;; esac
  if [ -e "$RUNNING" ]; then
    echo "ERROR: hay un intento en curso (marcador $RUNNING)" >&2; return 1
  fi
  local envs="" v
  for v in MAX_S Z_MIN MODEL MODEL_DIR SESSION JETSON CONTAINER RESET_MAX_S QUICK; do
    [ -n "${!v+x}" ] && envs+="$v=$(printf '%q' "${!v}") "
  done
  local filtro="cat"
  [ -n "$TRIAL_FILTER" ] && filtro="grep --line-buffered -E $(printf '%q' "$TRIAL_FILTER")"
  rm -f "$DONE"; : > "$RUNNING"
  local linea="clear; ${envs}${TRIAL_CMD} $(printf '%q' "$etiqueta") 2>&1 | ${filtro}; echo \${PIPESTATUS[0]} > $DONE; rm -f $RUNNING"
  tmux send-keys -t "$RUN_PANE" "$linea" Enter
  tmux select-pane -t "$STOP_PANE"
  echo "Intento lanzado. Marcador de fin: $DONE"
}

cmd_wait() {
  local t="${1:-600}" n=0
  while [ ! -e "$DONE" ]; do
    if [ "$n" -ge "$t" ]; then
      echo "Tiempo vencido ($t s) sin terminar el intento." >&2; return 124
    fi
    sleep 2; n=$((n + 2))
  done
  tmux capture-pane -p -J -S -200 -t "$RUN_PANE" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -n 20
  return "$(cat "$DONE" 2>/dev/null || echo 1)"
}

cmd_status() {
  if ! existe; then echo "Sesión $S: no existe"; return 0; fi
  echo "Sesión $S: existe; clientes adjuntos: $(clientes)"
  tmux list-panes -t "$S:0" -F '  panel #{pane_index}: #{pane_current_command}'
  if [ -e "$RUNNING" ]; then echo "Intento: EN CURSO"; else echo "Intento: ninguno en curso"; fi
  [ -e "$DONE" ] && echo "Último código de salida: $(cat "$DONE")"
  return 0
}

cmd_down() {
  existe && tmux kill-session -t "=$S"
  rm -f "$DONE" "$RUNNING"
  echo "Sesión $S cerrada."
}

case "${1:-}" in
  up) cmd_up ;;
  run) cmd_run "${2:-}" ;;
  wait) cmd_wait "${2:-600}" ;;
  status) cmd_status ;;
  down) cmd_down ;;
  *) sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;;
esac
