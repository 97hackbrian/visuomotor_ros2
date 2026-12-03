#!/usr/bin/env bash
# Avisos por los parlantes durante la recolección en Free-Drive: con el brazo en la mano no se mira la pantalla.
# Lee el registro del recolector (tmux pipe-pane, lo prepara fd_session.sh collect) y, por cada línea
#   [VOZ] <texto>                                -> lo dice en voz alta (spd-say o espeak)
#   [BEEP] start|stop|saved|warn|error|motion    -> lo suena (.wav de make_fd_beeps.py; si faltan, sonidos freedesktop)
# Quita los códigos ANSI y los retornos de carro del tmux. No toca v8_announcer.sh.
#
#   tools/xarm5/freedrive/fd_announcer.sh <registro_del_recolector>
#   tools/xarm5/freedrive/fd_announcer.sh --test               # los seis pitidos y una frase
#   tools/xarm5/freedrive/fd_announcer.sh --beep error         # un solo pitido
# Variables: FD_VOICE_LANG (es), FD_BEEP_DIR (carpeta de los .wav; defecto tools/xarm5/freedrive/.beeps),
#            FD_ANNOUNCER_MUTE=1 (imprime en vez de sonar, para probar con un registro falso).
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
SND=/usr/share/sounds/freedesktop/stereo
VOICE_LANG=${FD_VOICE_LANG:-es}
BEEP_DIR=${FD_BEEP_DIR:-$HERE/.beeps}
MUTE=${FD_ANNOUNCER_MUTE:-0}

# Genera los .wav una vez, dentro del contenedor (el Python va solo allí); la carpeta .beeps queda en el repo
make_beeps() {
  [ "$MUTE" = 1 ] && return 0
  [ -f "$BEEP_DIR/start.wav" ] && return 0
  [ "$BEEP_DIR" = "$HERE/.beeps" ] || return 0
  docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/freedrive/make_fd_beeps.py tools/xarm5/freedrive/.beeps \
    >/dev/null 2>&1 || true
}
# Pitido: .wav propio, o el sonido freedesktop equivalente
declare -A FALLBACK=([start]=bell [stop]=complete [saved]=complete [warn]=dialog-warning [error]=dialog-error [motion]=alarm-clock-elapsed)
play_file() {
  local f=$1
  if command -v paplay >/dev/null; then paplay "$f" 2>/dev/null &
  elif command -v pw-play >/dev/null; then pw-play "$f" 2>/dev/null &
  elif command -v aplay >/dev/null; then aplay -q "$f" 2>/dev/null &
  fi
}
beep() {
  local kind=$1
  if [ "$MUTE" = 1 ]; then echo "BEEP $kind"; return 0; fi
  local w="$BEEP_DIR/$kind.wav" o="$SND/${FALLBACK[$kind]:-bell}.oga"
  if [ -f "$w" ]; then play_file "$w"; elif [ -f "$o" ]; then play_file "$o"; else printf '\a'; fi
}
say() {
  if [ "$MUTE" = 1 ]; then echo "VOZ $1"; return 0; fi
  if command -v spd-say >/dev/null; then spd-say -l "$VOICE_LANG" -r 10 "$1" 2>/dev/null
  elif command -v espeak >/dev/null; then espeak -v "$VOICE_LANG" "$1" 2>/dev/null &
  fi
}
stamp() { echo "[$(date +%H:%M:%S)] $*"; }

case "${1:-}" in
  --test)
    make_beeps
    for k in start stop saved warn error motion; do stamp "pitido $k"; beep "$k"; sleep 1.5; done
    say "Avisos de la recolección en modo libre activados"; exit 0 ;;
  --beep)   # un solo pitido (lo usa fd_session.sh emergency-exit): --beep start|stop|saved|warn|error|motion
    make_beeps; beep "${2:-error}"; sleep 1; exit 0 ;;
  ""|-h|--help) sed -n '2,12p' "$0"; exit 1 ;;
esac

LOG=$1
touch "$LOG"
make_beeps
stamp "escuchando $LOG"
tail -n 0 -F "$LOG" 2>/dev/null | while IFS= read -r line; do
  line=${line//$'\r'/}
  # quita secuencias ANSI (colores y movimientos de cursor del terminal); LC_ALL=C: en UTF-8 los rangos [@-~] fallan
  line=$(LC_ALL=C sed -E $'s|\x1B\\[[0-9;?]*[ -/]*[@-~]||g' <<<"$line")
  case "$line" in
    *"[VOZ] "*)
      txt=${line#*"[VOZ] "}; txt=${txt%"${txt##*[![:space:]]}"}
      [ -n "$txt" ] && { stamp "voz: $txt"; say "$txt"; } ;;
    *"[BEEP] "*)
      kind=${line#*"[BEEP] "}; kind=${kind%%[[:space:]]*}
      case "$kind" in
        start|stop|saved|warn|error|motion) stamp "pitido: $kind"; beep "$kind" ;;
      esac ;;
  esac
done
