#!/usr/bin/env bash
# announce.sh "<texto>": muestra el texto en la terminal y lo dice en voz alta (español).
# Voz como fd_announcer.sh: spd-say -l es o espeak -v es; sin ninguno, solo texto. No toca la Jetson.
# Variables: VOICE_LANG (es), ANNOUNCE_NO_VOICE=1 (solo texto), ANNOUNCE_BIG=1 (texto destacado).
# También se puede 'source'ar para usar la función announce.
VOICE_LANG="${VOICE_LANG:-es}"
say() {
  [ "${ANNOUNCE_NO_VOICE:-0}" = 1 ] && return 0
  if command -v spd-say >/dev/null; then spd-say -l "$VOICE_LANG" -r 10 "$1" 2>/dev/null
  elif command -v espeak >/dev/null; then espeak -v "$VOICE_LANG" "$1" 2>/dev/null &
  fi
  return 0
}
announce() {
  if [ "${ANNOUNCE_BIG:-0}" = 1 ]; then printf '\n\033[1;97;44m %s \033[0m\n' "$1"; else printf '>>> %s\n' "$1"; fi
  say "$1"
}
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  [ $# -ge 1 ] || { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
  announce "$*"
fi
