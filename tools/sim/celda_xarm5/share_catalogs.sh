#!/usr/bin/env bash
# Takes recorded demonstrations to the computer that trains while they are being recorded: parts of 48, in a lighter copy (light_copy.py, some 1.4 GB each), by croc. The originals are only read.
#   CROC_SECRET=<word> tools/sim/celda_xarm5/share_catalogs.sh send    experiments/celda_xarm5/catalogs_v1 0:288 <work folder>       # on the computer that has them: each part leaves when it is complete
#   CROC_SECRET=<word> tools/sim/celda_xarm5/share_catalogs.sh receive experiments/celda_xarm5/catalogs_v1 0:288 <folder>            # on the other: they end in <folder>/catalogs_v1_<tool>/
# WHOLE=1 … send …     as they are, with the 640 x 480 pictures: to keep a second copy of the originals on another computer
# Both can be cut and started again: what already arrived is not sent twice. The part is checked (sha256) before it counts as received.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
MODE="${1:?send or receive}"; PLAN="$(cd "${2:?folder of the plan}" && pwd)"; RANGE="${3:?first:last}"; mkdir -p "${4:?folder}"; WORK="$(cd "$4" && pwd)"
: "${CROC_SECRET:?the word both computers agree on}"; export CROC_SECRET
RELAY="${RELAY:-4.getcroc.com:9009}"; EACH="${EACH:-48}"; NAME="$(basename "$PLAN")"; A="${RANGE%:*}"; B="${RANGE#*:}"
read -ra TOOLS <<< "$(python3 -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))['catalogs']))" "$PLAN/plan.json")"
PARTS=(); for t in "${TOOLS[@]}"; do for ((k = A; k < B; k += EACH)); do PARTS+=("$t:$k:$((k + EACH < B ? k + EACH : B))"); done; done
# When sending, the lighter copies in the work folder are deleted after the trip: it can never be a folder with originals
if [ "$MODE" = send ]; then case "$WORK/" in "$(realpath "$REPO/datasets/raw_sim")"/*) echo "$WORK holds the originals: give another folder for the work"; exit 1;; esac; fi
mkdir -p "$WORK/.parts"
say() { echo "$(date +%H:%M) $*"; }
have() { local n=0 k; for ((k = $3; k < $4; k++)); do [ -s "$1/${NAME}_$2/episode_$(printf %05d "$k").json" ] && n=$((n + 1)); done; echo $n; }
left=${#PARTS[@]}
while [ "$left" -gt 0 ]; do
  left=0; idle=1
  if [ "$MODE" = send ]; then
    for part in "${PARTS[@]}"; do
      IFS=: read -r t a b <<< "$part"; id="${NAME}_${t}_$(printf %05d "$a")_$(printf %05d "$b")"
      [ ! -f "$WORK/.parts/$id.sent" ] || continue
      left=$((left + 1))
      [ "$(have "$REPO/datasets/raw_sim" "$t" "$a" "$b")" = $((b - a)) ] || continue
      if [ ! -f "$WORK/$id.tar" ]; then
        FROM="$REPO/datasets/raw_sim"
        [ -n "${WHOLE:-}" ] || { FROM="$WORK"; nice -n 19 env JOBS="${JOBS:-3}" python3 "$HERE/light_copy.py" "$WORK" "$REPO/datasets/raw_sim/${NAME}_$t" --demos "$a:$b"; }
        (cd "$WORK" && { echo "${NAME}_$t/batch.json"; for ((k = a; k < b; k++)); do e="${NAME}_$t/episode_$(printf %05d "$k")"; printf '%s\n' "$e.npz" "$e.sha256" "$e.json"; done; } | tar cf "$id.part" -C "$FROM" -T - && mv "$id.part" "$id.tar" && sha256sum "$id.tar" > "$id.tar.sha256sum")
      fi
      say "sending $id, $(du -h "$WORK/$id.tar" | cut -f1)"; t0=$SECONDS
      if (cd "$WORK" && croc --yes --relay "$RELAY" send --code "$CROC_SECRET" "$id.tar" "$id.tar.sha256sum" </dev/null >> "$WORK/croc.log" 2>&1); then
        say "sent $id in $((SECONDS - t0)) s"; touch "$WORK/.parts/$id.sent"; rm -f "$WORK/$id.tar" "$WORK/$id.tar.sha256sum"; left=$((left - 1)); idle=0
        [ -n "${WHOLE:-}" ] || for ((k = a; k < b; k++)); do rm -f "$WORK/${NAME}_$t/episode_$(printf %05d "$k")".{npz,json,sha256}; done                       # the lighter copy is only for the trip
      else
        say "cut: $id goes again"; sleep 10
      fi
    done
  else
    for part in "${PARTS[@]}"; do IFS=: read -r t a b <<< "$part"; [ "$(have "$WORK" "$t" "$a" "$b")" = $((b - a)) ] || left=$((left + 1)); done
    [ "$left" -gt 0 ] || break
    in="$WORK/.parts/in"; mkdir -p "$in"; t0=$SECONDS
    if croc --yes --overwrite --relay "$RELAY" --out "$in" </dev/null >> "$WORK/croc.log" 2>&1 && (cd "$in" && sha256sum -c ./*.tar.sha256sum --status); then
      for f in "$in"/*.tar; do tar xf "$f" -C "$WORK"; say "received $(basename "$f" .tar) in $((SECONDS - t0)) s, $((left - 1)) parts to go"; done
      rm -f "$in"/*.tar "$in"/*.tar.sha256sum; idle=0
    fi
  fi
  [ "$idle" = 0 ] || sleep 15
done
say "ALL ${MODE/send/SENT}" | sed 's/receive/RECEIVED/'
