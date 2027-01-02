#!/usr/bin/env bash
# Keeps a training going on a computer that can hang (the desktop's i9-13900K: knowledge 23, section 11). It looks at whether the training writes, not only at whether its process exists: on 2026-12-12 two of them
# hung for hours with the process alive. If nothing is written for STALL seconds, or the process is gone before the end, it kills what is left of THAT training (its own process group) and resumes it from the last
# saved state. It never touches another program. It ends when the training ends, or if it is stopped with its STOP file.
#   TRAIN_RUNTIME=conda tools/train_watchdog.sh <run> [seconds without news: 600] [restarts at most: 12]       # in tmux; same variables, affinity and threads as the launch: the restarts inherit them
# What it does goes to visuomotor_core/outputs/<run>.watchdog.log
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO"
RUN="${1:?name of the run}"; STALL="${2:-600}"; MAX="${3:-12}"
OUT="visuomotor_core/outputs/$RUN"; LOG="$OUT.watchdog.log"; EVERY="${EVERY:-20}"
[ -f "$OUT.launch" ] || { echo "no $OUT.launch: launch it first with tools/train_with_monitor.sh"; exit 1; }
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
pids() { if [ "${TRAIN_RUNTIME:-docker}" = docker ]; then docker exec visuomotor_ros2 pgrep -f "[t]rain.py.*$RUN( |\$)"; else pgrep -f "[t]rain.py.*$RUN( |\$)"; fi; }
news() { local t=0 x f; for f in "$OUT"/training.log "$OUT"/training_metrics.csv "$OUT"/eval_metrics.csv "$OUT"/training_state.pt "$OUT.stdout" "$OUT.launch"; do x=$(stat -c %Y "$f" 2>/dev/null || echo 0); [ "$x" -gt "$t" ] && t=$x; done; echo "$t"; }
ended() { tail -n 60 "$OUT/training.log" 2>/dev/null | grep -q "guardados exitosamente"; }
finish_off() {
  local p; p="$(pids)"; [ -n "$p" ] || return 0
  if [ "${TRAIN_RUNTIME:-docker}" = docker ]; then docker exec visuomotor_ros2 pkill -KILL -f "train.py.*$RUN( |\$)"
  else for x in $p; do g=$(ps -o pgid= -p "$x" | tr -d ' '); [ -z "$g" ] || [ "$g" = "$(ps -o pgid= -p $$ | tr -d ' ')" ] || kill -KILL -- "-$g" 2>/dev/null; done; fi
  sleep 5
}
n=0; say "watching $RUN: $STALL s without news is too long"
while :; do
  sleep "$EVERY"
  quiet=$(($(date +%s) - $(news)))
  if [ -n "$(pids)" ]; then
    [ "$quiet" -ge "$STALL" ] || continue
    why="nothing written for $quiet s with the process alive"
  else
    ended && { say "the training has ended by itself"; exit 0; }
    [ ! -f "$OUT/STOP" ] || { say "stopped with its STOP file"; exit 0; }
    why="the process is gone before the end"
  fi
  n=$((n + 1)); say "restart $n: $why. Last lines:"; tail -n 3 "$OUT.stdout" 2>/dev/null | cut -c1-220 | tee -a "$LOG"
  [ "$n" -le "$MAX" ] || { say "GIVING UP after $MAX restarts"; exit 1; }
  finish_off
  if [ -f "$OUT/training_state.pt" ]; then
    tools/train_with_monitor.sh "$RUN" --resume >> "$LOG" 2>&1 && say "resumed from the last saved state" || say "it did not start: trying again"
  else                                                                         # nothing saved yet: from the beginning, and what there was is kept aside
    args="$(cat "$OUT.launch")"; [ ! -d "$OUT" ] || mv "$OUT" "$OUT.cut_$(date +%H%M%S)"
    eval "tools/train_with_monitor.sh \"$RUN\" -- $args" >> "$LOG" 2>&1 && say "started again from the beginning (nothing was saved yet)" || say "it did not start: trying again"
  fi
done
