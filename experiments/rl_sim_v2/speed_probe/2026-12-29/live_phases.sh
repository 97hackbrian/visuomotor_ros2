#!/usr/bin/env bash
# Un solo arranque; la sonda cambia de fase en vivo (30 s cada una). Uso: live_phases.sh ETIQUETA fase1,fase2,...
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$R" || exit 1; T=experiments/rl_sim_v2/speed_probe/2026-12-29/$1
N=$(awk -F, '{print NF}' <<< "$2"); ./tools/sim/run_headless_system.sh stop >/dev/null 2>&1; tmux kill-session -t hz_sim 2>/dev/null; sleep 5
tmux new-session -d -s hz_sim -c "$R" "SPEED_PROBE=1 SPEED_PROBE_PERIOD_S=10 SPEED_PHASES=$2 SPEED_PHASE_S=30 CAMERA_RESOLUTION=native RENDER_PROFILE=gui SIM_TOPIC_WAIT_S=600 ./tools/sim/run_headless_system.sh sim-only --stage new_world_3_v7layout.usda > $T.launcher.log 2>&1"
last="${2##*,}"
for _ in $(seq 1 100); do n=$(docker exec isaac-sim-6.0-wayland grep -a '^\[SPEED\] {' /tmp/isaac_headless.log 2>/dev/null | grep -c "\"phase\": \"$last\""); [ "${n:-0}" -ge 3 ] && break; sleep 5; done
docker exec isaac-sim-6.0-wayland grep -a -E '^\[SPEED\]|SIM_RENDER|tickRate' /tmp/isaac_headless.log > $T.speed.log
python3 - "$T.speed.log" <<'P'
import json,sys,collections
d=collections.OrderedDict()
for l in open(sys.argv[1]):
    if l.startswith('[SPEED] {'):
        j=json.loads(l[8:]); d.setdefault(j['phase'],[]).append(j)
for k,v in d.items():
    w=v[1:] or v; m=lambda q: sum(x[q] for x in w)/len(w)
    print(f"{k:14s} n={len(w)} act/s={m('updates_per_s'):5.1f} fisica/act={m('phys_per_update'):.2f} RTF_fisica={m('updates_per_s')*m('phys_per_update')/60:.3f}")
P
