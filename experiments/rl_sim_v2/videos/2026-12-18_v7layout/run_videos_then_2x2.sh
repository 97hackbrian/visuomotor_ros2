#!/usr/bin/env bash
# Corre en el host (tmux x2_runner). Al terminar la base en la escena reconstruida: graba videos de algunos episodios en
# esa escena (las 4 poses ya grabadas en la escena actual, para comparar, y hasta 2 poses que cambiaron de resultado
# entre escenas) y después sigue con experiments/rl_sim_v2/eval_2x2_val/run_2x2.sh.
set -u
R=/home/hackbrian/Documents/gits/visuomotor_ros2; cd "$R" || exit 1
V=experiments/rl_sim_v2/diagnostics/2026-12-18_scene_v7layout
O=experiments/rl_sim_v2/videos/2026-12-18_v7layout
log() { echo "$(date '+%F %T') $*" | tee -a "$O/runner.log"; }

log "esperando el fin de la base en la escena reconstruida"
while [ ! -f "$V/runner_exit.txt" ]; do sleep 60; done
P=$(python3 - <<'PY'
import csv
V="experiments/rl_sim_v2/diagnostics/2026-12-18_scene_v7layout/eval_episodes.csv"
E="experiments/rl_sim_v2/equivalence/2026-12-17/"
try:
    r={x["pose_id"]: x["success"] for x in csv.DictReader(open(V))}
except FileNotFoundError:
    r={}
e={x["pose_id"]: x["success"] for x in csv.DictReader(open(E+"eval_episodes.csv"))}
e.update({x["pose_id"]: x["success"] for x in csv.DictReader(open(E+"eval_episodes_rerun.csv"))})
base=["id_val_007", "id_val_004", "id_val_019", "id_val_012"]
disc=[p for p in sorted(r) if p in e and r[p] != e[p] and p not in base]
disc=sorted(disc, key=lambda p: r[p] != "1")[:2]        # primero las que ganó la escena reconstruida
print(",".join(base + disc))
PY
)
log "poses: $P"
./tools/sim/run_headless_system.sh stop >> "$O/runner.log" 2>&1; sleep 15
tmux new-session -d -s vid_sim -c "$R" "VIEW_CAMERA=1 VIEW_CAM_POS=-0.42,-1.40,0.85 VIEW_CAM_TARGET=-0.42,-0.80,0.50 RENDER_PROFILE=gui CAMERA_RESOLUTION=native SIM_TOPIC_WAIT_S=600 ./tools/sim/run_headless_system.sh sim-only --instances 1 --stage new_world_3_v7layout.usda 2>&1 | tee $O/sim_launch.log; sleep 86400"
ok=0
for _ in $(seq 1 90); do
    grep -q "Pila(s) cinemática(s) cartesiana(s) activa(s)" "$O/sim_launch.log" 2>/dev/null && { ok=1; break; }
    sleep 10
done
if [[ $ok == 1 ]] && docker exec isaac-sim-6.0-wayland grep -a "Abriendo stage USD" /tmp/isaac_headless.log | tail -1 | grep -q "/new_world_3_v7layout.usda\.\.\."; then
    tools/sim/record_policy_videos.sh --out-dir "$O" --poses "$P" >> "$O/record.log" 2>&1
    log "videos terminados (rc=$?)"
else
    log "ERROR: la simulación con la vista externa no quedó lista o no abrió la escena reconstruida; sin videos"
fi
./tools/sim/run_headless_system.sh stop >> "$O/runner.log" 2>&1
tmux kill-session -t vid_sim 2>/dev/null
touch "$O/VIDEOS_DONE"
log "sigue run_2x2.sh"
exec experiments/rl_sim_v2/eval_2x2_val/run_2x2.sh
