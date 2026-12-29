#!/usr/bin/env bash
# Fidelidad del modo rápido: acciones grabadas de v7 reproducidas (respuesta del brazo) y episodios completos (agarre).
# Uso: fidelity.sh ETIQUETA RENDER_HZ [EPS_SYSID] [EPS_GRASP]    (RENDER_HZ 0 = modo normal). Extra: SIM_ENV="VAR=1 ..."
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$R" || exit 1; O=experiments/rl_sim_v2/speed_probe/2026-12-29/$1; mkdir -p "$O"
Z=/ros/datasets/_tmp_v7_done_fixed_stride10.zarr; SC=experiments/rl_sim_v2/diagnostics/2026-12-17/scripts
./tools/sim/run_headless_system.sh stop >/dev/null 2>&1; tmux kill-session -t hz_sim 2>/dev/null; sleep 5
tmux new-session -d -s hz_sim -c "$R" "env ${SIM_ENV:-} SIM_RENDER_HZ=$2 CAMERA_RESOLUTION=native RENDER_PROFILE=gui SIM_TOPIC_WAIT_S=600 ./tools/sim/run_headless_system.sh sim-only --stage new_world_3_v7layout.usda > $O/launcher.log 2>&1"
ok=0; for _ in $(seq 1 180); do grep -q "Pila(s) cinemática(s) cartesiana(s) activa(s)" "$O/launcher.log" 2>/dev/null && { ok=1; break; }; sleep 3; done
[[ $ok == 1 ]] || { echo "simulación no lista"; exit 1; }; sleep 10
E="source /opt/ros/jazzy/setup.bash && source install/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42"
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "$E && python3 tools/sim/measure_sim_rtf.py --duration 20 --warmup 1 --sim-rates" 2>&1 | tail -1 | tee "$O/rtf.json"
# La política necesita una imagen por período de control (20 por segundo simulado): sin eso la prueba no vale.
python3 -c "import json,sys; r=json.load(open('$O/rtf.json'))['image_per_sim_s']; sys.exit(not r>=19)" || { echo "imágenes insuficientes"; ./tools/sim/run_headless_system.sh stop >/dev/null 2>&1; exit 1; }
[[ -n "${3:-}" ]] && docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "$E && LABEL=$1 timeout 900 python3 $SC/replay_sysid.py $Z $3 $O/sysid.json" > "$O/sysid.log" 2>&1
[[ -n "${4:-}" ]] && docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "$E && timeout 1500 python3 $SC/replay_grasp.py $Z $4 $O/grasp.json" > "$O/grasp.log" 2>&1
[[ -n "${KEEP_SIM:-}" ]] || ./tools/sim/run_headless_system.sh stop >/dev/null 2>&1
python3 - "$O" <<'P'
import json,sys,os
o=sys.argv[1]
if os.path.exists(o+'/sysid.json'):
    for e in json.load(open(o+'/sysid.json'))['episodes']: print('brazo ep',e['episode'],'pasos',e['steps'],'pared_s',e['wall_s'],'pos_mm p50/p90',[round(x,2) for x in e['err_pos_mm']],'rot',[round(x,2) for x in e['err_rot_deg']],'final',round(e['final_pos_err_mm'],2))
if os.path.exists(o+'/grasp.json'):
    for e in json.load(open(o+'/grasp.json')): print('agarre ep',e['episode'],e['outcome'],'exito',e['task_success'],'dist_mm',round(e.get('dist_tcp_obj_at_close_mm',-1),1),'elev_m',e['max_lift_m'],'pasos',e['steps'],'pared_s',e['wall_s'])
P
