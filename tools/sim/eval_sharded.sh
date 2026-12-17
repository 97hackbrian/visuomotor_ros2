#!/usr/bin/env bash
# Evaluación en paralelo: un eval_policies_sim.py por instancia de Isaac Sim (un dominio DDS cada una), con
# --shard k --num-shards N, y unión de los CSV en DIR/eval_episodes.csv. Se ejecuta en el HOST.
#
#   tools/sim/eval_sharded.sh --out-dir DIR [--instances N] [--base-domain D] [--dry-run] <args de eval_policies_sim.py>
#
# DIR es una ruta del contenedor (p. ej. experiments/rl_sim_v2/eval1 o /ros/...). Los dominios son
# D..D+N-1 (D = --base-domain, por defecto RL_ROS_DOMAIN_ID o 42; como run_headless_system.sh con --instances N).
# Los demás argumentos se pasan tal cual (no incluir --out-csv, --shard, --num-shards, --instance-id ni --n-sim-instances: este último vale N).
# Con --dry-run solo imprime los comandos.
set -u
ROS_CONTAINER="${ROS_CONTAINER:-visuomotor_ros2}"
EVAL_SCRIPT="${EVAL_SCRIPT:-tools/sim/eval_policies_sim.py}"
MERGE_SCRIPT="${MERGE_SCRIPT:-tools/sim/merge_eval_csv.py}"
# En Docker rootless, UID 0 del contenedor es el usuario del host y UID 1000 un subuid sin permiso en /ros.
if docker info --format '{{.SecurityOptions}}' 2>/dev/null | grep -q 'name=rootless'; then
    DOCKER_EXEC=(docker exec -w /ros "$ROS_CONTAINER")
else
    DOCKER_EXEC=(docker exec -u 1000 -w /ros "$ROS_CONTAINER")
fi
BASE_DOMAIN="${RL_ROS_DOMAIN_ID:-42}"
N=1; OUT_DIR=""; DRY=0; PASS=()
die() { echo "[eval_sharded] ERROR: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) OUT_DIR="${2:?}"; shift 2 ;;
        --instances) N="${2:?}"; shift 2 ;;
        --base-domain) BASE_DOMAIN="${2:?}"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --out-csv|--shard|--num-shards|--instance-id|--n-sim-instances) die "$1 lo pone este script" ;;
        -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) PASS+=("$1"); shift ;;
    esac
done
[[ -n "$OUT_DIR" ]] || die "falta --out-dir DIR"
[[ "$N" =~ ^[1-9][0-9]*$ ]] || die "--instances debe ser un entero >= 1"
[[ "$BASE_DOMAIN" =~ ^[0-9]+$ ]] || die "--base-domain debe ser un entero"

pass_q=""; for a in "${PASS[@]}"; do pass_q+=" $(printf %q "$a")"; done
ros_env() {  # $1 = dominio
    echo "source /opt/ros/jazzy/setup.bash; if [ -f /tmp/xarm_ws/install/setup.bash ]; then source /tmp/xarm_ws/install/setup.bash; fi; source /ros/install/setup.bash; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$1"
}

CSVS=(); CMDS=()
for ((k = 0; k < N; k++)); do
    d=$((BASE_DOMAIN + k))
    csv="${OUT_DIR%/}/eval_d${d}.csv"; CSVS+=("$csv")
    CMDS+=("$(ros_env "$d"); cd /ros; python3 ${EVAL_SCRIPT}${pass_q} --shard ${k} --num-shards ${N} --n-sim-instances ${N} --instance-id ${d} --out-csv $(printf %q "$csv") > $(printf %q "${OUT_DIR%/}/eval_d${d}.log") 2>&1")
done
MERGE="python3 ${MERGE_SCRIPT} --out $(printf %q "${OUT_DIR%/}/eval_episodes.csv") ${CSVS[*]}"

if [[ $DRY -eq 1 ]]; then
    echo "+ ${DOCKER_EXEC[*]} mkdir -p ${OUT_DIR}"
    for c in "${CMDS[@]}"; do echo "+ ${DOCKER_EXEC[*]} bash -c '$c' &"; done
    echo "+ wait; ${DOCKER_EXEC[*]} $MERGE"
    exit 0
fi

"${DOCKER_EXEC[@]}" mkdir -p "$OUT_DIR" || die "no se pudo crear $OUT_DIR"
PIDS=()
for c in "${CMDS[@]}"; do "${DOCKER_EXEC[@]}" bash -c "$c" & PIDS+=($!); done
RC=0
for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}" || { echo "[eval_sharded] la instancia $i (dominio $((BASE_DOMAIN + i))) terminó con error; ver ${OUT_DIR%/}/eval_d$((BASE_DOMAIN + i)).log" >&2; RC=1; }
done
# Se une lo que haya aunque una instancia haya fallado (las filas son reanudables), pero el código de salida lo refleja.
"${DOCKER_EXEC[@]}" bash -c "cd /ros; $MERGE" || RC=1
exit $RC
