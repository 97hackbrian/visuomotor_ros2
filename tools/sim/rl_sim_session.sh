#!/usr/bin/env bash
# Sesión tmux para el fine-tuning RL (DPPO) en Isaac Sim headless, con supervisión.
# Se ejecuta en el HOST; todo lo de Python/ROS corre en el contenedor con docker exec -u 1000.
#
#   tools/sim/rl_sim_session.sh up   --run NOMBRE [--iterations N] [--resume] [--seed S]
#                                    [--regions ARCHIVO] [--instances N] [--no-sim] [--dry-run]
#   tools/sim/rl_sim_session.sh status    --run NOMBRE
#   tools/sim/rl_sim_session.sh stop-train --run NOMBRE [--wait S]
#   tools/sim/rl_sim_session.sh down      --run NOMBRE [--yes] [--wait S] [--dry-run]
#   tools/sim/rl_sim_session.sh attach
set -u

# ---------------- Parámetros (se pueden sobrescribir con variables de entorno) ----------------
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROS_CONTAINER="${ROS_CONTAINER:-visuomotor_ros2}"
TMUX_SESSION="${RL_TMUX_SESSION:-rl_sim}"
ROS_DOMAIN="${RL_ROS_DOMAIN_ID:-42}"
CAMERA_TOPIC="${RL_CAMERA_TOPIC:-/rgb}"
JOINT_TOPIC="${RL_JOINT_TOPIC:-/joint_states}"
OUT_BASE_REL="${RL_OUT_BASE_REL:-visuomotor_core/outputs}"   # relativo al repo (= /ros en el contenedor)
DEFAULT_ITERATIONS="${RL_ITERATIONS:-20}"
WAIT_SIM_S="${RL_WAIT_SIM_S:-300}"          # espera máxima a /joint_states
PROBE_TIMEOUT_S="${RL_PROBE_TIMEOUT_S:-10}"
MONITOR_PERIOD_S="${RL_MONITOR_PERIOD_S:-10}"
MONITOR_HISTORY_S="${RL_MONITOR_HISTORY_S:-600}"
MONITOR_STALE_CAM_S="${RL_MONITOR_STALE_CAM_S:-30}"
STATUS_PERIOD_S="${RL_STATUS_PERIOD_S:-30}"
STOP_WAIT_S="${RL_STOP_WAIT_S:-600}"
LAUNCH_PKG="${RL_LAUNCH_PKG:-visuomotor_ros2}"
LAUNCH_FILE="${RL_LAUNCH_FILE:-rl_training.launch.py}"
TRAIN_PROC_PATTERN="${RL_TRAIN_PROC_PATTERN:-rl_train_node}"
SIM_SCRIPT="${RL_SIM_SCRIPT:-tools/sim/run_headless_system.sh}"
TZ_OFFSET="${RL_TZ_OFFSET:-$(date +%z)}"   # zona del HOST (el contenedor está en UTC)
# En Docker rootless, UID 0 del contenedor es el usuario del host y UID 1000 un subuid sin permiso en /ros.
if docker info --format '{{.SecurityOptions}}' 2>/dev/null | grep -q 'name=rootless'; then
    DOCKER_EXEC=(docker exec -w /ros "$ROS_CONTAINER")
else
    DOCKER_EXEC=(docker exec -u 1000 -w /ros "$ROS_CONTAINER")
fi

# Entorno ROS dentro del contenedor (una sola línea para poder citarlo con %q).
ROS_ENV="source /opt/ros/jazzy/setup.bash; if [ -f /tmp/xarm_ws/install/setup.bash ]; then source /tmp/xarm_ws/install/setup.bash; fi; source /ros/install/setup.bash; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=${ROS_DOMAIN}"

usage() { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
die() { echo "[rl_sim_session] ERROR: $*" >&2; exit 1; }
info() { echo "[rl_sim_session] $*"; }

DRY=0
# Ejecuta o, con --dry-run, solo imprime.
run() { if [[ $DRY -eq 1 ]]; then echo "+ $*"; else "$@"; fi; }

# ---------------- Argumentos ----------------
[[ $# -ge 1 ]] || usage 1
SUB="$1"; shift
RUN=""; ITER="$DEFAULT_ITERATIONS"; RESUME=0; SEED=""; REGIONS=""; NO_SIM=0; INSTANCES=1; YES=0; WAIT_S="$STOP_WAIT_S"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run) RUN="${2:?}"; shift 2 ;;
        --iterations) ITER="${2:?}"; shift 2 ;;
        --resume) RESUME=1; shift ;;
        --seed) SEED="${2:?}"; shift 2 ;;
        --regions) REGIONS="${2:?}"; shift 2 ;;
        --instances) INSTANCES="${2:?}"; shift 2 ;;
        --no-sim) NO_SIM=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --yes) YES=1; shift ;;
        --wait) WAIT_S="${2:?}"; shift 2 ;;
        -h|--help) usage 0 ;;
        *) die "argumento desconocido: $1" ;;
    esac
done

[[ "$INSTANCES" =~ ^[1-9][0-9]*$ ]] || die "--instances debe ser un entero >= 1"
# Dominios de los entornos: ROS_DOMAIN..ROS_DOMAIN+N-1 (run_headless_system.sh usa 42..42+N-1)
DOMAIN_IDS=(); for ((k = 0; k < INSTANCES; k++)); do DOMAIN_IDS+=($((ROS_DOMAIN + k))); done
DOMAIN_CSV="$(IFS=,; echo "${DOMAIN_IDS[*]}")"

need_run() { [[ -n "$RUN" ]] || die "falta --run NOMBRE"; [[ "$RUN" != */* ]] || die "--run es un nombre, no una ruta"; }
host_run_dir() { echo "${REPO_DIR}/${OUT_BASE_REL}/${RUN}"; }
cont_run_dir() { echo "/ros/${OUT_BASE_REL}/${RUN}"; }
# "Run iniciado": una sola definición, la de rl_supervisor_logic.py (la usa también el supervisor). Ignora supervisor.log.
run_started() { python3 "${REPO_DIR}/tools/sim/rl_supervisor_logic.py" run-started --run-dir "$(host_run_dir)"; }
session_exists() { tmux has-session -t "$TMUX_SESSION" 2>/dev/null; }
window_exists() { tmux list-windows -t "$TMUX_SESSION" -F '#W' 2>/dev/null | grep -qx "$1"; }

# Abre una ventana con el comando dado (cadena para sh -c), si no existe ya.
open_window() {
    local name="$1" cmd="$2"
    if [[ $DRY -eq 1 ]]; then echo "+ tmux new-window -t $TMUX_SESSION -n $name  [$cmd]"; return; fi
    if window_exists "$name"; then info "ventana '$name' ya existe: no se toca"; return; fi
    tmux new-window -t "$TMUX_SESSION" -n "$name" "$cmd"
}

git_hash() {
    local h; h="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    if [[ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]]; then h="${h}-dirty"; fi
    echo "$h"
}

wait_joint_states() {
    local dom="${1:-$ROS_DOMAIN}"
    if [[ $DRY -eq 1 ]]; then
        echo "+ esperar ${JOINT_TOPIC} (dominio ${dom}) hasta ${WAIT_SIM_S}s"; return 0
    fi
    local t0 now probe
    probe="${ROS_ENV}; export ROS_DOMAIN_ID=${dom}; timeout ${PROBE_TIMEOUT_S} ros2 topic echo --once ${JOINT_TOPIC} --qos-reliability best_effort > /dev/null 2>&1"
    t0=$(date +%s)
    info "esperando ${JOINT_TOPIC} en el dominio ${dom} (máx ${WAIT_SIM_S}s)..."
    while true; do
        if "${DOCKER_EXEC[@]}" bash -c "$probe"; then info "${JOINT_TOPIC} publica: simulación lista"; return 0; fi
        now=$(date +%s)
        if (( now - t0 > WAIT_SIM_S )); then
            echo "[rl_sim_session] ERROR: ${JOINT_TOPIC} no publica tras ${WAIT_SIM_S}s (dominio ${dom})." >&2
            echo "  Revise la ventana 'sim' (tmux attach -t ${TMUX_SESSION}) y /tmp/isaac_headless.log en el contenedor de Isaac." >&2
            return 1
        fi
        sleep 3
    done
}

cmd_up() {
    need_run
    local hrun crun; hrun="$(host_run_dir)"; crun="$(cont_run_dir)"
    if run_started && [[ $RESUME -eq 0 ]]; then
        die "el run '$RUN' ya existe (${hrun}). Use --resume para continuarlo o elija otro --run (no se sobrescriben corridas)."
    fi
    if [[ $RESUME -eq 1 && $DRY -eq 0 ]] && ! run_started; then
        die "--resume pedido pero '$hrun' no tiene un run iniciado (run_config.json, last/, checkpoints/ o CSV de iteraciones)"
    fi
    if [[ $DRY -eq 0 ]]; then
        command -v tmux >/dev/null || die "tmux no está instalado en el host"
        docker ps --format '{{.Names}}' | grep -qx "$ROS_CONTAINER" || die "el contenedor $ROS_CONTAINER no está corriendo (docker start $ROS_CONTAINER)"
    fi
    local hash resume_flag; hash="$(git_hash)"; resume_flag=$([[ $RESUME -eq 1 ]] && echo true || echo false)
    info "run=${RUN} iteraciones=${ITER} resume=${resume_flag} commit=${hash} instancias=${INSTANCES} (dominios ${DOMAIN_CSV})"

    run mkdir -p "$hrun"
    if ! session_exists; then
        if [[ $DRY -eq 1 ]]; then echo "+ tmux new-session -d -s $TMUX_SESSION -n main -c $REPO_DIR"
        else tmux new-session -d -s "$TMUX_SESSION" -n main -c "$REPO_DIR"
             tmux set-option -t "$TMUX_SESSION" remain-on-exit on >/dev/null
        fi
    fi

    # 1) Simulación (queda mostrando el log de Isaac; Ctrl+C la detiene).
    if [[ $NO_SIM -eq 0 ]]; then
        local sim_args="sim-only"
        if [[ $INSTANCES -gt 1 ]]; then
            [[ $ROS_DOMAIN -eq 42 ]] || die "con --instances > 1 la simulación usa los dominios 42..42+N-1 (run_headless_system.sh); RL_ROS_DOMAIN_ID debe ser 42"
            sim_args+=" --instances ${INSTANCES}"
        fi
        # Cámara: la base v7 necesita la resolución nativa (se grabó así); 256x256 es el valor de run_headless_system.sh
        local cam_res="${CAMERA_RESOLUTION:-native}"
        info "CAMERA_RESOLUTION=${cam_res}"
        [[ $DRY -eq 1 ]] || echo "$cam_res" > "$hrun/camera_resolution.txt"
        local sim_env="CAMERA_RESOLUTION=$(printf %q "$cam_res")"
        [[ -n "${ISAAC_CONTAINER:-}" ]] && sim_env+=" ISAAC_CONTAINER=$(printf %q "$ISAAC_CONTAINER")"
        [[ -n "${RENDER_PROFILE:-}" ]] && sim_env+=" RENDER_PROFILE=$(printf %q "$RENDER_PROFILE")"
        open_window sim "cd $(printf %q "$REPO_DIR") && ${sim_env} ./${SIM_SCRIPT} ${sim_args}"
        for d in "${DOMAIN_IDS[@]}"; do
            wait_joint_states "$d" || { info "abortando; la ventana 'sim' sigue abierta para revisar"; exit 2; }
        done
    else
        info "--no-sim: se asume Isaac corriendo"
        for d in "${DOMAIN_IDS[@]}"; do wait_joint_states "$d" || exit 2; done
    fi

    # 2) Entrenamiento.
    local launch="ros2 launch ${LAUNCH_PKG} ${LAUNCH_FILE} output_dir:=${crun}/ n_iterations:=${ITER} resume:=${resume_flag} git_commit:=${hash}"
    [[ -n "$SEED" ]] && launch+=" seed:=${SEED}"
    [[ -n "$REGIONS" ]] && launch+=" spawn_regions_file:=${REGIONS}"
    # Varios entornos: un dominio por instancia; el nodo y el monitor siguen en el primero (ROS_DOMAIN)
    [[ $INSTANCES -gt 1 ]] && launch+=" env_domain_ids:=${DOMAIN_CSV}"
    local train_script="${ROS_ENV}; ulimit -n 524288 2>/dev/null; cd /ros; ${launch}"
    local train_cmd; train_cmd="${DOCKER_EXEC[*]} bash -c $(printf %q "$train_script") 2>&1 | tee -a $(printf %q "$hrun/train.log"); echo '[train] process ended'"
    open_window train "$train_cmd"

    # 3) Monitor de imagen.
    local mon_script="${ROS_ENV}; python3 tools/sim/rl_monitor.py --run-dir ${crun} --camera-topic ${CAMERA_TOPIC} --period-s ${MONITOR_PERIOD_S} --history-every-s ${MONITOR_HISTORY_S} --stale-camera-s ${MONITOR_STALE_CAM_S} --tz-offset ${TZ_OFFSET}"
    open_window monitor "${DOCKER_EXEC[*]} bash -c $(printf %q "$mon_script")"

    # 4) Estado periódico.
    local st="while true; do clear; date; ${DOCKER_EXEC[*]} python3 tools/sim/rl_status.py --run-dir ${crun} --tz-offset ${TZ_OFFSET}; echo; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; free -m; sleep ${STATUS_PERIOD_S}; done"
    open_window status "$st"

    echo
    info "listo. Ver la imagen:   feh -R 5 ${OUT_BASE_REL}/${RUN}/monitor/latest.png"
    info "Entrar a la sesión:     tmux attach -t ${TMUX_SESSION}   (Ctrl-b d sale sin detener nada)"
    info "Detener limpio:         tools/sim/rl_sim_session.sh stop-train --run ${RUN}"
}

cmd_status() {
    need_run
    [[ -f "$(host_run_dir)/camera_resolution.txt" ]] && echo "CAMERA_RESOLUTION: $(cat "$(host_run_dir)/camera_resolution.txt")"
    "${DOCKER_EXEC[@]}" python3 tools/sim/rl_status.py --run-dir "$(cont_run_dir)" --tz-offset "$TZ_OFFSET"
}

train_running() { "${DOCKER_EXEC[@]}" pgrep -f "$TRAIN_PROC_PATTERN" >/dev/null 2>&1; }

cmd_stop_train() {
    need_run
    local hrun; hrun="$(host_run_dir)"
    [[ -d "$hrun" || $DRY -eq 1 ]] || die "no existe $hrun"
    run touch "$hrun/STOP"
    info "STOP creado: el entrenamiento termina al acabar la iteración en curso"
    [[ $DRY -eq 1 ]] && { echo "+ esperar hasta ${WAIT_S}s a que termine ${TRAIN_PROC_PATTERN}"; return 0; }
    local t0 now; t0=$(date +%s)
    while train_running; do
        now=$(date +%s)
        if (( now - t0 > WAIT_S )); then
            echo "[rl_sim_session] el proceso sigue vivo tras ${WAIT_S}s (aún en la iteración); puede reintentar con --wait" >&2
            return 1
        fi
        sleep 5
    done
    info "el entrenamiento terminó"
}

cmd_down() {
    need_run
    if [[ $YES -eq 0 && $DRY -eq 0 ]]; then
        read -r -p "Detener entrenamiento '${RUN}', simulación y cerrar la sesión '${TMUX_SESSION}'? [s/N] " ans
        [[ "$ans" =~ ^[sSyY]$ ]] || { info "cancelado"; exit 0; }
    fi
    cmd_stop_train || info "continúo con el apagado aunque el entrenamiento no terminó"
    run "${REPO_DIR}/${SIM_SCRIPT}" stop
    if session_exists || [[ $DRY -eq 1 ]]; then run tmux kill-session -t "$TMUX_SESSION"; fi
    info "sesión cerrada"
}

case "$SUB" in
    up) cmd_up ;;
    status) cmd_status ;;
    stop-train) cmd_stop_train ;;
    down) cmd_down ;;
    attach) exec tmux attach -t "$TMUX_SESSION" ;;
    -h|--help|help) usage 0 ;;
    *) die "subcomando desconocido: $SUB" ;;
esac
