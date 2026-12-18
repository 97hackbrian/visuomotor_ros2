#!/usr/bin/env bash
# Supervisor de un trabajo largo de simulación (entrenamiento RL o evaluación): tras un reinicio del equipo o la
# caída de un proceso, relanza todo y reanuda sin intervención. Se ejecuta en el HOST (Python y ROS, en el contenedor).
#
#   tools/sim/rl_supervisor.sh run          --job ARCHIVO [--dry-run]   # bucle de supervisión (--dry-run: un ciclo, sin cambiar nada)
#   tools/sim/rl_supervisor.sh install-unit --job ARCHIVO               # escribe la unidad systemd de usuario (no la activa)
#   tools/sim/rl_supervisor.sh status       --job ARCHIVO               # cola del log, unidad y estado del trabajo
#
# ARCHIVO: env de bash; ejemplos comentados en tools/sim/jobs/. Variables: JOB_KIND=train|eval, INSTANCES,
# ISAAC_CONTAINER, ROS_CONTAINER, RENDER_PROFILE, CAMERA_RESOLUTION, CHECK_PERIOD_S, STALE_S, MAX_RESTARTS_24H,
# BOOT_GRACE_S, WAIT_SIM_S, SUPERVISOR_LOG, NEXT_JOB; train: RUN, ITERATIONS, REGIONS, SEED, TRAIN_DEADLINE,
# DEADLINE_GRACE_S; eval: EVAL_OUT_DIR, EVAL_ARGS.
# NEXT_JOB: archivo de trabajo que sigue al terminar este (cadena base -> entrenamiento -> evaluación final). Tras un
# reinicio, la unidad vuelve a empezar por el primero: cada trabajo terminado se reconoce en un ciclo y pasa al siguiente.
# TRAIN_DEADLINE (fecha que entienda `date -d`): al llegar, se crea STOP (el nodo termina la iteración en curso) y el
# entrenamiento cuenta como terminado; si sigue vivo DEADLINE_GRACE_S después, se detiene. Se evalúa last/.
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SELF="${REPO_DIR}/tools/sim/rl_supervisor.sh"
UNIT_NAME="${SUPERVISOR_UNIT_NAME:-visuomotor-rl-supervisor}"
UNIT_DIR="${SYSTEMD_USER_DIR:-${HOME}/.config/systemd/user}"

die() { echo "[rl_supervisor] ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

[[ $# -ge 1 ]] || usage 1
SUB="$1"; shift
JOB_FILE=""; DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --job) JOB_FILE="${2:?}"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage 0 ;;
        *) die "argumento desconocido: $1" ;;
    esac
done
[[ "$SUB" == -h || "$SUB" == --help || "$SUB" == help ]] && usage 0
[[ -n "$JOB_FILE" ]] || die "falta --job ARCHIVO"
[[ -f "$JOB_FILE" ]] || die "no existe el archivo de trabajo: $JOB_FILE"
JOB_FILE="$(cd "$(dirname "$JOB_FILE")" && pwd)/$(basename "$JOB_FILE")"

# ---------------- Archivo de trabajo y valores por defecto ----------------
# shellcheck disable=SC1090
source "$JOB_FILE"
JOB_KIND="${JOB_KIND:-}"
[[ "$JOB_KIND" == train || "$JOB_KIND" == eval ]] || die "JOB_KIND debe ser train o eval (archivo $JOB_FILE)"
INSTANCES="${INSTANCES:-1}"
[[ "$INSTANCES" =~ ^[1-9][0-9]*$ ]] || die "INSTANCES debe ser un entero >= 1"
ROS_CONTAINER="${ROS_CONTAINER:-visuomotor_ros2}"
ISAAC_CONTAINER="${ISAAC_CONTAINER:-}"
RENDER_PROFILE="${RENDER_PROFILE:-}"
CAMERA_RESOLUTION="${CAMERA_RESOLUTION:-native}"
CHECK_PERIOD_S="${CHECK_PERIOD_S:-60}"
STALE_S="${STALE_S:-1200}"
MAX_RESTARTS_24H="${MAX_RESTARTS_24H:-20}"
BOOT_GRACE_S="${BOOT_GRACE_S:-900}"        # margen tras un relanzamiento (el primer arranque con gui tarda > 300 s)
WAIT_SIM_S="${WAIT_SIM_S:-900}"            # espera máxima a /joint_states por dominio
UNHEALTHY_CYCLES="${UNHEALTHY_CYCLES:-2}"  # ciclos seguidos con señales blandas (status viejo, sin /joint_states) antes de relanzar
LOG_ALIVE_EVERY="${LOG_ALIVE_EVERY:-10}"   # un renglón de "vivo" cada N ciclos
BASE_DOMAIN="${RL_ROS_DOMAIN_ID:-42}"
TMUX_SESSION="${RL_TMUX_SESSION:-rl_sim}"
PROBE_TIMEOUT_S="${RL_PROBE_TIMEOUT_S:-10}"
JOINT_TOPIC="${RL_JOINT_TOPIC:-/joint_states}"
OUT_BASE_REL="${RL_OUT_BASE_REL:-visuomotor_core/outputs}"
SIM_SCRIPT="${RL_SIM_SCRIPT:-tools/sim/run_headless_system.sh}"
LOGIC="tools/sim/rl_supervisor_logic.py"
LOCKFILE="${SUPERVISOR_LOCKFILE:-${XDG_RUNTIME_DIR:-/tmp}/visuomotor_rl_supervisor.lock}"

# Rutas del contenedor (/ros = repo) -> host.
to_host() { case "$1" in /ros/*) echo "${REPO_DIR}/${1#/ros/}" ;; /*) echo "$1" ;; *) echo "${REPO_DIR}/$1" ;; esac; }
to_cont() { case "$1" in /*) echo "$1" ;; *) echo "/ros/$1" ;; esac; }

if [[ "$JOB_KIND" == train ]]; then
    : "${RUN:?falta RUN en el archivo de trabajo}" "${ITERATIONS:?falta ITERATIONS}"
    [[ "$RUN" != */* ]] || die "RUN es un nombre, no una ruta"
    SEED="${SEED:-}"; REGIONS="${REGIONS:-}"
    TRAIN_DEADLINE="${TRAIN_DEADLINE:-}"; DEADLINE_GRACE_S="${DEADLINE_GRACE_S:-1800}"
    DEADLINE_TS=""
    if [[ -n "$TRAIN_DEADLINE" ]]; then
        DEADLINE_TS="$(date -d "$TRAIN_DEADLINE" +%s 2>/dev/null)" || die "TRAIN_DEADLINE no es una fecha válida: $TRAIN_DEADLINE"
    fi
    JOB_DIR_HOST="${REPO_DIR}/${OUT_BASE_REL}/${RUN}"; JOB_DIR_CONT="/ros/${OUT_BASE_REL}/${RUN}"
else
    : "${EVAL_OUT_DIR:?falta EVAL_OUT_DIR en el archivo de trabajo}" "${EVAL_ARGS:?falta EVAL_ARGS}"
    JOB_DIR_HOST="$(to_host "$EVAL_OUT_DIR")"; JOB_DIR_CONT="$(to_cont "$EVAL_OUT_DIR")"
fi
SUPERVISOR_LOG="${SUPERVISOR_LOG:-${JOB_DIR_HOST}/supervisor.log}"
NEXT_JOB="${NEXT_JOB:-}"
if [[ -n "$NEXT_JOB" ]]; then
    [[ "$NEXT_JOB" == /* ]] || NEXT_JOB="${REPO_DIR}/${NEXT_JOB}"
    [[ -f "$NEXT_JOB" ]] || die "NEXT_JOB no existe: $NEXT_JOB"
    [[ "$NEXT_JOB" != "$JOB_FILE" ]] || die "NEXT_JOB apunta al mismo trabajo"
fi
RESTARTS_FILE="${RESTARTS_FILE:-$(dirname "$SUPERVISOR_LOG")/supervisor_restarts.txt}"

# Los lanzadores leen estas variables del entorno; las vacías no se exportan (valen sus propios valores por defecto).
export ROS_CONTAINER CAMERA_RESOLUTION
[[ -n "$ISAAC_CONTAINER" ]] && export ISAAC_CONTAINER
[[ -n "$RENDER_PROFILE" ]] && export RENDER_PROFILE
export RL_WAIT_SIM_S="$WAIT_SIM_S" RL_TMUX_SESSION="$TMUX_SESSION"   # rl_sim_session.sh usa la misma sesión

# ---------------- Utilidades ----------------
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() {
    local line; line="$(stamp) [rl_supervisor] $*"
    echo "$line"
    if [[ $DRY -eq 0 && "$SUB" == run ]]; then mkdir -p "$(dirname "$SUPERVISOR_LOG")" 2>/dev/null; echo "$line" >> "$SUPERVISOR_LOG" 2>/dev/null; fi
}
# Ejecuta o, con --dry-run, solo imprime.
# 9>&-: lo que se lanza (tmux, ventanas, segundo plano) no hereda el lock del supervisor (fd 9) y no lo retiene al morir este.
act() { if [[ $DRY -eq 1 ]]; then echo "+ $*"; else "$@" 9>&-; fi; }

# Con Docker rootless, la unidad de systemd no hereda DOCKER_HOST: si `docker info` falla sin él, se prueba el socket del usuario.
setup_docker_env() {
    if ! docker info >/dev/null 2>&1; then
        local sock="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/docker.sock"
        if [[ -S "$sock" ]]; then export DOCKER_HOST="unix://${sock}"; fi
    fi
    # Como rl_sim_session.sh: en rootless el UID 0 del contenedor es el usuario del host (sin -u 1000).
    if docker info --format '{{.SecurityOptions}}' 2>/dev/null | grep -q 'name=rootless'; then
        DOCKER_EXEC=(docker exec -w /ros "$ROS_CONTAINER")
    else
        DOCKER_EXEC=(docker exec -u 1000 -w /ros "$ROS_CONTAINER")
    fi
}
docker_ok() { docker info >/dev/null 2>&1; }
container_running() { docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$1"; }

ROS_ENV="source /opt/ros/jazzy/setup.bash; if [ -f /tmp/xarm_ws/install/setup.bash ]; then source /tmp/xarm_ws/install/setup.bash; fi; source /ros/install/setup.bash; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1"

# Misma sonda que wait_joint_states de rl_sim_session.sh (un solo intento).
probe_joint_states() {
    local dom="$1"
    "${DOCKER_EXEC[@]}" bash -c "${ROS_ENV}; export ROS_DOMAIN_ID=${dom}; timeout ${PROBE_TIMEOUT_S} ros2 topic echo --once ${JOINT_TOPIC} --qos-reliability best_effort > /dev/null 2>&1"
}
wait_joint_states_all() {
    local k d t0 now
    for ((k = 0; k < INSTANCES; k++)); do
        d=$((BASE_DOMAIN + k)); t0=$(date +%s)
        while ! probe_joint_states "$d"; do
            now=$(date +%s)
            if (( now - t0 > WAIT_SIM_S )); then log "ERROR: ${JOINT_TOPIC} no publica en el dominio ${d} tras ${WAIT_SIM_S}s"; return 1; fi
            sleep 3
        done
    done
    return 0
}

# Estado del trabajo (lógica en Python, en el contenedor): llena el arreglo ST con clave=valor.
declare -A ST
job_state() {
    ST=()
    local cmd out line
    if [[ "$JOB_KIND" == train ]]; then
        cmd="python3 ${LOGIC} train-state --run-dir $(printf %q "$JOB_DIR_CONT") --iterations ${ITERATIONS} --stale-s ${STALE_S}"
    else
        cmd="python3 ${LOGIC} eval-state --out-dir $(printf %q "$JOB_DIR_CONT") --stale-s ${STALE_S} --eval-args $(printf %q "$EVAL_ARGS")"
    fi
    out="$("${DOCKER_EXEC[@]}" bash -c "${ROS_ENV}; export PYTHONPATH=/ros/visuomotor_ros2:/ros/visuomotor_core:\${PYTHONPATH:-}; cd /ros; ${cmd}" 2>&1)" || { log "AVISO: no se pudo leer el estado del trabajo: ${out//$'\n'/ | }"; return 1; }
    while IFS='=' read -r k v; do [[ -n "$k" ]] && ST["$k"]="$v"; done <<< "$out"
    return 0
}

proc_pattern() { [[ "$JOB_KIND" == train ]] && echo '[r]l_train_node' || echo '[e]val_policies_sim'; }
proc_count() { "${DOCKER_EXEC[@]}" pgrep -fc "$(proc_pattern)" 2>/dev/null || true; }

session_exists() { tmux has-session -t "$TMUX_SESSION" 2>/dev/null; }

# ---------------- Reinicios en 24 h ----------------
restarts_24h() {
    [[ -f "$RESTARTS_FILE" ]] || { echo 0; return; }
    awk -v c="$(( $(date +%s) - 86400 ))" '$1 >= c' "$RESTARTS_FILE" | wc -l
}
record_restart() {
    mkdir -p "$(dirname "$RESTARTS_FILE")"
    local c; c=$(( $(date +%s) - 86400 ))
    { [[ -f "$RESTARTS_FILE" ]] && awk -v c="$c" '$1 >= c' "$RESTARTS_FILE"; date +%s; } > "${RESTARTS_FILE}.tmp" && mv "${RESTARTS_FILE}.tmp" "$RESTARTS_FILE"
}

# ---------------- Relanzamiento ----------------
# Detiene SOLO lo de este trabajo: sesión tmux, procesos del trabajo en el contenedor ROS y la simulación.
# No crea STOP (un nodo colgado no lo atendería) ni usa `down`; el estado en disco es seguro ante cortes.
teardown() {
    local pat; pat="$(proc_pattern)"
    if [[ $DRY -eq 1 ]]; then
        echo "+ tmux kill-session -t ${TMUX_SESSION}   (si existe)"
        echo "+ ${DOCKER_EXEC[*]} pkill -TERM -f '${pat}'; sleep 5; pkill -9 -f '${pat}'"
        echo "+ ${REPO_DIR}/${SIM_SCRIPT} stop"
        return 0
    fi
    if session_exists; then tmux kill-session -t "$TMUX_SESSION" 2>/dev/null 9>&- || true; fi
    "${DOCKER_EXEC[@]}" pkill -TERM -f "$pat" 2>/dev/null || true
    sleep 5
    "${DOCKER_EXEC[@]}" pkill -9 -f "$pat" 2>/dev/null || true
    "${REPO_DIR}/${SIM_SCRIPT}" stop >/dev/null 2>&1 9>&- || true
}

launch_train() {
    local resume=() seed=() reg=()
    [[ "${ST[has_state]:-0}" == 1 ]] && resume=(--resume)   # solo con estado guardado (last/ o checkpoints/)
    [[ -n "$SEED" ]] && seed=(--seed "$SEED")
    [[ -n "$REGIONS" ]] && reg=(--regions "$REGIONS")
    log "relanzando entrenamiento: rl_sim_session.sh up --run ${RUN} ${resume[*]:-(sin --resume: no hay last/ ni checkpoints)}"
    act "${REPO_DIR}/tools/sim/rl_sim_session.sh" up --run "$RUN" --iterations "$ITERATIONS" --instances "$INSTANCES" \
        "${reg[@]}" "${seed[@]}" "${resume[@]}"
}

launch_eval() {
    local sim_env eval_cmd
    sim_env="CAMERA_RESOLUTION=$(printf %q "$CAMERA_RESOLUTION") ROS_CONTAINER=$(printf %q "$ROS_CONTAINER")"
    [[ -n "${ISAAC_CONTAINER:-}" ]] && sim_env+=" ISAAC_CONTAINER=$(printf %q "$ISAAC_CONTAINER")"
    [[ -n "${RENDER_PROFILE:-}" ]] && sim_env+=" RENDER_PROFILE=$(printf %q "$RENDER_PROFILE")"
    local sim_args="sim-only"; [[ $INSTANCES -gt 1 ]] && sim_args+=" --instances ${INSTANCES}"
    # Commit del código en cada fila (como rl_sim_session.sh con el entrenamiento), salvo que EVAL_ARGS ya lo traiga.
    local extra=""
    if [[ " ${EVAL_ARGS} " != *" --git-commit "* ]]; then
        local h; h="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
        [[ -n "$(git -C "$REPO_DIR" status --porcelain --untracked-files=no 2>/dev/null)" ]] && h="${h}-dirty"
        extra=" --git-commit ${h}"
    fi
    eval_cmd="cd $(printf %q "$REPO_DIR") && ROS_CONTAINER=$(printf %q "$ROS_CONTAINER") RL_ROS_DOMAIN_ID=${BASE_DOMAIN} ./tools/sim/eval_sharded.sh --out-dir $(printf %q "$EVAL_OUT_DIR") --instances ${INSTANCES} ${EVAL_ARGS}${extra} 2>&1 | tee -a $(printf %q "${JOB_DIR_HOST}/eval_sharded.log"); echo '[eval] process ended'"
    log "relanzando evaluación (reanuda: cada fragmento salta las poses ya hechas en eval_d<dominio>.csv)"
    if [[ $DRY -eq 1 ]]; then
        echo "+ tmux new-session -d -s ${TMUX_SESSION} -n main -c ${REPO_DIR}   (si no existe)"
        echo "+ tmux new-window -t ${TMUX_SESSION} -n sim  [cd ${REPO_DIR} && ${sim_env} ./${SIM_SCRIPT} ${sim_args}]"
        echo "+ esperar ${JOINT_TOPIC} en los dominios ${BASE_DOMAIN}..$((BASE_DOMAIN + INSTANCES - 1)) (máx ${WAIT_SIM_S}s c/u)"
        echo "+ tmux new-window -t ${TMUX_SESSION} -n eval [${eval_cmd}]"
        return 0
    fi
    mkdir -p "$JOB_DIR_HOST"
    if ! session_exists; then
        tmux new-session -d -s "$TMUX_SESSION" -n main -c "$REPO_DIR" 9>&- || return 1   # 9>&-: el servidor tmux no hereda el lock
        tmux set-option -t "$TMUX_SESSION" remain-on-exit on >/dev/null
    fi
    tmux new-window -t "$TMUX_SESSION" -n sim "cd $(printf %q "$REPO_DIR") && ${sim_env} ./${SIM_SCRIPT} ${sim_args}" 9>&- || return 1
    wait_joint_states_all || return 1
    tmux new-window -t "$TMUX_SESSION" -n eval "$eval_cmd" 9>&- || return 1
}

relaunch() {  # $1 = motivo
    local n; n="$(restarts_24h)"
    if (( n >= MAX_RESTARTS_24H )); then
        log "ERROR: ${n} reinicios en 24 h (máximo ${MAX_RESTARTS_24H}); no se relanza. Revise ${SUPERVISOR_LOG} y la CPU/GPU. Salgo con 1."
        exit 1
    fi
    log "no está vivo (${1}); reinicio $((n + 1))/${MAX_RESTARTS_24H} en 24 h"
    [[ $DRY -eq 1 ]] || record_restart
    teardown
    for c in "$ISAAC_CONTAINER" "$ROS_CONTAINER"; do
        [[ -n "$c" ]] && ! container_running "$c" && act docker start "$c"
    done
    if [[ "$JOB_KIND" == train ]]; then launch_train; else launch_eval; fi
    local rc=$?
    if (( rc != 0 )); then log "AVISO: el relanzamiento terminó con código ${rc}"; fi
    GRACE_UNTIL=$(( $(date +%s) + BOOT_GRACE_S ))
    UNHEALTHY=0
    log "margen de arranque de ${BOOT_GRACE_S}s antes de volver a evaluar si está vivo"
}

# ---------------- Un ciclo ----------------
GRACE_UNTIL=0; UNHEALTHY=0; CYCLES=0
cycle() {
    CYCLES=$((CYCLES + 1))
    if ! docker_ok; then log "AVISO: el daemon de Docker no responde; se reintenta en ${CHECK_PERIOD_S}s"; return 0; fi
    setup_docker_env
    local c
    for c in "$ISAAC_CONTAINER" "$ROS_CONTAINER"; do
        if [[ -n "$c" ]] && ! container_running "$c"; then log "contenedor ${c} detenido: docker start"; if [[ $DRY -eq 1 ]]; then act docker start "$c"; else docker start "$c" >/dev/null 9>&-; fi; fi
    done
    job_state || return 0                       # estado desconocido: no se relanza a ciegas

    if [[ "${ST[finished]:-0}" == 1 ]]; then
        if [[ "$JOB_KIND" == eval && "${ST[needs_merge]:-0}" == 1 ]]; then
            log "evaluación completa en los fragmentos; falta unir: merge_eval_csv.py"
            act "${DOCKER_EXEC[@]}" bash -c "${ROS_ENV}; cd /ros; python3 tools/sim/merge_eval_csv.py --out $(printf %q "${JOB_DIR_CONT}/eval_episodes.csv") ${JOB_DIR_CONT}/eval_d*.csv"
        fi
        log "trabajo TERMINADO (${JOB_KIND}); el supervisor sale con 0"
        return 10
    fi
    # Plazo del entrenamiento: STOP al llegar; terminado cuando el nodo sale (o DEADLINE_GRACE_S después).
    if [[ "$JOB_KIND" == train && -n "${DEADLINE_TS:-}" ]] && (( $(date +%s) >= DEADLINE_TS )); then
        local np; np="$(proc_count)"; np="${np:-0}"
        if (( np == 0 )); then
            log "plazo TRAIN_DEADLINE (${TRAIN_DEADLINE}) cumplido y el nodo no corre: entrenamiento terminado en la iteración ${ST[last_iteration]:-?} (se evalúa last/)"
            return 10
        fi
        if (( $(date +%s) >= DEADLINE_TS + DEADLINE_GRACE_S )); then
            log "plazo cumplido hace más de ${DEADLINE_GRACE_S}s y el nodo sigue: se detiene (last/ es seguro ante cortes)"
            teardown
            return 10
        fi
        if [[ "${ST[stop_requested]:-0}" != 1 ]]; then
            log "plazo TRAIN_DEADLINE (${TRAIN_DEADLINE}) cumplido: STOP (el nodo termina la iteración en curso)"
            act touch "${JOB_DIR_HOST}/STOP"
        fi
        return 0
    fi
    if [[ "${ST[stop_requested]:-0}" == 1 ]]; then log "STOP presente en ${JOB_DIR_HOST}: se espera, no se relanza"; return 0; fi

    local now; now=$(date +%s)
    if (( now < GRACE_UNTIL )) && [[ $DRY -eq 0 ]]; then return 0; fi

    # ¿Vivo? Señal dura: no hay proceso. Señales blandas: status viejo o sin /joint_states (se exigen UNHEALTHY_CYCLES seguidos).
    local nproc hard="" soft="" k
    nproc="$(proc_count)"; nproc="${nproc:-0}"
    (( nproc >= 1 )) || hard="no hay proceso $(proc_pattern | tr -d '[]')"
    if [[ -z "$hard" ]]; then
        [[ "${ST[stale]:-1}" == 0 ]] || soft="status sin actualizar hace ${ST[status_age_s]:-?}s (> ${STALE_S}s)"
        for ((k = 0; k < INSTANCES; k++)); do
            probe_joint_states $((BASE_DOMAIN + k)) || soft+="${soft:+; }sin ${JOINT_TOPIC} en el dominio $((BASE_DOMAIN + k))"
        done
    fi
    if [[ -n "$hard" ]]; then relaunch "$hard"; return 0; fi
    if [[ -n "$soft" ]]; then
        UNHEALTHY=$((UNHEALTHY + 1))
        log "señal de fallo ${UNHEALTHY}/${UNHEALTHY_CYCLES}: ${soft}"
        if (( UNHEALTHY >= UNHEALTHY_CYCLES )) || [[ $DRY -eq 1 ]]; then relaunch "$soft"; fi
        return 0
    fi
    UNHEALTHY=0
    if (( (CYCLES - 1) % LOG_ALIVE_EVERY == 0 )) || [[ $DRY -eq 1 ]]; then
        log "vivo: ${nproc} proceso(s); ${JOB_KIND} fase=${ST[phase]:-${ST[phases]:-?}}; status hace ${ST[status_age_s]:-?}s"
    fi
    return 0
}

# ---------------- Subcomandos ----------------
cmd_run() {
    if [[ $DRY -eq 0 ]]; then
        exec 9>"$LOCKFILE" || die "no se pudo abrir el lockfile $LOCKFILE"
        flock -n 9 || die "ya hay otro supervisor corriendo (lock: $LOCKFILE)"
    fi
    trap 'log "señal recibida: el supervisor se detiene (simulación y entrenamiento siguen como están)"; exit 0' TERM INT
    log "inicio: ${JOB_KIND} (${JOB_FILE}) instancias=${INSTANCES} periodo=${CHECK_PERIOD_S}s stale=${STALE_S}s grace=${BOOT_GRACE_S}s dry_run=${DRY}"
    while true; do
        cycle; local rc=$?
        if (( rc == 10 )); then
            if [[ -n "$NEXT_JOB" ]]; then
                log "sigue el trabajo ${NEXT_JOB}"
                [[ $DRY -eq 1 ]] && exit 0
                # Estado limpio para el siguiente: solo la sesión tmux, el nodo y la simulación de ESTE trabajo (teardown).
                # Su sesión tmux se creó sin el fd 9, pero se desmonta igual para no heredar ventanas del anterior.
                log "desmontando el trabajo terminado antes del siguiente"
                teardown
                exec 9>&-                      # libera el lock: el nuevo proceso lo vuelve a tomar
                exec /bin/bash "$SELF" run --job "$NEXT_JOB"
            fi
            exit 0
        fi
        [[ $DRY -eq 1 ]] && exit 0
        sleep "$CHECK_PERIOD_S" & wait $!
    done
}

cmd_install_unit() {
    local f="${UNIT_DIR}/${UNIT_NAME}.service"
    mkdir -p "$UNIT_DIR" || die "no se pudo crear $UNIT_DIR"
    cat > "$f" <<EOF
# Generada por tools/sim/rl_supervisor.sh install-unit (trabajo: ${JOB_FILE})
[Unit]
Description=Supervisor del trabajo RL/evaluación en Isaac Sim (${JOB_KIND}, ${JOB_FILE##*/})
After=docker.service
Wants=docker.service
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=${REPO_DIR}
Environment=XDG_RUNTIME_DIR=%t
Environment=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ExecStart=/bin/bash ${SELF} run --job ${JOB_FILE}
Restart=on-failure
RestartSec=60
# Salida 1 = demasiados reinicios en 24 h: queda en "failed" a propósito (no entra en bucle).
RestartPreventExitStatus=1
# Al detener el supervisor no se matan la simulación ni el entrenamiento (viven en tmux y en los contenedores).
KillMode=process

[Install]
WantedBy=default.target
EOF
    echo "Unidad escrita: $f"
    systemctl --user daemon-reload || echo "AVISO: 'systemctl --user daemon-reload' falló; ejecútelo a mano" >&2
    cat <<EOF

No se habilitó ni arrancó nada. Para activarla:
  systemctl --user enable --now ${UNIT_NAME}.service
  loginctl enable-linger "\$USER"        # una vez: que arranque al iniciar el equipo sin sesión abierta
Ver:      ${SELF} status --job ${JOB_FILE}   |   journalctl --user -u ${UNIT_NAME} -f
Detener:  systemctl --user disable --now ${UNIT_NAME}.service
EOF
}

cmd_status() {
    setup_docker_env
    echo "== Log (${SUPERVISOR_LOG}) =="; tail -n 20 "$SUPERVISOR_LOG" 2>/dev/null || echo "(sin log)"
    echo; echo "== Unidad ${UNIT_NAME} =="
    systemctl --user status "${UNIT_NAME}.service" --no-pager -n 0 2>&1 | head -n 8 || true
    echo; echo "== Reinicios en 24 h: $(restarts_24h) / ${MAX_RESTARTS_24H} =="
    echo; echo "== Trabajo (${JOB_KIND}) =="
    if [[ "$JOB_KIND" == train ]]; then
        "${DOCKER_EXEC[@]}" python3 tools/sim/rl_status.py --run-dir "$JOB_DIR_CONT" --tz-offset "$(date +%z)" 2>&1 || echo "(no se pudo leer el estado)"
    else
        job_state && for k in "${!ST[@]}"; do echo "$k=${ST[$k]}"; done | sort
        cat "${JOB_DIR_HOST}/eval_live_status.json" 2>/dev/null; echo
    fi
}

case "$SUB" in
    run) cmd_run ;;
    install-unit) cmd_install_unit ;;
    status) cmd_status ;;
    *) die "subcomando desconocido: $SUB" ;;
esac
