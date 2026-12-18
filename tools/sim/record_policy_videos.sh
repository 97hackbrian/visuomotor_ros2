#!/usr/bin/env bash
# ==============================================================================
# record_policy_videos.sh — video (externa | muñeca + telemetría) de episodios de la política en simulación
# ==============================================================================
# Requiere la simulación YA corriendo (una instancia, dominio 42), p. ej.:
#   VIEW_CAMERA=1 VIEW_CAM_POS=x,y,z VIEW_CAM_TARGET=x,y,z RENDER_PROFILE=gui CAMERA_RESOLUTION=native \
#       tools/sim/run_headless_system.sh sim-only
# Para cada pose: lanza tools/sim/record_episode_video.py en segundo plano, corre eval_policies_sim.py sobre ESA pose
# (un JSON de poses filtrado y un CSV propio en la carpeta de salida), detiene el grabador, convierte el MP4 a
# H.264 yuv420p con ffmpeg del host y lo renombra <pose>_<outcome>.mp4. Deja también <pose>_telemetry.csv y
# <pose>_mindist.png (cuadro de menor distancia TCP-objeto).
#
# Uso: tools/sim/record_policy_videos.sh --out-dir DIR --poses id_val_007,id_val_004 [opciones]
#   --models ID=RUTA        (defecto: base=/ros/visuomotor_core/outputs/train_500_dataV7_fixed)
#   --pose-file ARCHIVO     eval_poses.json (defecto: experiments/rl_sim_v2/eval_poses/v1/eval_poses.json)
#   --eval-args "..."       argumentos de eval_policies_sim.py (defecto: la configuración de la evaluación de la base)
#   --recorder-args "..."   argumentos extra de record_episode_video.py
# Las rutas --out-dir y --pose-file son relativas al repo (/ros en el contenedor).
# ==============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROS_CONTAINER="${ROS_CONTAINER:-visuomotor_ros2}"
DOMAIN="${ROS_DOMAIN_ID_SIM:-42}"
OUT_DIR=""
POSES=""
MODELS="base=/ros/visuomotor_core/outputs/train_500_dataV7_fixed"
POSE_FILE="experiments/rl_sim_v2/eval_poses/v1/eval_poses.json"
# La misma configuración que la evaluación de la base (tools/sim/jobs/eval_base_test.env y equivalence/2026-12-17).
EVAL_ARGS="--seed 0 --n-action-steps 8 --clip-sample-range-per-dim 1.8,1.8,1,1,1,1,1,1,1"
RECORDER_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --poses) POSES="$2"; shift 2 ;;
        --models) MODELS="$2"; shift 2 ;;
        --pose-file) POSE_FILE="$2"; shift 2 ;;
        --eval-args) EVAL_ARGS="$2"; shift 2 ;;
        --recorder-args) RECORDER_ARGS="$2"; shift 2 ;;
        *) echo "argumento desconocido: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$OUT_DIR" && -n "$POSES" ]] || { echo "faltan --out-dir y --poses" >&2; exit 2; }
command -v ffmpeg >/dev/null || { echo "falta ffmpeg en el host" >&2; exit 2; }

mkdir -p "${REPO:?}/${OUT_DIR:?}"
if docker info --format '{{.SecurityOptions}}' 2>/dev/null | grep -q 'name=rootless'; then USER_FLAGS=""; else USER_FLAGS="-u 1000"; fi
ENVSETUP="source /opt/ros/jazzy/setup.bash && source /ros/install/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=${DOMAIN}"
dexec() { docker exec ${USER_FLAGS} -w /ros "$ROS_CONTAINER" bash -c "$1"; }

IFS=',' read -ra POSE_LIST <<< "$POSES"
for POSE in "${POSE_LIST[@]}"; do
    echo "=== $POSE ==="
    RAW="$OUT_DIR/${POSE}_raw.mp4"
    PIDF="/tmp/record_${POSE}.pid"
    FILT="$OUT_DIR/${POSE}_poses.json"
    CSV="$OUT_DIR/${POSE}_eval.csv"
    rm -f "${REPO:?}/${RAW:?}" "${REPO:?}/${OUT_DIR:?}/${POSE:?}_raw.csv" "${REPO:?}/${OUT_DIR:?}/${POSE:?}_raw_mindist.png"
    # Un episodio nuevo por llamada: el CSV de una grabación anterior se aparta (no se borra); si no, la evaluación
    # reanudaría desde él y no correría nada.
    if [ -f "$REPO/$CSV" ]; then
        STAMP=$(date +%Y%m%d_%H%M%S)
        for f in "$REPO/$CSV" "$REPO/${CSV%.csv}_env_config.json" "$REPO/$OUT_DIR/${POSE}_eval.log"; do
            [ -f "$f" ] && mv "$f" "${f%.*}_prev_${STAMP}.${f##*.}"
        done
        echo "  CSV anterior apartado con sufijo _prev_${STAMP}"
    fi

    # JSON de poses con una sola pose (mismo conjunto, misma semilla)
    dexec "python3 - <<PY
import json
d = json.load(open('$POSE_FILE'))
d['poses'] = [p for p in d['poses'] if p['pose_id'] == '$POSE']
assert len(d['poses']) == 1, 'pose no encontrada: $POSE'
json.dump(d, open('$FILT', 'w'), indent=1)
PY" || exit 1
    SPLIT=$(dexec "python3 -c \"import json;print(json.load(open('$FILT'))['poses'][0]['split'])\"")
    TIER=$(dexec "python3 -c \"import json;print(json.load(open('$FILT'))['poses'][0]['tier'])\"")

    # Grabador en segundo plano (su PID en el contenedor, para el SIGINT)
    docker exec -d ${USER_FLAGS} -w /ros "$ROS_CONTAINER" bash -c "${ENVSETUP} && echo \$\$ > ${PIDF} && exec python3 tools/sim/record_episode_video.py --out $RAW --label '$POSE' $RECORDER_ARGS > $OUT_DIR/${POSE}_recorder.log 2>&1"
    sleep 6

    # Evaluación de esa pose (CSV nuevo)
    dexec "${ENVSETUP} && python3 tools/sim/eval_policies_sim.py --models $MODELS --poses $FILT --split $SPLIT --tiers $TIER --n-sim-instances 1 --out-csv $CSV $EVAL_ARGS 2>&1 | tee $OUT_DIR/${POSE}_eval.log | grep -E 'INFO \[|ERROR|Traceback'"
    RC=$?

    # Detener el grabador (SIGINT) y esperar a que cierre el archivo
    dexec "kill -INT \$(cat ${PIDF}) 2>/dev/null; for i in \$(seq 1 60); do kill -0 \$(cat ${PIDF}) 2>/dev/null || exit 0; sleep 1; done; kill -TERM \$(cat ${PIDF}) 2>/dev/null; true"

    OUTCOME=$(python3 - "${REPO:?}/${CSV:?}" <<'PY'
import csv, sys
try:
    r = list(csv.DictReader(open(sys.argv[1])))
    print(r[-1]["outcome"] if r else "sinresultado")
except Exception:
    print("sinresultado")
PY
)
    FINAL="$OUT_DIR/${POSE}_${OUTCOME}.mp4"
    if [[ -f "${REPO:?}/${RAW:?}" ]]; then
        ffmpeg -y -loglevel error -i "${REPO:?}/${RAW:?}" -c:v libx264 -pix_fmt yuv420p -crf 20 -movflags +faststart "${REPO:?}/${FINAL:?}" \
            && rm -f "${REPO:?}/${RAW:?}"
        # Comprobación: un MP4 con 1 cuadro indica que el grabador descartó cuadros (tamaño distinto al del primero)
        if command -v ffprobe >/dev/null; then
            NFRAMES=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames \
                -of default=nokey=1:noprint_wrappers=1 "${REPO:?}/${FINAL:?}" 2>/dev/null)
            if [[ ! "$NFRAMES" =~ ^[0-9]+$ || "$NFRAMES" -le 1 ]]; then
                echo "AVISO: $FINAL tiene ${NFRAMES:-?} cuadro(s); revisar ${POSE}_recorder.log" >&2
            fi
        else
            echo "AVISO: sin ffprobe en el host; no se verifico el numero de cuadros de $FINAL" >&2
        fi
        # GIF submuestreado (como evaluate_convergence_checkpoints.py: 1 de cada 3 cuadros), 720 px de ancho
        ffmpeg -y -loglevel error -i "${REPO:?}/${FINAL:?}" -vf "fps=7,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" \
            "${REPO:?}/${FINAL%.mp4}.gif"
        mv -f "${REPO:?}/${OUT_DIR:?}/${POSE:?}_raw.csv" "${REPO:?}/${OUT_DIR:?}/${POSE:?}_telemetry.csv" 2>/dev/null
        mv -f "${REPO:?}/${OUT_DIR:?}/${POSE:?}_raw_mindist.png" "${REPO:?}/${OUT_DIR:?}/${POSE:?}_mindist.png" 2>/dev/null
        echo "video: $FINAL (resultado: $OUTCOME, rc eval $RC)"
    else
        echo "AVISO: no se generó video para $POSE (ver ${POSE}_recorder.log)" >&2
    fi
done
