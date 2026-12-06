#!/usr/bin/env bash
# Dataset de ENTRENAMIENTO ÚNICO (v8 + v9 + Free-Drive) de punta a punta. Derivado de nombre fijo: se rehace COMPLETO desde
# los derivados de cada fuente y se reemplaza solo si pasa la verificación (patrón de make_v8_training_set.sh).
#
# Pasos:
#   1. Rearmar Free-Drive desde su crudo (make_freedrive_training_set.sh, con profundidad y FD_BUILD_ARGS).
#   2. Comprobar que existe v9 (datasets/demonstrations_real_v9_xarm5.zarr, de make_v8_training_set.sh demonstrations_real_v9),
#      o armar sin v9 con --sources v8,fd.
#   3. Armado del dataset único (build_combined_training_set.py) + verify_training_dataset.py contra la referencia de v7
#      (sin --require-pose-source: mezcla droid_rgbd y xarm5_encoders; la comprobación propia exige uno de los dos).
#   4. Lote de geometría del dataset único (build_geometry_targets.py --from-dataset; GPU) y batería de ZarrDataset(aux_root).
#   5. Evaluación (analyze_combined_dataset.py) -> datasets/evaluations_<nombre>/.
#   6. Reemplazo de datasets/<nombre>.zarr, _geom.zarr, _episodes.csv y _val_episodes.json.
#
# Uso: tools/xarm5/make_combined_training_set.sh [--sources v8,v9,fd] [--out demonstrations_real_v8v9fd_xarm5]
#        [--fd-raw demonstrations_freedrive_v1] [--fd-name demonstrations_freedrive_v1_xarm5] [--skip-fd-build]
#        [--eval-dir datasets/evaluations_real_v8v9fd_xarm5]
# Variables de entorno:
#   FD_BUILD_ARGS        argumentos del armado de Free-Drive. Defecto = decisión del usuario del 2026-12-05 (ver abajo).
#   FD_ROBOT_TIME_OFFSET_S  desfase de relojes del robot; defecto -0.0447
#   REFERENCE            dataset de referencia de la verificación (defecto demonstrations_real_v7_xarm5_v2)
#   MIN_DONE_FRAMES      llegada mínima (defecto 15)
#   SUPPORT_LABELS       JSON de etiquetas de mesa elevada que anula al detector en v9 (defecto: experiments/support_raise/v9_labels_final.json si existe)
#   WORKERS              procesos del armado (defecto 6)
#   GEOM_WORKERS / GEOM_DEVICE / GEOM_EPISODES   lote de geometría (defecto 2 / cuda / all; GEOM_EPISODES=N o lista, solo pruebas)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
SOURCES=v8,v9,fd
OUT=demonstrations_real_v8v9fd_xarm5
FD_RAW=demonstrations_freedrive_v1
FD_NAME=demonstrations_freedrive_v1_xarm5
SKIP_FD=0
EVAL_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --sources) SOURCES=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --fd-raw) FD_RAW=$2; shift 2;;
    --fd-name) FD_NAME=$2; shift 2;;
    --skip-fd-build) SKIP_FD=1; shift;;
    --eval-dir) EVAL_DIR=$2; shift 2;;
    *) echo "argumento desconocido: $1"; exit 1;;
  esac
done
EVAL_DIR=${EVAL_DIR:-datasets/evaluations_${OUT#demonstrations_}}
# Free-Drive, decisión del usuario del 2026-12-05: un umbral de 20 ms excluía 30 de 36 demos porque la cámara entregó
# ~26,5 Hz con huecos; 50 ms = un período de la rejilla de 20 Hz, equivalente a 2,5-5 mm a 0,05-0,1 m/s. El desfase sale de
# experiments/freedrive_sessions/2026-12-05/time_offset/time_offset.json (mediana de n = 5). Free-Drive se audita con los
# límites RELAJADOS (--bridge-params) para que una pose final fuera del alcance del puente no excluya demos.
RELAXED=visuomotor_bringup/config/xarm5/xarm5_dataset_audit_relaxed.yaml
export FD_ROBOT_TIME_OFFSET_S=${FD_ROBOT_TIME_OFFSET_S:--0.0447}
FD_BUILD_ARGS=${FD_BUILD_ARGS:---image-tolerance-s 0.05 --max-camera-gap-s 0.35 --robot-time-offset-s $FD_ROBOT_TIME_OFFSET_S --bridge-params $RELAXED}
REF=${REFERENCE:-demonstrations_real_v7_xarm5_v2}
MIN_DONE=${MIN_DONE_FRAMES:-15}
WORKERS=${WORKERS:-6}
SUPPORT_LABELS=${SUPPORT_LABELS-experiments/support_raise/v9_labels_final.json}
[ -f "$SUPPORT_LABELS" ] || SUPPORT_LABELS=""
SUPPORT_ARG=""; [ -z "$SUPPORT_LABELS" ] || SUPPORT_ARG="--support-raise-labels $SUPPORT_LABELS"
GEOM_WORKERS=${GEOM_WORKERS:-2}
GEOM_DEVICE=${GEOM_DEVICE:-cuda}
GEOM_EPISODES=${GEOM_EPISODES:-all}
WORK=datasets/_work_$OUT
LOGS=experiments/combined_builds
if [[ "$OUT" =~ _[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  echo "ERROR: $OUT tiene forma de copia congelada (_AAAA-MM-DD): una copia congelada no se rehace"; exit 1
fi
[ -d "datasets/$REF.zarr" ] || { echo "ERROR: no existe la referencia datasets/$REF.zarr"; exit 1; }
docker ps --format '{{.Names}}' | grep -qx visuomotor_ros2 || { echo "ERROR: el contenedor visuomotor_ros2 no corre"; exit 1; }
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/make_combined_training_set_$OUT.lock"
flock -n 9 || { echo "ERROR: ya hay otro armado de $OUT corriendo"; exit 1; }
run() { docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && $*"; }
mkdir -p "$LOGS"

# Un entrenamiento que usó el nombre fijo perdería su dataset al reemplazarlo: congelarlo antes y entrenar con la copia
check_frozen() {
  docker exec -i -u 1000 -w /ros visuomotor_ros2 python3 - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]

def stamp(path):
    try:
        return json.load(open(path)).get("xarm5_conversion", {}).get("timestamp")
    except (OSError, ValueError):
        return None

cur = stamp(f"datasets/{out}.zarr/.zattrs")
if cur is None:
    sys.exit(0)
users = []
for meta in glob.glob("visuomotor_core/outputs/*/training_meta.json"):
    try:
        name = json.load(open(meta)).get("dataset_name")
    except (OSError, ValueError):
        continue
    if name == out and os.path.getmtime(meta) >= cur:
        users.append(os.path.dirname(meta))
if users and not any(stamp(p) == cur for p in glob.glob(f"datasets/{out}_*.zarr/.zattrs")):
    print(f"ERROR: estos entrenamientos usaron datasets/{out}.zarr (nombre fijo) y lo perderían al reemplazarlo:")
    print("\n".join("  " + u for u in users))
    print(f"Congelarlo antes: tools/xarm5/freeze_training_set.sh {out}")
    sys.exit(1)
PY
}
check_frozen

rm -rf "$WORK"; mkdir -p "$WORK"
if [[ ",$SOURCES," == *",fd,"* && "$SKIP_FD" = 0 ]]; then
  echo "== 1/6 Rearmado de Free-Drive ($FD_RAW -> datasets/$FD_NAME.zarr; args: $FD_BUILD_ARGS)"
  FD_WITH_DEPTH=1 FD_EXTRA_ARGS="$FD_BUILD_ARGS" tools/xarm5/freedrive/make_freedrive_training_set.sh "$FD_RAW" "$FD_NAME" \
    2>&1 | tee "$LOGS/${OUT}_freedrive.log" | tail -8
else
  echo "== 1/6 Free-Drive: sin rearmar"
fi
echo "== 2/6 Fuentes"
if [[ ",$SOURCES," == *",v9,"* ]]; then
  [ -d datasets/demonstrations_real_v9_xarm5.zarr ] || { echo "ERROR: falta datasets/demonstrations_real_v9_xarm5.zarr (tools/xarm5/make_v8_training_set.sh demonstrations_real_v9); o use --sources v8,fd"; exit 1; }
fi
[[ ",$SOURCES," != *",fd,"* ]] || [ -d "datasets/$FD_NAME.zarr" ] || { echo "ERROR: falta datasets/$FD_NAME.zarr"; exit 1; }
FD_ARG="--fd-dataset datasets/$FD_NAME.zarr"
echo "== 3/6 Armado del dataset único ($SOURCES)"
run "python3 tools/xarm5/build_combined_training_set.py --dst $WORK/$OUT.zarr --sources $SOURCES $FD_ARG $SUPPORT_ARG --workers $WORKERS" \
  > "$WORK/build.log" 2>&1 || { tail -15 "$WORK/build.log"; echo "ERROR en el armado (ver $WORK/build.log)"; exit 1; }
tail -2 "$WORK/build.log" | cut -c1-250
if ! run "python3 tools/xarm5/verify_training_dataset.py --dataset $WORK/$OUT.zarr --reference datasets/$REF.zarr \
     --min-done-frames $MIN_DONE --forward --out $WORK/verify.json" > "$WORK/verify.log" 2>&1; then
  grep -A20 "^PROBLEMAS" "$WORK/verify.log" || tail -8 "$WORK/verify.log"
  echo "NO se reemplaza datasets/$OUT.zarr: el nuevo queda en $WORK para revisarlo"; exit 1
fi
grep -E "^Origen de las poses|^VEREDICTO" "$WORK/verify.log" || true
echo "== 4/6 Lote de geometría ($GEOM_DEVICE, $GEOM_WORKERS procesos, episodios: $GEOM_EPISODES)"
run "python3 tools/xarm5/build_geometry_targets.py --from-dataset --dataset $WORK/$OUT.zarr --out $WORK/${OUT}_geom.zarr \
  --source-name datasets/$OUT.zarr --qc-dir $WORK/eval/geometry_targets --episodes $GEOM_EPISODES --workers $GEOM_WORKERS \
  --device $GEOM_DEVICE" > "$WORK/geom.log" 2>&1 || { tail -12 "$WORK/geom.log"; echo "NO se reemplaza: falló el lote de geometría ($WORK/geom.log)"; exit 1; }
tail -2 "$WORK/geom.log" | cut -c1-250
run "python3 tools/xarm5/build_combined_training_set.py --check $WORK/$OUT.zarr --aux $WORK/${OUT}_geom.zarr" \
  > "$WORK/check.log" 2>&1 || { tail -15 "$WORK/check.log"; echo "NO se reemplaza: falló la batería con aux_root"; exit 1; }
tail -1 "$WORK/check.log"
echo "== 5/6 Evaluación"
run "python3 tools/xarm5/analyze_combined_dataset.py --dataset $WORK/$OUT.zarr --dataset-name $OUT --geom $WORK/${OUT}_geom.zarr \
  --out-dir $WORK/eval" > "$WORK/eval.log" 2>&1 || { tail -12 "$WORK/eval.log"; echo "NO se reemplaza: falló la evaluación"; exit 1; }
tail -1 "$WORK/eval.log"
echo "== 6/6 Reemplazo"
check_frozen
mkdir -p "$WORK/anterior"
for f in "$OUT.zarr" "${OUT}_geom.zarr" "${OUT}_episodes.csv" "${OUT}_val_episodes.json"; do
  [ ! -e "datasets/$f" ] || mv "datasets/$f" "$WORK/anterior/"
  mv "$WORK/$f" "datasets/$f"
done
[ ! -e "$EVAL_DIR" ] || mv "$EVAL_DIR" "$WORK/anterior/eval"
mv "$WORK/eval" "$EVAL_DIR"
for f in build.log verify.log geom.log check.log eval.log; do mv "$WORK/$f" "$LOGS/${OUT}_$f"; done
mv "$WORK/verify.json" "$LOGS/${OUT}_verify.json"
rm -rf "$WORK"
echo "LISTO en $((SECONDS / 60)) min $((SECONDS % 60)) s: datasets/$OUT.zarr (+ _geom, _episodes.csv, _val_episodes.json), evaluación en $EVAL_DIR, registros en $LOGS/"
echo "Para entrenar, congelar antes una copia: tools/xarm5/freeze_training_set.sh $OUT (y su _geom)"
