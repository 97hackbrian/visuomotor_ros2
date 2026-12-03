#!/usr/bin/env bash
# Dataset de ENTRENAMIENTO desde los episodios crudos de Free-Drive (xArm5 movido a mano), de punta a punta. Rehace el
# dataset COMPLETO desde el crudo y lo reemplaza solo si pasa la verificación (patrón de make_v8_training_set.sh).
#
#   - CRUDO: datasets/raw_freedrive/<crudo>/ (episode_NNNN.npz/.json/.sha256). Es la fuente; este script no lo toca.
#   - ENTRENAMIENTO: datasets/<destino>.zarr (derivado, nombre fijo) con su informe y figuras. Para entrenar se congela una
#     copia con fecha (tools/xarm5/freeze_training_set.sh) y se entrena con ella.
#
# Variables de entorno (opcionales):
#   FD_ROBOT_TIME_OFFSET_S=<s>   desfase a SUMAR a los sellos del robot (estimate_time_offset.py); defecto 0.0
#   FD_WITH_DEPTH=1              agrega la profundidad (depth) a cada episodio
#   FD_MIN_DONE_FRAMES=<n>       llegada mínima aceptada (frames); defecto 15
#   FD_REFERENCE=<ruta>          dataset de referencia; defecto datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr
#   FD_EXTRA_ARGS="..."          argumentos extra para build_freedrive_dataset.py
#
#   tools/xarm5/freedrive/make_freedrive_training_set.sh [crudo=demonstrations_freedrive_v1] [destino=<crudo>_xarm5]
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$REPO"
RAW=${1:-demonstrations_freedrive_v1}
OUT=${2:-${RAW}_xarm5}
REF=${FD_REFERENCE:-datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr}
MIN_DONE=${FD_MIN_DONE_FRAMES:-15}
OFFSET=${FD_ROBOT_TIME_OFFSET_S:-0.0}
RAWDIR=datasets/raw_freedrive/$RAW
WORK=datasets/_work_$OUT
[ -d "$RAWDIR" ] || { echo "ERROR: no existe $RAWDIR"; exit 1; }
[ -d "$REF" ] || { echo "ERROR: no existe la referencia $REF"; exit 1; }
if [[ "$OUT" =~ _[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  echo "ERROR: $OUT tiene forma de copia congelada (_AAAA-MM-DD): una copia congelada no se rehace"; exit 1
fi
docker ps --format '{{.Names}}' | grep -qx visuomotor_ros2 || { echo "ERROR: el contenedor visuomotor_ros2 no corre"; exit 1; }
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/make_freedrive_training_set_$OUT.lock"
flock -n 9 || { echo "ERROR: ya hay otro armado de $OUT corriendo"; exit 1; }
run() { docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "$*"; }
DEPTH=""; [ "${FD_WITH_DEPTH:-0}" = "1" ] && DEPTH="--with-depth"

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

echo "== 1/5 Integridad del crudo (sha256sum -c)"
n_ep=$(ls "$RAWDIR"/episode_*.sha256 2>/dev/null | wc -l)
[ "$n_ep" -gt 0 ] || { echo "ERROR: $RAWDIR no tiene episodios (.sha256)"; exit 1; }
# Los episodios con sha256 distinto no detienen el armado: el constructor los excluye y los lista en el informe
(cd "$RAWDIR" && sha256sum -c episode_*.sha256 2>&1 | grep -v ": OK$" || true) | head -20
echo "$n_ep episodios crudos en $RAWDIR"

rm -rf "$WORK"
mkdir -p "$WORK"
echo "== 2/5 Armado (desfase del robot $OFFSET s${DEPTH:+, con profundidad})"
run "python3 tools/xarm5/freedrive/build_freedrive_dataset.py --raw $RAWDIR --dst $WORK/$OUT.zarr --reference $REF \
  --robot-time-offset-s $OFFSET --min-done-frames $MIN_DONE $DEPTH ${FD_EXTRA_ARGS:-}" > "$WORK/build.log" 2>&1 \
  || { tail -5 "$WORK/build.log"; echo "ERROR en el armado (ver $WORK/build.log)"; exit 1; }
tail -4 "$WORK/build.log" | cut -c1-250
echo "== 3/5 Verificación contra $REF"
if ! run "python3 tools/xarm5/verify_training_dataset.py --dataset $WORK/$OUT.zarr --reference $REF \
     --require-pose-source xarm5_encoders --min-done-frames $MIN_DONE --forward --out $WORK/verify.json" > "$WORK/verify.log" 2>&1; then
  grep -A20 "^PROBLEMAS" "$WORK/verify.log" || tail -5 "$WORK/verify.log"
  echo "NO se reemplaza datasets/$OUT.zarr: el nuevo queda en $WORK para revisarlo"
  exit 1
fi
grep -E "^Origen de las poses|^Marcadas|^VEREDICTO" "$WORK/verify.log" || true
echo "== 4/5 Reemplazo de datasets/$OUT.zarr"
check_frozen
mkdir -p "$WORK/anterior"
for f in "$OUT.zarr" "${OUT}_conversion_report.json" "${OUT}_contact_sheet"*.png "${OUT}_contact_sheet.pdf" \
         "${OUT}_trajectories.png" "${OUT}_trajectories.pdf"; do
  [ ! -e "datasets/$f" ] || mv "datasets/$f" "$WORK/anterior/"
done
for f in "$WORK/$OUT.zarr" "$WORK/${OUT}_conversion_report.json" "$WORK/${OUT}_contact_sheet"*.png \
         "$WORK/${OUT}_contact_sheet.pdf" "$WORK/${OUT}_trajectories.png" "$WORK/${OUT}_trajectories.pdf"; do
  [ ! -e "$f" ] || mv "$f" "datasets/"
done
echo "== 5/5 Limpieza"
mkdir -p experiments/freedrive_builds
for f in verify.json build.log verify.log; do
  [ ! -e "$WORK/$f" ] || mv "$WORK/$f" "experiments/freedrive_builds/${OUT}_$f"
done
rm -rf "$WORK"
n=$(grep -oE "[0-9]+ episodios escritos" "experiments/freedrive_builds/${OUT}_build.log" | head -1 || true)
echo "LISTO en $((SECONDS / 60)) min $((SECONDS % 60)) s: datasets/$OUT.zarr ($n, poses de los encoders)."
echo "Informe y figuras junto al zarr (${OUT}_conversion_report.json, _contact_sheet, _trajectories); registros en experiments/freedrive_builds/."
echo "Para entrenar, congelar antes una copia: tools/xarm5/freeze_training_set.sh $OUT"
