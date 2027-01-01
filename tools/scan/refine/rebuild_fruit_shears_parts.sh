#!/usr/bin/env bash
# La tijera de fruta con sus chapas, perno y remaches limpios y un material por pieza (experiments/escaneo_3d/2026-12-31_parts_and_materials/). Un minuto y medio con una RTX 4060.
#   tools/scan/refine/rebuild_fruit_shears_parts.sh [datasets/scans/tijera_fruta/refinado_v8]
# Solo cambia lo que se ve: la forma de choque, la bisagra y el punto de sujeción son los de rehacer_tijera_fruta.sh (refinado_v6), que tiene que haberse corrido antes.
set -euo pipefail
cd "$(dirname "$0")/../../.."
T=datasets/scans/tijera_fruta; OUT="${1:-$T/refinado_v8}"
[ -e "$OUT" ] && { echo "ya existe $OUT"; exit 1; }
run() { docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -e OMP_NUM_THREADS=4 -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -W ignore -B "$@"; }
run tools/scan/refine/fruit_shears_parts.py $T/piezas $T/piezas_vista
run tools/scan/refine/assemble_parts.py $T --piezas $T/piezas_vista --marco-de $T/refinado_v4 --bajar-z 2.3 --out "$OUT"
cp $T/refinado_v6/rest_poses.json "$OUT/"                                       # la física es la misma
