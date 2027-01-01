#!/usr/bin/env bash
# Rehace el modelo de la tijera de poda pieza por pieza (experiments/escaneo_3d/2026-12-31_parts_and_materials/). Un minuto y medio con una RTX 4060.
#   tools/scan/refine/rebuild_pruning_shears.sh [datasets/scans/tijera_poda/refinado_v10]
# Usa el marco y el punto de sujeción de refinado_v9 y la foto de cerca del usuario (foto_telefono/, fuera de git). Las piezas quedan en datasets/scans/tijera_poda/piezas/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
T=datasets/scans/tijera_poda; OUT="${1:-$T/refinado_v10}"
[ -e "$OUT" ] && { echo "ya existe $OUT"; exit 1; }
run() { docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -e OMP_NUM_THREADS=3 -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -W ignore -B "$@"; }
run tools/scan/refine/pruning_shears_parts.py $T/piezas
run tools/scan/refine/assemble_parts.py $T --piezas $T/piezas --marco-de $T/refinado_v9 --out "$OUT"
