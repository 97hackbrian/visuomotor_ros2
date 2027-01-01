#!/usr/bin/env bash
# Rehace lo que se ve de la herramienta «hoz», pieza por pieza (experiments/escaneo_3d/2026-12-31_parts_and_materials/). Unos 2 minutos con una RTX 4060.
#   tools/scan/refine/rebuild_sickle.sh [datasets/scans/hoz/refinado_v3]
# El choque, la masa, el marco y el punto de sujeción son los de refinado_v2, sin tocar. Usa la foto de cerca del usuario (foto_telefono/, fuera de git).
set -euo pipefail
cd "$(dirname "$0")/../../.."
T=datasets/scans/hoz; OUT="${1:-$T/refinado_v3}"
[ -e "$OUT" ] && { echo "ya existe $OUT"; exit 1; }
run() { docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -e OMP_NUM_THREADS=4 -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -W ignore -B "$@"; }
run tools/scan/refine/sickle_parts.py $T/piezas
run tools/scan/refine/assemble_parts.py $T --piezas $T/piezas --marco-de $T/refinado_v2 --out "$OUT"
[ ! -f $T/refinado_v2/rest_poses.json ] || cp $T/refinado_v2/rest_poses.json "$OUT/"                   # la física es la misma
