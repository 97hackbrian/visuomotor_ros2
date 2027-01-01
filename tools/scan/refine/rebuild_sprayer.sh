#!/usr/bin/env bash
# Rehace lo que se ve de la herramienta «rociador», pieza por pieza (experiments/escaneo_3d/2026-12-31_parts_and_materials/). Unos 2 minutos con una RTX 4060.
#   tools/scan/refine/rebuild_sprayer.sh [datasets/scans/rociador/refinado_v5]
# El choque, la masa, el marco y el punto de sujeción son los de refinado_v3, sin tocar. Usa la foto de cerca del usuario (foto_telefono/, fuera de git).
set -euo pipefail
cd "$(dirname "$0")/../../.."
T=datasets/scans/rociador; OUT="${1:-$T/refinado_v5}"
[ -e "$OUT" ] && { echo "ya existe $OUT"; exit 1; }
run() { docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -e OMP_NUM_THREADS=4 -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -W ignore -B "$@"; }
run tools/scan/refine/sprayer_parts.py $T $T/piezas
run tools/scan/refine/assemble_parts.py $T --piezas $T/piezas --marco-de $T/refinado_v3 --out "$OUT"
[ ! -f $T/refinado_v3/rest_poses.json ] || cp $T/refinado_v3/rest_poses.json "$OUT/"                   # la física es la misma
