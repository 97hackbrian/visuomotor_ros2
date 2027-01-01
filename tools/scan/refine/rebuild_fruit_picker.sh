#!/usr/bin/env bash
# Rehace el modelo del recolector pieza por pieza (experiments/escaneo_3d/2026-12-31_parts_and_materials/). Unos 3 minutos con una RTX 4060.
#   tools/scan/refine/rebuild_fruit_picker.sh [datasets/scans/recolector/refinado_v5]
# Usa el marco y el punto de sujeción de refinado_v3 y la foto de cerca del usuario (foto_telefono/, fuera de git). Las piezas quedan en datasets/scans/recolector/piezas/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
T=datasets/scans/recolector; OUT="${1:-$T/refinado_v5}"
[ -e "$OUT" ] && { echo "ya existe $OUT"; exit 1; }
run() { docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -W ignore -B "$@"; }
[ -f $T/campos.npz ] || run tools/scan/refine/lamina_jaula.py $T --modelo refinado_v2 --out /tmp/x.ply --campos $T/campos.npz
run tools/scan/refine/fruit_picker_parts.py $T/campos.npz $T $T/piezas
run tools/scan/refine/assemble_parts.py $T --piezas $T/piezas --marco-de $T/refinado_v3 --out "$OUT"
