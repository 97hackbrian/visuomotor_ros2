#!/usr/bin/env bash
# Rehace el modelo de la tijera de fruta por piezas, cada una como lo que es (experiments/escaneo_3d/2026-12-31_tijera_y_rociador/). Unos 6 minutos con una RTX 4060.
#   tools/scan/refine/rehacer_tijera_fruta.sh [datasets/scans/tijera_fruta/refinado_v5]
# Usa la unión corregida de las dos caras (union.json) y el marco y el punto de sujeción de refinado_v4. Las piezas quedan en datasets/scans/tijera_fruta/piezas/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
T=datasets/scans/tijera_fruta; OUT="${1:-$T/refinado_v5}"; P=$T/piezas; M=$T/refinado_v4/marcos.json
[ -e "$OUT" ] && { echo "ya existe $OUT"; exit 1; }
run() { docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -W ignore -B "$@"; }
mkdir -p "$P"
[ -f "$P/caras.ply" ]  || run tools/scan/refine/caras.py $T --union $T/union.json --out "$P/caras.ply"          # la profundidad, cara por cara
[ -f "$P/correa.ply" ] || run tools/scan/refine/correa_lazo.py $T/refinado_v4 "$P"
run tools/scan/refine/hojas_tijera.py "$P"
run tools/scan/refine/resorte_tijera.py "$P"
run tools/scan/refine/chapas_tijera.py "$P/caras.ply" $M "$P"
run tools/scan/refine/mangos_tijera.py $T "$P/caras.ply" $T/union.json "$P"
run tools/scan/refine/unir_piezas.py "$P/forma.ply" "$P"/{chapas,mangos,hoja_izq,hoja_der,correa,resorte}.ply --tablero $M
run tools/scan/refine/unir_piezas.py "$P/choque.ply" "$P"/{chapas,mangos_lisos,hoja_izq,hoja_der,resorte_liso}.ply --voxel-mm 0.4 --alisa-mm 0.24 --tablero $M   # sin la correa, que es blanda
run tools/scan/refine/refine.py $T --out "$OUT" --malla "$P/forma.ply" --malla-choque "$P/choque.ply" --marco-de $T/refinado_v4 --bajar-z 2.3 --cerrar-base no --caras-visual 80000 \
  --solo-pasada-en 2026-12-30_194032_01_cara1 -86 6 -4 -64 53 27                                             # la correa se movió al dar vuelta la tijera: solo la pinta la cara 1
