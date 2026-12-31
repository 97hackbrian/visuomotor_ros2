#!/usr/bin/env bash
# Rehace el modelo de la tijera de fruta por piezas, cada una como lo que es (experiments/escaneo_3d/2026-12-31_tijera_y_rociador/). Unos 5 minutos con una RTX 4060.
#   tools/scan/refine/rehacer_tijera_fruta.sh [datasets/scans/tijera_fruta/refinado_v6]
# Usa la unión corregida de las dos caras (union.json) y el marco y el punto de sujeción de refinado_v4. Las piezas quedan en datasets/scans/tijera_fruta/piezas/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
T=datasets/scans/tijera_fruta; OUT="${1:-$T/refinado_v6}"; P=$T/piezas; M=$T/refinado_v4/marcos.json
[ -e "$OUT" ] && { echo "ya existe $OUT"; exit 1; }
run() { docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -W ignore -B "$@"; }
mkdir -p "$P"
[ -f "$P/caras.ply" ]  || run tools/scan/refine/caras.py $T --union $T/union.json --out "$P/caras.ply"          # la profundidad, cara por cara
[ -f "$P/correa.ply" ] || run tools/scan/refine/correa_lazo.py $T/refinado_v4 "$P"
run tools/scan/refine/hojas_tijera.py "$P"
run tools/scan/refine/resorte_tijera.py "$P"
run tools/scan/refine/chapas_tijera.py "$P/caras.ply" $M "$P"
run tools/scan/refine/mangos_tijera.py $T "$P/caras.ply" $T/union.json "$P"
U="run tools/scan/refine/unir_piezas.py"
# dos mitades que giran en el eje: la A, mango derecho y hoja izquierda; la B, mango izquierdo con la correa y hoja derecha. Van sueltas en la misma malla, con el resorte
$U "$P/forma_a.ply" "$P"/{chapa_a,mango_der,hoja_izq}.ply
$U "$P/forma_b.ply" "$P"/{chapa_b,mango_izq,hoja_der,correa}.ply
$U "$P/forma.ply"   "$P"/{chapa_b,mango_izq,hoja_der,correa}.ply --agregar "$P"/{forma_a,resorte}.ply --tablero $M
$U "$P/choque_a.ply" "$P"/{chapa_a,mango_der_liso,hoja_izq}.ply --voxel-mm 0.4 --alisa-mm 0.24                  # para el choque, sin la ranura
$U "$P/choque_b.ply" "$P"/{chapa_b,mango_izq_liso,hoja_der}.ply --voxel-mm 0.4 --alisa-mm 0.24                  # ni la correa, que es blanda
run tools/scan/refine/refine.py $T --out "$OUT" --malla "$P/forma.ply" --marco-de $T/refinado_v4 --bajar-z 2.3 --cerrar-base no --caras-visual 90000 \
  --solo-pasada-en 2026-12-30_194032_01_cara1 -86 6 -4 -64 53 27                                             # la correa se movió al dar vuelta la tijera: solo la pinta la cara 1
run tools/scan/refine/articular_tijera.py "$OUT" "$P"
