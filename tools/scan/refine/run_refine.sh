#!/usr/bin/env bash
# Refinado de un escaneo. En el escritorio (RTX 4090), dentro de la imagen visuomotor_scan:v2 (tools/scan/sintetico/Dockerfile); en la
# portátil, en visuomotor_scan_refine:v1 (tools/scan/refine/Dockerfile). SCAN_IMG=<imagen> elige otra.
#   tools/scan/refine/run_refine.sh build            # la del escritorio; en la portátil: docker build -t visuomotor_scan_refine:v1 tools/scan/refine
#   tools/scan/refine/run_refine.sh datasets/scans/rociador --out datasets/scans/rociador/refinado [--solo-forma <pasada>] [--espesor-pieza-mm 3.4]
# Rootless (practicas-Disc): sin -u. Rootful (portátil): con el usuario de la máquina, para que los archivos queden suyos.
set -euo pipefail
cd "$(dirname "$0")/../../.."
IMG=${SCAN_IMG:-visuomotor_scan:v2}
[ -n "${SCAN_IMG:-}" ] || docker image inspect "$IMG" >/dev/null 2>&1 || IMG=visuomotor_scan_refine:v1
if [ "${1:-}" = build ]; then docker build -t "$IMG" -f tools/scan/sintetico/Dockerfile tools/scan/sintetico; exit; fi
U=(); { [ "${RUN_AS_USER:-0}" = 1 ] || ! docker info --format '{{.SecurityOptions}}' | grep -q rootless; } && U=(-u "$(id -u):$(id -g)" -e HOME=/tmp)
docker run --rm --gpus all "${U[@]}" -v "$PWD":/ros -w /ros "$IMG" python tools/scan/refine/refine.py "$@"
