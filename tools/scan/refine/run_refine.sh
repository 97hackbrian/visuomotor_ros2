#!/usr/bin/env bash
# Refinado de un escaneo en el escritorio (RTX 4090), dentro de la imagen visuomotor_scan:v2 (tools/scan/sintetico/Dockerfile).
#   tools/scan/refine/run_refine.sh build
#   tools/scan/refine/run_refine.sh datasets/scans/rociador --out datasets/scans/rociador/refinado [--solo-forma <pasada>] [--espesor-pieza-mm 3.4]
# Rootless (practicas-Disc): sin -u. Rootful: agrega -u "$(id -u):$(id -g)" con RUN_AS_USER=1.
set -euo pipefail
cd "$(dirname "$0")/../../.."
IMG=visuomotor_scan:v2
if [ "${1:-}" = build ]; then docker build -t "$IMG" -f tools/scan/sintetico/Dockerfile tools/scan/sintetico; exit; fi
U=(); [ "${RUN_AS_USER:-0}" = 1 ] && U=(-u "$(id -u):$(id -g)" -e HOME=/tmp)
docker run --rm --gpus all "${U[@]}" -v "$PWD":/ros -w /ros "$IMG" python tools/scan/refine/refine.py "$@"
