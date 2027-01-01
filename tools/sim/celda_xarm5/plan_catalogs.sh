#!/usr/bin/env bash
# Writes the plan of the catalogues or the positions of the evaluations, with the place of every tool (plan_catalogs.py). It opens no simulator and records nothing. Once: both computers follow the same file.
#   tools/sim/celda_xarm5/plan_catalogs.sh demos      experiments/celda_xarm5/catalogs_v1 [--per-tool 400] [--recipe …]     # plan.json
#   tools/sim/celda_xarm5/plan_catalogs.sh evaluation experiments/celda_xarm5/evaluation_v11 [--per-cell 10]               # all_tools.json and one_tool.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
WHAT="${1:?demos or evaluation}"; OUT="$(mkdir -p "${2:?folder}" && cd "$2" && pwd)"; shift 2
source "$HERE/rutas.sh"
TO=/out; [ "$WHAT" = evaluation ] || TO=/out/plan.json
[ "$WHAT" = evaluation ] || [ ! -e "$OUT/plan.json" ] || { echo "$OUT/plan.json exists: use another folder, or delete it if nothing was recorded with it"; exit 1; }
docker run --rm -u "$(id -u):$(id -g)" -v "$REPO":/ros:ro -v "$HOST_ISAAC":/world:ro -v "$OUT":/out -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B \
  tools/sim/celda_xarm5/plan_catalogs.py "/world/${WORLD:-celda_xarm5.usda}" "$WHAT" "$TO" "$@"
