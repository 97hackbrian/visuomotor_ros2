#!/usr/bin/env bash
# Where each tool lies in every demonstration of a plan (tool_places.py), for build_geometry_targets.py --tool-places. Half a minute; it opens no simulator.
#   tools/sim/celda_xarm5/tool_places.sh experiments/celda_xarm5/catalogs_v1 datasets/raw_sim/catalogs_v1_tool_places.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
PLAN="$(cd "${1:?folder of the plan}" && pwd)/plan.json"; mkdir -p "$(dirname "${2:?output}")"; OUT="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
source "$HERE/rutas.sh"
docker run --rm ${DOCKER_USER--u "$(id -u):$(id -g)"} -v "$REPO":/ros:ro -v "$HOST_ISAAC":/world:ro -v "$PLAN":/plan.json:ro -v "$(dirname "$OUT")":/out -w /ros/tools/sim/celda_xarm5 --entrypoint python3 \
  visuomotor_scan_refine:v1 -B tool_places.py "/world/${WORLD:-celda_xarm5.usda}" /plan.json "/out/$(basename "$OUT")"
