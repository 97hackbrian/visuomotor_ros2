#!/usr/bin/env bash
# Loads the collision meshes again: after changing the camera mount, the camera, the gripper or the distances of the sampling. Half a minute, no code to touch.
#   tools/xarm5/collision/build_collision_model.sh [xarm5_wrist_v2]        (visuomotor_bringup/config/xarm5/self_collision/<name>.yaml -> <name>.npz)
# The .npz stays out of git (it holds the shape of the user's mount): to the Jetson it goes by scp, next to its .yaml.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
NAME="${1:-xarm5_wrist_v2}"; shift || true
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -v "$REPO":/ros -w /ros --entrypoint python3 "${IMAGE:-visuomotor_scan_refine:v1}" -W ignore -B \
  tools/xarm5/collision/build_collision_model.py "visuomotor_bringup/config/xarm5/self_collision/$NAME.yaml" "$@" 2> >(grep -v -i "warn\|OmniPBR" >&2)
