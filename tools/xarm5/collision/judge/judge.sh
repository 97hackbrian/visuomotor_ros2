#!/usr/bin/env bash
# A second opinion with FCL, MoveIt's collision library: tools/xarm5/collision/judge/judge.sh [--ways ways.npz] [--random 2000]        (paths inside the repository)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../../.." && pwd)"; R="${ROS_CONTAINER:-visuomotor_ros2}"; T="$(mktemp -d)"
trap 'rm -rf "$T"; docker exec "$R" rm -rf /tmp/self_collision_judge 2>/dev/null || true' EXIT
open3d() { docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -v "$REPO":/ros:ro -v "$T":/judge -w /ros --entrypoint python3 "${IMAGE:-visuomotor_scan_refine:v1}" -W ignore -B tools/xarm5/collision/judge/judge.py "$@" 2> >(grep -v -i "warn\|OmniPBR" >&2); }
open3d prepare /judge "$@"
docker exec -u 1000 "$R" mkdir -p /tmp/self_collision_judge
tar -cf - -C "$T" meshes.bin postures.bin | docker exec -i -u 1000 "$R" tar -xf - -C /tmp/self_collision_judge
docker exec -u 1000 -w /tmp/self_collision_judge "$R" bash -c "g++ -O2 -std=c++17 /ros/tools/xarm5/collision/judge/judge.cpp -I/usr/include/eigen3 -o judge -lfcl -lccd -lpthread && ./judge meshes.bin postures.bin distances.bin"
docker cp "$R:/tmp/self_collision_judge/distances.bin" "$T/" >/dev/null
open3d compare /judge
