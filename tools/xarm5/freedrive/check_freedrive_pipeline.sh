#!/usr/bin/env bash
# Prueba de punta a punta del Free-Drive SIN hardware: driver falso + puente real + cámara falsa + recolector (desde el
# árbol fuente), latido, puente caído, armado del dataset, estimación del desfase y código de tiempo.
# Uso (dentro del contenedor visuomotor_ros2):  tools/xarm5/freedrive/check_freedrive_pipeline.sh [--domain 76] [--episodes 3]
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source /opt/ros/jazzy/setup.bash
source /tmp/xarm_ws/install/setup.bash 2>/dev/null || true
cd "$REPO"
export PYTHONPATH="$REPO/visuomotor_bringup:${PYTHONPATH:-}"
exec python3 "$REPO/tools/xarm5/freedrive/check_freedrive_pipeline.py" "$@"
