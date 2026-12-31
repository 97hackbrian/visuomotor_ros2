# Dónde está el mundo de la celda, en el equipo y dentro del contenedor de Isaac. Lo cargan los demás programas: `source "$(dirname "$0")/rutas.sh"`. Define C, HOST_ISAAC y BOX_ISAAC.
# Desde el 2026-12-31 el mundo vive en visuomotor_ros2/isaac_worlds (fuera de git: pesa y lleva el acople del usuario) y el contenedor monta esa carpeta en /workspace/isaac_worlds.
# Si el contenedor no la monta (la PC de escritorio, por ahora), sigue valiendo el lugar de antes: robo_imitate/xarm_bringup/isaac.
_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
C="${ISAAC_CONTAINER:-$(docker ps -a --format '{{.Names}}' | grep '^isaac-sim-6.0' | head -1)}"
[ -n "$C" ] || { echo "no hay contenedor isaac-sim-6.0*"; exit 1; }
BOX_ISAAC=/workspace/isaac_worlds
HOST_ISAAC="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/workspace/isaac_worlds"}}{{.Source}}{{end}}{{end}}' "$C")"
if [ -z "$HOST_ISAAC" ]; then
  BOX_ISAAC=/workspace/robo_imitate/xarm_bringup/isaac
  HOST_ISAAC="$(cd "${ROBO_IMITATE_DIR:-$_REPO/../robo_imitate}/xarm_bringup/isaac" 2>/dev/null && pwd)" || { echo "no encuentro el mundo: el contenedor $C no monta /workspace/isaac_worlds y no hay robo_imitate"; exit 1; }
fi
