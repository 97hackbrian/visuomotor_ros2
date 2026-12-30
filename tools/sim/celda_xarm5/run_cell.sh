#!/usr/bin/env bash
# Celda del xArm5 en Isaac Sim. El driver oficial se conecta a la caja virtual (127.0.0.5) como al robot real.
#   tools/sim/celda_xarm5/run_cell.sh headless | gui | stop | log      (opciones extra: las de run_cell.py, p. ej. --max-rtf 1.0)
# Isaac corre con su usuario de siempre (1234) y un solo permiso extra: abrir el puerto 502, el de la caja real.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
C="${ISAAC_CONTAINER:-$(docker ps -a --format '{{.Names}}' | grep '^isaac-sim-6.0' | head -1)}"
WORLD="${CELL_WORLD:-/workspace/robo_imitate/xarm_bringup/isaac/celda_xarm5.usda}"
DOMAIN="${ROS_DOMAIN_ID:-42}"
[ -n "$C" ] || { echo "no hay contenedor isaac-sim-6.0*"; exit 1; }
mode="${1:-headless}"; shift || true
running() { docker exec "$C" pgrep -f "[/]tmp/celda/run_cell.py" >/dev/null 2>&1; }
case "$mode" in
  stop) docker exec -u 0 "$C" pkill -TERM -f "[/]tmp/celda/run_cell.py" && echo "deteniendo la celda" || echo "la celda no estaba corriendo"; exit 0 ;;
  log) exec docker exec "$C" tail -n 40 -f /tmp/celda/run.log ;;
  headless) gui="" ;;
  gui) gui="--gui" ;;
  *) echo "uso: $0 headless|gui|stop|log"; exit 1 ;;
esac
docker start "$C" >/dev/null
running && { echo "la celda ya está corriendo ($0 stop para detenerla)"; exit 1; }
# Un contenedor abierto pierde la GPU si systemd recarga sus servicios (NVML: Unknown Error) y el simulador dibujaría todo vacío: se arregla reiniciándolo
if ! docker exec "$C" nvidia-smi -L >/dev/null 2>&1; then
  echo "el contenedor perdió la GPU: lo reinicio"
  docker restart -t 5 "$C" >/dev/null
  sleep 2
  docker exec "$C" nvidia-smi -L >/dev/null 2>&1 || { echo "sigue sin ver la GPU: revisar nvidia-smi en el equipo"; exit 1; }
fi
docker exec "$C" mkdir -p /tmp/celda
docker cp "$HERE/run_cell.py" "$C:/tmp/celda/run_cell.py" >/dev/null
docker exec -d -u 0 "$C" bash -c "cd /isaac-sim && exec setpriv --reuid=1234 --regid=1234 --clear-groups --inh-caps=+net_bind_service --ambient-caps=+net_bind_service \
  env HOME=\$(getent passwd 1234 | cut -d: -f6) OMNI_KIT_ACCEPT_EULA=YES ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$DOMAIN \
  LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:\${LD_LIBRARY_PATH:-} ./python.sh /tmp/celda/run_cell.py $WORLD $gui $* > /tmp/celda/run.log 2>&1"
for _ in $(seq 90); do
  docker exec "$C" grep -aq "CELDA corriendo" /tmp/celda/run.log 2>/dev/null && { echo "celda corriendo en $C (dominio ROS $DOMAIN)"; exit 0; }
  sleep 1; running || { echo "Isaac se cerró; últimas líneas:"; docker exec "$C" tail -n 15 /tmp/celda/run.log | cut -c1-220; exit 1; }
done
echo "Isaac no terminó de abrir en 90 s: $0 log"; exit 1
