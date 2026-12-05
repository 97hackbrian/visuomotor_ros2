#!/usr/bin/env bash
# Ver en el PC la cámara D435i que corre en la Jetson, por Wi-Fi.
#
#   tools/xarm5/view_camera_remote.sh [--no-relay] [--full] [--width 320] [--quality 40] [--hz 15] [IP_JETSON]
#
# Por defecto (vista LIVIANA, poca latencia): copia tools/xarm5/camera_preview_relay.py al contenedor de la Jetson y
# lo lanza en segundo plano si no corre; reduce la imagen de color a --width px, JPEG --quality, a --hz como máximo, y
# publica /camera_preview/image/compressed (~5-10 KB por cuadro). La imagen cruda que graba el recolector no cambia.
# --no-relay: NO lanza el relevo y solo abre el visor sobre /camera_preview/image/compressed, que publica el propio
# recolector (xarm5_freedrive_recorder.py, parámetros preview_*; solo con suscriptores). USARLO cuando el recolector corre:
# el relevo es un segundo proceso que se suscribe a la imagen y suma CPU en la Jetson.
# --full: usa el /compressed de realsense a 640x480 (~100 KB por cuadro; por Wi-Fi llegaba a ~7 Hz con retraso).
# Abre rqt_image_view en el contenedor visuomotor_ros2 del PC con el mismo entorno DDS que run_remote_rviz.sh
# (dominio 42, CycloneDDS unicast al peer). Cerrar la ventana termina el visor; el relevo de la Jetson sigue
# (detenerlo: ssh jetson@IP "docker exec visuomotor_orin_inference pkill -f camera_preview_relay.py").
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
JETSON_IP=172.16.35.107; FULL=0; NORELAY=0; WIDTH=320; QUALITY=40; HZ=5
CONTAINER=${CONTAINER:-visuomotor_orin_inference}
while [ $# -gt 0 ]; do
  case $1 in
    --full) FULL=1; shift ;;
    --no-relay) NORELAY=1; shift ;;
    --width) WIDTH=$2; shift 2 ;;
    --quality) QUALITY=$2; shift 2 ;;
    --hz) HZ=$2; shift 2 ;;
    -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) JETSON_IP=$1; shift ;;
  esac
done
SSHO="-o BatchMode=yes -o ConnectTimeout=5"
if [ "$FULL" = 1 ]; then
  TOPIC=/camera/camera/color/image_raw/compressed
else
  TOPIC=/camera_preview/image/compressed
  if [ "$NORELAY" = 1 ]; then
    echo "sin relevo: la vista previa la publica el recolector (hay que tenerlo corriendo)"
  else
  command scp -q $SSHO "$HERE/camera_preview_relay.py" "jetson@$JETSON_IP:/tmp/camera_preview_relay.py"
  command ssh -n $SSHO "jetson@$JETSON_IP" "docker cp /tmp/camera_preview_relay.py $CONTAINER:/tmp/camera_preview_relay.py && \
    docker exec $CONTAINER pkill -f camera_preview_relay.py; \
    docker exec -d -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 $CONTAINER /ros_ws/entrypoint.sh nice -n 10 python3 /tmp/camera_preview_relay.py \
      --width $WIDTH --quality $QUALITY --hz $HZ"
  echo "relevo de vista previa lanzado en la Jetson ($WIDTH px, JPEG $QUALITY, $HZ Hz)"
  fi
fi
xhost +local:root >/dev/null 2>&1 || true
xhost +local:hackbrian >/dev/null 2>&1 || true
exec docker exec -u 1000 \
    -e DISPLAY="${DISPLAY:-:0}" \
    -e WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-}" \
    -e DDS_PEER="${JETSON_IP}" \
    visuomotor_ros2 bash -c "source /ros/.bashrc && export DDS_PEER=${JETSON_IP} && \
        ros2 run rqt_image_view rqt_image_view ${TOPIC}"
