#!/usr/bin/env bash
# Escaneo de herramientas con la D435i (docs/escaneo_3d/README.md, sección 5). Desde la raíz del repo, en la portátil.
#
#   tools/scan/capture/run_capture.sh build                      # imagen visuomotor_scan_capture:v1 (una vez, ~3 GB)
#   tools/scan/capture/run_capture.sh replay <carpeta> [args]    # prueba sin cámara, con ventana
#   tools/scan/capture/run_capture.sh camera                     # driver de la D435i con el perfil de escaneo (otra terminal)
#   tools/scan/capture/run_capture.sh flat                       # ¿la hoja del tablero está plana? en vivo, con la cámara abierta
#   tools/scan/capture/run_capture.sh calib                      # forma real de la hoja y lente, con el tablero vacío (1 minuto)
#   tools/scan/capture/run_capture.sh scan --tool rociador --peso-g 412 --cotas "largo=231.5" [args]
#   tools/scan/capture/run_capture.sh join <pasada_A> <pasada_B> --espesor-mm <calibre> --out <carpeta>
#   tools/scan/capture/run_capture.sh check datasets/scans/<h>   # ¿quedó bien? antes de despegar la pieza de unión
#   tools/scan/capture/run_capture.sh agarre <refinado> [otro…]  # por dónde toma la garra cada modelo final: dos clics en una ventana
#   tools/scan/capture/run_capture.sh pdf [--papel carta]        # hojas para imprimir (pieza de unión y tablero de repuesto, 1:1)
#
# DDS local (dominio 0, solo esta máquina), como la recolección de demos. Los datos quedan en datasets/scans/ (fuera de git).
set -euo pipefail
cd "$(dirname "$0")/../../.."
REPO="$PWD"
IMG=visuomotor_scan_capture:v1
CAM_IMG=visuomotor_ros2_vo:jazzy
DDS=(-e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" -e ROS_LOCALHOST_ONLY=1
     -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e CYCLONEDDS_URI=file:///ros/tools/scan/capture/cyclonedds_scan.xml)
X11=(-e DISPLAY="${DISPLAY:-:0}" -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
[ -f "${XAUTHORITY:-$HOME/.Xauthority}" ] && X11+=(-v "${XAUTHORITY:-$HOME/.Xauthority}":/tmp/.Xauthority:ro -e XAUTHORITY=/tmp/.Xauthority)
run() {  # contenedor desechable con GPU, red del host y el repo en /ros; archivos a nombre del usuario
  docker run --rm -it --gpus all --net=host --ipc=host -u "$(id -u):$(id -g)" -e HOME=/tmp "${DDS[@]}" "${X11[@]}" \
    -v "$REPO":/ros -w /ros "$@"
}
cmd="${1:-}"; shift || true
case "$cmd" in
  build)  docker build -t "$IMG" tools/scan/capture ;;
  replay) d="$(realpath "$1")"; shift
          run -v "$d":/replay:ro "$IMG" bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/scan/capture/scan_capture.py \
            --tool prueba_replay --no-save --replay /replay --realtime --hold 3 $*" ;;
  camera) docker run --rm -it --name visuomotor_scan_camera --net=host --ipc=host --privileged "${DDS[@]}" -e ROS_HOME=/tmp/.ros \
            -v /dev:/dev:rw -v /sys:/sys:rw -v /dev/bus/usb:/dev/bus/usb:rw -v "$REPO":/ros:ro -w /ros "$CAM_IMG" \
            bash -c "source /opt/ros/jazzy/setup.bash && ros2 run realsense2_camera realsense2_camera_node --ros-args \
              -r __ns:=/camera -r __node:=camera --params-file /ros/visuomotor_bringup/config/realsense/d435i_scan_params.yaml" ;;
  flat)   run "$IMG" bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/scan/capture/check_board_flat.py ${*:+$(printf '%q ' "$@")}" ;;
  calib)  run "$IMG" bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/scan/capture/board_fit.py live ${*:+$(printf '%q ' "$@")}" ;;
  scan)   run "$IMG" bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/scan/capture/scan_capture.py $(printf '%q ' "$@")" ;;
  join)   run "$IMG" python3 tools/scan/capture/join_faces.py "$@" ;;
  check)  for f in "$1"/*/calibracion.json; do                      # primero corrige las poses de las pasadas nuevas (deja <pasada>/correccion/)
            d="$(dirname "$f")"; [ -f "$d/meta.json" ] && [ ! -f "$d/correccion/informe.json" ] || continue
            docker run --rm -u "$(id -u):$(id -g)" -v "$REPO":/ros -w /ros "$IMG" python3 -B tools/scan/capture/board_fit.py pass "$d"
          done
          python3 -B tools/scan/capture/check_scan.py "$@" ;;       # OpenCV y NumPy del host
  agarre) run "$IMG" python3 -B tools/scan/refine/marcar_sujecion.py "$@"
          for d in "$@"; do                                         # lo recién marcado pasa a los USD y a refinado.json
            j="$d/sujecion_marcada.json"; [ -f "$j" ] && [ "$j" -nt "$d/refinado.json" ] || continue
            docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$REPO":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 \
              tools/scan/refine/poner_sujecion.py "$d" $(python3 -c 'import json, sys; g = json.load(open(sys.argv[1])); print("--centro", *("%.5f" % x for x in g["centro"]), "--cierre-deg", "%.2f" % g["cierre_deg"], "--ancho-m", "%.5f" % g["ancho_m"])' "$j")
          done ;;
  pdf)    python3 -B tools/scan/capture/make_print_sheets.py "$@" ;;
  *) sed -n 2,14p "$0"; exit 1 ;;
esac
