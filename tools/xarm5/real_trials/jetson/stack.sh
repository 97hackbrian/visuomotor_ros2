#!/usr/bin/env bash
# Pila de la Jetson (DENTRO del contenedor): cámara y puente como procesos desacoplados, para no abrir terminales a mano.
#   stack.sh camera-start | camera-stop
#   stack.sh bridge-start dry|real | bridge-stop
#   stack.sh status
# El puente SIEMPRE arranca desarmado: este script nunca llama a /xarm5_bridge/arm.
# Variables: LOGDIR (/tmp/vtrials), BRIDGE_EXTRA_ARGS (vacío; solo para probar en el PC con el robot simulado),
#            CAMERA_TIMEOUT (30), BRIDGE_TIMEOUT (40).
# Los patrones de pgrep NO deben aparecer en la línea de comandos de este script: se llama como 'bash stack.sh sub'.
LOGDIR=${LOGDIR:-/tmp/vtrials}
BRIDGE_EXTRA_ARGS=${BRIDGE_EXTRA_ARGS:-}
CAMERA_TIMEOUT=${CAMERA_TIMEOUT:-30}
BRIDGE_TIMEOUT=${BRIDGE_TIMEOUT:-40}
CAM_TOPIC=${CAM_TOPIC:-/camera/camera/color/image_raw}
CAM_PAT='ros2 launch visuomotor_bringup d435i_camera'
CAM_NODES='realsense2_camera_node'
BR_PAT='ros2 launch visuomotor_bringup xarm5_real'
BR_NODES='lib/visuomotor_bringup/(xarm5_bridge|pose_smoother|xarm5_teleop_marker)|robot_state_publisher|xarm_driver_node'
mkdir -p "$LOGDIR"

# Procesos VIVOS que casan con el patrón (un zombi <defunct> sin recolectar por el init del contenedor no cuenta)
live() {
  local p st
  for p in $(pgrep -f "$1"); do
    st=$(awk '{print $3}' "/proc/$p/stat" 2>/dev/null); [ -n "$st" ] && [ "$st" != Z ] && echo "$p"
  done
}
alive() { [ -n "$(live "$1")" ]; }
# Lanzamiento desacoplado: un proceso en segundo plano de un shell no interactivo hereda SIGINT ignorado y el ros2 launch
# no se detendría con Ctrl-C; se restaura SIG_DFL antes del exec. Uso: detach LOG cmd...
detach() {
  local log=$1; shift
  setsid nohup python3 -c 'import os,signal,sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' \
    "$@" < /dev/null > "$log" 2>&1 &
}

# Imágenes recibidas en 2 s (rclpy breve; no 'ros2 topic hz')
count_images() {
  python3 - "$CAM_TOPIC" <<'PY' 2>/dev/null
import sys, time, rclpy
from sensor_msgs.msg import Image
rclpy.init(); n = rclpy.create_node("stack_img_count"); c = [0]; t = [None]
n.create_subscription(Image, sys.argv[1], lambda m: c.__setitem__(0, c[0] + 1), 10)
t0 = time.time()
while time.time() - t0 < 2.0:
    rclpy.spin_once(n, timeout_sec=0.05)
print(c[0])
PY
}
bridge_status() { timeout 8 ros2 topic echo --once /xarm5_bridge/status 2>/dev/null | head -1; }
# Detiene la cámara: SIGINT al launch, hasta 10 s de espera y KILL de lo que quede
cam_stop() {
  local pids; pids=$(live "$CAM_PAT" | tr '\n' ' ')
  [ -n "$pids" ] && kill -INT $pids 2>/dev/null
  for i in $(seq 1 20); do alive "$CAM_PAT|$CAM_NODES" || break; sleep 0.5; done
  if alive "$CAM_PAT|$CAM_NODES"; then
    echo "forzando cierre de la cámara"; pkill -KILL -f "$CAM_PAT|$CAM_NODES"; sleep 0.5; fi
  ! alive "$CAM_PAT|$CAM_NODES"
}
bridge_running() { alive "$BR_PAT" || alive "lib/visuomotor_bringup/xarm5_bridge"; }

case "${1:-}" in
  camera-start)
    if alive "$CAM_PAT"; then echo "la cámara ya corre (pids: $(live "$CAM_PAT" | tr '\n' ' '))"; exit 0; fi
    detach "$LOGDIR/camera.log" ros2 launch visuomotor_bringup d435i_camera.launch.py
    PID=$!; OK=0; T0=$SECONDS
    while [ $((SECONDS - T0)) -lt "$CAMERA_TIMEOUT" ]; do
      if ! kill -0 "$PID" 2>/dev/null && ! alive "$CAM_PAT"; then
        echo "ERROR: la cámara murió durante el arranque; fin del log:"; tail -n 25 "$LOGDIR/camera.log"; cam_stop >/dev/null; exit 1; fi
      N=$(count_images); N=${N:-0}
      if [ "$N" -ge 10 ]; then OK=1; break; fi
    done
    if [ "$OK" -ne 1 ]; then
      echo "ERROR: la cámara no entregó >= 10 imágenes en 2 s en ${CAMERA_TIMEOUT} s; fin del log:"
      tail -n 25 "$LOGDIR/camera.log"; cam_stop >/dev/null; exit 1; fi
    echo "cámara lista: $N imágenes en 2 s en $CAM_TOPIC"
    ;;
  camera-stop)
    if cam_stop; then echo "cámara detenida"; else echo "ERROR: queda algo de la cámara"; exit 1; fi
    ;;
  bridge-start)
    case "${2:-}" in
      dry) WANT=True; ARGS="dry_run:=true" ;;
      real) WANT=False; ARGS="dry_run:=false" ;;
      *) echo "uso: stack.sh bridge-start dry|real"; exit 2 ;;
    esac
    if bridge_running; then
      ST=$(bridge_status)
      CUR=$(echo "$ST" | grep -oE 'dry_run=(True|False)' | head -1 | cut -d= -f2)
      if [ "$CUR" = "$WANT" ]; then echo "el puente ya corre en modo $2: $ST"; exit 0; fi
      CURN=$([ "$CUR" = "True" ] && echo dry || { [ "$CUR" = "False" ] && echo real || echo desconocido; })
      echo "el puente ya corre en modo $CURN: primero bridge-stop"; exit 2
    fi
    LOG="$LOGDIR/bridge_$2.log"
    # SIN armar: el arme es solo del usuario o del flujo de ensayos
    detach "$LOG" ros2 launch visuomotor_bringup xarm5_real.launch.py $ARGS $BRIDGE_EXTRA_ARGS
    PID=$!; T0=$SECONDS; ST=""
    while [ $((SECONDS - T0)) -lt "$BRIDGE_TIMEOUT" ]; do
      if ! kill -0 "$PID" 2>/dev/null && ! alive "$BR_PAT"; then
        echo "ERROR: el puente murió durante el arranque; fin del log:"; tail -n 25 "$LOG"; exit 1; fi
      ST=$(bridge_status)
      if echo "$ST" | grep -q " err=0 " && echo "$ST" | grep -q "dry_run=$WANT"; then
        echo "puente listo (modo $2, desarmado): $ST"; exit 0; fi
      sleep 1
    done
    echo "ERROR: el puente no reportó err=0 con dry_run=$WANT en ${BRIDGE_TIMEOUT} s (último status: ${ST:-ninguno}); fin del log:"
    tail -n 25 "$LOG"; exit 1
    ;;
  bridge-stop)
    if bridge_running; then
      # Desarmar es inofensivo
      timeout 10 ros2 service call /xarm5_bridge/disarm std_srvs/srv/Trigger 2>&1 | grep -E "message" | sed 's/^/disarm: /'
    fi
    pids=$(live "$BR_PAT" | tr '\n' ' ')
    [ -n "$pids" ] && kill -INT $pids 2>/dev/null
    for i in $(seq 1 30); do alive "$BR_PAT" && { sleep 0.5; continue; }; break; done
    # Un SIGINT al grupo ya dejó vivo pose_smoother.py: se rematan los nodos por patrón
    if alive "$BR_PAT|$BR_NODES"; then
      echo "forzando cierre de: $(live "$BR_PAT|$BR_NODES" | tr '\n' ' ')"
      pkill -KILL -f "$BR_PAT|$BR_NODES"; sleep 1; fi
    if alive "$BR_PAT|$BR_NODES"; then echo "ERROR: queda algo del puente"; exit 1; fi
    echo "puente detenido"
    ;;
  status)
    if alive "$CAM_PAT"; then echo "camara: $(count_images) imágenes en 2 s"; else echo "camara: apagada"; fi
    if bridge_running; then ST=$(bridge_status); echo "puente: ${ST:-corriendo, sin status}"; else echo "puente: apagado"; fi
    if alive 'policy_node .*episode_mode:=service'; then
      echo "servidor de política: $(timeout 4 ros2 topic echo --once /policy_node/episode_state 2>/dev/null | grep -m1 data || echo 'corriendo, sin episode_state')"
    else echo "servidor de política: apagado"; fi
    echo "procesos: camara=$(live "$CAM_PAT|$CAM_NODES" | wc -l) puente=$(live "$BR_PAT|$BR_NODES" | wc -l) servidor=$(live 'policy_node .*episode_mode:=service' | wc -l)"
    ;;
  *) echo "uso: stack.sh camera-start|camera-stop|bridge-start dry|real|bridge-stop|status"; exit 2 ;;
esac
