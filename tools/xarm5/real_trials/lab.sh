#!/usr/bin/env bash
# Herramientas del laboratorio desde el PC: chequeo de la Jetson, cámara y puente, vista de HOME3 y modelos nuevos.
#   tools/xarm5/real_trials/lab.sh check                       # imprime OK/FALLA; sale con 0 solo si pasan los críticos
#   tools/xarm5/real_trials/lab.sh stack camera-start|camera-stop|bridge-start dry|bridge-start real|bridge-stop|status
#   tools/xarm5/real_trials/lab.sh view                        # foto de la cámara a $SESSION/views/home3_<HHMMSS>.png
#   tools/xarm5/real_trials/lab.sh model-push <carpeta_checkpoint> [nombre]   # copia el modelo al contenedor de la Jetson
#   tools/xarm5/real_trials/lab.sh smoother [<min_cutoff> <beta> [d_cutoff]]  # muestra o cambia el filtro /pose_smoother (vuelve al YAML si se relanza el puente)
# Variables: JETSON, CONTAINER, SESSION (como run_trial_fast.sh) y JETSON_REPO (ruta del repo en la Jetson, sin valor
# por defecto; si falta, 'check' se salta la comparación del HEAD y los SHA256SUMS).
# 'bridge-start real' solo lanza el puente en modo real DESARMADO; armar es siempre una acción aparte del usuario.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
JETSON=${JETSON:-jetson@172.16.35.107}; CONTAINER=${CONTAINER:-visuomotor_orin_inference}
SESSION=${SESSION:-$REPO/experiments/xarm5_real_trials/$(date +%F)}
JETSON_REPO=${JETSON_REPO:-}
SSHO="-o BatchMode=yes -o ConnectTimeout=5"
J="ssh $SSHO $JETSON"
DX="docker exec $CONTAINER /ros_ws/entrypoint.sh"
usage() { sed -n '2,7p' "$0" | grep -E '^#   tools' >&2; }

# Copia jetson/* al contenedor (mismo patrón que run_trial_fast.sh)
push_scripts() {
  $J "rm -rf /tmp/vtrials_src && mkdir -p /tmp/vtrials_src" || { echo "sin conexión con $JETSON"; return 1; }
  scp -q $SSHO "$HERE"/jetson/*.py "$HERE"/jetson/*.sh "$JETSON":/tmp/vtrials_src/ || { echo "sin conexión con $JETSON"; return 1; }
  $J "docker exec $CONTAINER mkdir -p /tmp/vtrials && docker cp /tmp/vtrials_src/. $CONTAINER:/tmp/vtrials/"
}
filt() { grep -vE "UserWarning|warn\(|^$"; }

case "${1:-}" in
  check)
    CRIT=0
    ok() { echo "OK    $1"; }
    fail() { echo "FALLA $1"; CRIT=1; }
    if $J true 2>/dev/null; then ok "ssh responde ($JETSON)"; else fail "ssh no responde ($JETSON)"; echo "críticos fallidos: no se sigue"; exit 1; fi
    if [ "$($J "docker inspect -f '{{.State.Running}}' $CONTAINER 2>/dev/null")" = "true" ]; then ok "contenedor $CONTAINER corriendo"
    else fail "contenedor $CONTAINER no corre"; exit 1; fi
    if $J "docker exec $CONTAINER grep -q episode_mode /ros_ws/src/visuomotor_ros2/visuomotor_ros2/policy_node.py"; then
      ok "imagen con episode_mode en policy_node.py"; else fail "la imagen no tiene episode_mode en policy_node.py (reconstruir)"; fi
    if $J "docker exec $CONTAINER grep -q clamp_yaw_near /ros_ws/src/visuomotor_bringup/scripts/xarm5_bridge.py"; then
      ok "imagen con clamp_yaw_near en xarm5_bridge.py"; else fail "la imagen no tiene clamp_yaw_near en xarm5_bridge.py (reconstruir)"; fi
    for m in model model_v7; do
      if $J "docker exec $CONTAINER test -f /ros_ws/$m/model.safetensors"; then ok "/ros_ws/$m/model.safetensors existe"
      else fail "falta /ros_ws/$m/model.safetensors"; fi
    done
    if [ -n "$JETSON_REPO" ]; then
      HJ=$($J "git -C $JETSON_REPO rev-parse HEAD 2>/dev/null"); HP=$(git -C "$REPO" rev-parse HEAD)
      if [ -n "$HJ" ] && [ "$HJ" = "$HP" ]; then ok "HEAD de la Jetson = HEAD del PC (${HP:0:9})"
      else fail "HEAD distinto: PC ${HP:0:9}, Jetson ${HJ:0:9}"; fi
      for m in model model_v7; do
        if $J "cd $JETSON_REPO/deploy/jetson/$m && sha256sum -c SHA256SUMS >/dev/null 2>&1"; then ok "sha256sum -c en deploy/jetson/$m"
        else fail "sha256sum -c falla en deploy/jetson/$m"; fi
      done
    else
      echo "AVISO JETSON_REPO sin definir: se saltan el HEAD y los SHA256SUMS"
    fi
    echo "--- stack.sh status (informativo)"
    push_scripts >/dev/null 2>&1 && timeout 60 $J "$DX bash /tmp/vtrials/stack.sh status" 2>&1 | filt
    [ "$CRIT" -eq 0 ] && echo "TODO LO CRÍTICO OK" || echo "HAY FALLAS CRÍTICAS"
    exit "$CRIT" ;;
  stack)
    shift
    case "${1:-}" in
      camera-start|camera-stop|bridge-stop|status|bridge-start) ;;
      *) usage; exit 2 ;;
    esac
    [ "$1" = bridge-start ] && case "${2:-}" in dry|real) ;; *) usage; exit 2 ;; esac
    push_scripts || exit 1
    DXE="docker exec -e 'BRIDGE_EXTRA_ARGS=${BRIDGE_EXTRA_ARGS:-}' -e CAMERA_TIMEOUT=${CAMERA_TIMEOUT:-30} -e BRIDGE_TIMEOUT=${BRIDGE_TIMEOUT:-40} $CONTAINER /ros_ws/entrypoint.sh"
    timeout 200 $J "$DXE bash /tmp/vtrials/stack.sh $*" 2>&1 | filt
    exit "${PIPESTATUS[0]}" ;;
  view)
    push_scripts || exit 1
    OUT=$SESSION/views/home3_$(date +%H%M%S).png; mkdir -p "$SESSION/views"
    timeout 60 $J "$DX python3 /tmp/vtrials/grab_home3.py >/dev/null 2>&1; docker cp $CONTAINER:/tmp/vtrials/pre.png /tmp/vtrials_view.png" \
      && scp -q $SSHO "$JETSON":/tmp/vtrials_view.png "$OUT" && echo "vista guardada: $OUT" || { echo "no se pudo traer la vista"; exit 1; } ;;
  model-push)
    SRC=${2:-}; [ -n "$SRC" ] || { usage; exit 2; }
    SRC=$(cd "$SRC" 2>/dev/null && pwd) || { echo "no existe la carpeta: ${2:-}"; exit 1; }
    for f in model.safetensors config.json; do [ -f "$SRC/$f" ] || { echo "falta $f en $SRC"; exit 1; }; done
    FILES="model.safetensors config.json"
    [ -f "$SRC/training_meta.json" ] && FILES="$FILES training_meta.json"
    # checkpoints/epoch_N: el run está dos niveles arriba y su training_meta.json también sirve
    META=""
    case "$(basename "$(dirname "$SRC")")" in
      checkpoints) RUN=$(basename "$(dirname "$(dirname "$SRC")")"); NAME_DEF="${RUN}_$(basename "$SRC")"
                   [ -f "$SRC/training_meta.json" ] || { [ -f "$(dirname "$(dirname "$SRC")")/training_meta.json" ] && META=$(dirname "$(dirname "$SRC")")/training_meta.json; } ;;
      *) NAME_DEF=$(basename "$SRC") ;;
    esac
    NAME=${3:-$NAME_DEF}
    [[ $NAME =~ ^[A-Za-z0-9._-]+$ ]] || { echo "nombre inválido: $NAME"; exit 1; }
    echo "modelo: $SRC -> nombre $NAME (${FILES}${META:+ + training_meta.json del run})"
    SHA_PC=$(sha256sum "$SRC/model.safetensors" | cut -d' ' -f1)
    $J "rm -rf /tmp/vtrials_models/$NAME && mkdir -p /tmp/vtrials_models/$NAME" || { echo "sin conexión con $JETSON"; exit 1; }
    for f in $FILES; do scp -q $SSHO "$SRC/$f" "$JETSON:/tmp/vtrials_models/$NAME/$f" || { echo "falló scp de $f"; exit 1; }; done
    [ -n "$META" ] && scp -q $SSHO "$META" "$JETSON:/tmp/vtrials_models/$NAME/training_meta.json"
    $J "docker exec $CONTAINER mkdir -p /tmp/vtrials/models && docker exec $CONTAINER rm -rf /tmp/vtrials/models/$NAME && docker cp /tmp/vtrials_models/$NAME $CONTAINER:/tmp/vtrials/models/$NAME" \
      || { echo "falló docker cp"; exit 1; }
    SHA_J=$($J "docker exec $CONTAINER sha256sum /tmp/vtrials/models/$NAME/model.safetensors" | cut -d' ' -f1)
    if [ "$SHA_J" != "$SHA_PC" ]; then echo "ERROR: sha256 distinto (PC $SHA_PC, contenedor ${SHA_J:-ninguno})"; exit 1; fi
    echo "sha256 verificado: $SHA_PC"
    echo "MODEL_DIR=/tmp/vtrials/models/$NAME"
    echo "AVISO: el modelo vive en /tmp del contenedor y se pierde si se recrea el contenedor." ;;
  smoother)
    # Sin argumentos: muestra los valores actuales; con valores: los fija (el nodo los relee cada 1 s) y los muestra
    show_smoother() {
      for p in min_cutoff beta d_cutoff; do
        echo "pose_smoother $p: $(timeout 20 $J "$DX ros2 param get /pose_smoother $p" 2>&1 | filt | tr -d '\r')"; done
    }
    if [ $# -gt 1 ]; then
      [ $# -ge 3 ] && [ $# -le 4 ] || { usage; exit 2; }
      for v in "${@:2}"; do
        [[ $v =~ ^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$ ]] && awk -v x="$v" 'BEGIN{exit !(x > 0)}' \
          || { echo "valor inválido (debe ser un número > 0): $v"; exit 2; }
      done
      # Los parámetros son double: un entero se escribe con ".0" (ros2 param set rechaza int en un double)
      fl() { case "$1" in *[.eE]*) echo "$1" ;; *) echo "$1.0" ;; esac; }
      MINC=$(fl "$2"); BETA=$(fl "$3"); DC=${4:+$(fl "$4")}
      timeout 20 $J "$DX ros2 param set /pose_smoother min_cutoff $MINC" 2>&1 | filt
      timeout 20 $J "$DX ros2 param set /pose_smoother beta $BETA" 2>&1 | filt
      [ -n "$DC" ] && { timeout 20 $J "$DX ros2 param set /pose_smoother d_cutoff $DC" 2>&1 | filt; }
      echo "(vuelven al YAML si se relanza el puente)"
    fi
    show_smoother; exit 0 ;;
  *) usage; exit 2 ;;
esac
