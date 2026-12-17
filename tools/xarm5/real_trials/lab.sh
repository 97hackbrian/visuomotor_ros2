#!/usr/bin/env bash
# Herramientas del laboratorio desde el PC: chequeo de la Jetson, cámara y puente, vista de HOME3 y modelos nuevos.
#   tools/xarm5/real_trials/lab.sh check                       # imprime OK/FALLA; sale con 0 solo si pasan los críticos
#   tools/xarm5/real_trials/lab.sh stack camera-start|camera-stop|bridge-start dry|bridge-start real|bridge-stop|status
#   tools/xarm5/real_trials/lab.sh view                        # foto de la cámara a $SESSION/views/home3_<HHMMSS>.png
#   tools/xarm5/real_trials/lab.sh model-push <carpeta_checkpoint> [nombre]   # copia el modelo al contenedor de la Jetson
#   tools/xarm5/real_trials/lab.sh models-sync [ID ...]        # copia deploy/jetson/models/<ID> a la Jetson (solo lo que falta o difiere) y verifica sha256 (exige JETSON_REPO)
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
J="ssh -n $SSHO $JETSON"
DX="docker exec $CONTAINER /ros_ws/entrypoint.sh"
usage() { sed -n '2,9p' "$0" | grep -E '^#   tools' >&2; }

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
    for d in "$REPO"/deploy/jetson/models/*/; do
      [ -f "$d/SHA256SUMS" ] || continue; id=$(basename "$d")
      if $J "docker exec $CONTAINER test -f /ros_ws/models/$id/model.safetensors"; then ok "/ros_ws/models/$id/model.safetensors existe"
      else fail "falta /ros_ws/models/$id/model.safetensors (¿contenedor sin el volumen ./models? ver models-sync)"; fi
      if [ -n "$JETSON_REPO" ]; then
        if $J "cd $JETSON_REPO/deploy/jetson/models/$id && sha256sum -c SHA256SUMS >/dev/null 2>&1"; then ok "sha256sum -c en deploy/jetson/models/$id"
        else fail "sha256sum -c falla en deploy/jetson/models/$id"; fi
      fi
    done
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
  models-sync)
    shift
    [ -n "$JETSON_REPO" ] || { echo "ERROR: define JETSON_REPO (ruta del repo en la Jetson)"; exit 2; }
    MD=$REPO/deploy/jetson/models
    IDS=("$@")
    if [ ${#IDS[@]} -eq 0 ]; then
      for d in "$MD"/*/; do [ -f "$d/SHA256SUMS" ] && IDS+=("$(basename "$d")"); done
    fi
    [ ${#IDS[@]} -gt 0 ] || { echo "no hay modelos en $MD"; exit 1; }
    $J true 2>/dev/null || { echo "sin conexión con $JETSON"; exit 1; }
    CRUN=$([ "$($J "docker inspect -f '{{.State.Running}}' $CONTAINER 2>/dev/null")" = "true" ] && echo 1 || echo 0)
    [ "$CRUN" -eq 1 ] || echo "AVISO: el contenedor $CONTAINER no corre; se omite la comprobación dentro del contenedor"
    RES=(); BAD=0; NEEDREC=0
    for id in "${IDS[@]}"; do
      [[ $id =~ ^[A-Za-z0-9._-]+$ ]] && [ -f "$MD/$id/SHA256SUMS" ] || { echo "FALLA $id: no está en $MD (o sin SHA256SUMS)"; RES+=("FALLA $id"); BAD=1; continue; }
      RD=$JETSON_REPO/deploy/jetson/models/$id; ERR=0
      FILES=$(awk '{print $2}' "$MD/$id/SHA256SUMS" | sed 's/^\*//'; echo SHA256SUMS)
      for f in README.md replay_report.json; do [ -f "$MD/$id/$f" ] && FILES="$FILES"$'\n'"$f"; done
      FILES=$(echo "$FILES" | sort -u)
      # Un solo ssh por modelo: crea la carpeta e imprime los sha256 remotos ("<sha> <archivo>" o "- <archivo>" si falta)
      REMOTE=$($J "mkdir -p $RD && cd $RD && for f in $(echo $FILES | tr '\n' ' '); do if [ -f \"\$f\" ]; then echo \"\$(sha256sum \"\$f\" | cut -d' ' -f1) \$f\"; else echo \"- \$f\"; fi; done") \
        || { echo "FALLA $id: ssh/mkdir"; RES+=("FALLA $id"); BAD=1; continue; }
      NCOPY=0
      for f in $FILES; do
        LOC=$(sha256sum "$MD/$id/$f" | cut -d' ' -f1)
        if echo "$REMOTE" | grep -qx "$LOC $f"; then continue; fi
        scp -q $SSHO "$MD/$id/$f" "$JETSON:$RD/$f" && NCOPY=$((NCOPY + 1)) || { echo "  falló scp de $id/$f"; ERR=1; }
      done
      echo "$id: $NCOPY archivo(s) copiado(s)"
      $J "cd $RD && sha256sum -c SHA256SUMS >/dev/null 2>&1" || { echo "  sha256sum -c falla en la Jetson para $id"; ERR=1; }
      if [ "$CRUN" -eq 1 ]; then
        SHA_PC=$(sha256sum "$MD/$id/model.safetensors" | cut -d' ' -f1)
        if ! $J "docker exec $CONTAINER test -d /ros_ws/models" 2>/dev/null; then
          NEEDREC=1; echo "  /ros_ws/models no existe en el contenedor"; ERR=1
        else
          SHA_C=$($J "docker exec $CONTAINER sha256sum /ros_ws/models/$id/model.safetensors 2>/dev/null" | cut -d' ' -f1)
          [ "$SHA_C" = "$SHA_PC" ] || { echo "  sha256 en el contenedor distinto (PC ${SHA_PC:0:12}, contenedor ${SHA_C:-ninguno})"; ERR=1; }
        fi
      fi
      if [ "$ERR" -eq 0 ]; then RES+=("OK    $id"); else RES+=("FALLA $id"); BAD=1; fi
    done
    [ "$NEEDREC" -eq 1 ] && echo "Hay que recrear el contenedor para montar ./models: en $JETSON_REPO/deploy/jetson ejecutar: docker compose -f docker-compose.yml -f docker-compose.realsense.yml up -d"
    echo "--- resumen"; printf '%s\n' "${RES[@]}"
    exit "$BAD" ;;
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
