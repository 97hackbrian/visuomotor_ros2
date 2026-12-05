#!/usr/bin/env bash
# Sesión de recolección de demostraciones con el xArm5 en Free-Drive (modo manual), desde el PC.
# La cámara, el puente y el recolector corren en la Jetson (contenedor de inferencia); el PC lleva el tmux, la voz,
# la copia de los episodios y el armado del dataset. NUNCA mueve ni arma el brazo: el puente queda DESARMADO y el
# movimiento lo hace solo el operador a mano (y [H][H] del recolector, que vuelve a HOME3 con el puente desarmado).
#
#   tools/xarm5/freedrive/fd_session.sh check                 # solo lectura: Jetson, montaje, imagen, YAML, disco, PC
#   tools/xarm5/freedrive/fd_session.sh up                    # cámara + puente (real, desarmado, free_drive_enabled)
#   tools/xarm5/freedrive/fd_session.sh collect [dataset]     # tmux: recolector (teclado) + voz; copia el programa
#   tools/xarm5/freedrive/fd_session.sh pull [dataset]        # Jetson -> PC (rsync sin sobrescribir) + sha256sum -c
#   tools/xarm5/freedrive/fd_session.sh build [dataset] [destino]   # make_freedrive_training_set.sh
#   tools/xarm5/freedrive/fd_session.sh status                # puente, recolector, episodios y disco
#   tools/xarm5/freedrive/fd_session.sh emergency-exit        # saca el brazo del modo manual (sin preguntas)
#   tools/xarm5/freedrive/fd_session.sh down [--stack]        # cierra recolector y voz; --stack: también puente y cámara
#
# Variables: JETSON (jetson@172.16.35.107), CONTAINER (visuomotor_orin_inference), JETSON_REPO (ruta del repo en la
#   Jetson; opcional: sirve para el commit del episodio, si falta se usa vacío), FD_DATASET (demonstrations_freedrive_v1),
#   FD_SCHEDULE (experiments/collection_schedules/freedrive_schedule_v1.csv), FD_GRIPPER_TYPE (none),
#   FD_TMUX_SESSION (freedrive), FD_RECORDER_ARGS (parámetros extra del recolector, p. ej. "-p auto_stop:=false"),
#   FD_FORCE_SCHEDULE=1 (reemplaza un programa distinto ya copiado), FD_MIN_FREE_GB (20),
#   FD_DRYRUN=1 (imprime los comandos remotos y locales con efecto en vez de ejecutarlos; sin red).
# Para el armado (build) se pasan tal cual FD_ROBOT_TIME_OFFSET_S, FD_WITH_DEPTH, FD_MIN_DONE_FRAMES, FD_REFERENCE y
# FD_EXTRA_ARGS (ver make_freedrive_training_set.sh).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
JETSON=${JETSON:-jetson@172.16.35.107}; CONTAINER=${CONTAINER:-visuomotor_orin_inference}
JETSON_REPO=${JETSON_REPO:-}
FD_DATASET=${FD_DATASET:-demonstrations_freedrive_v1}
FD_SCHEDULE=${FD_SCHEDULE:-experiments/collection_schedules/freedrive_schedule_v1.csv}
FD_GRIPPER_TYPE=${FD_GRIPPER_TYPE:-none}
FD_TMUX_SESSION=${FD_TMUX_SESSION:-freedrive}
FD_MIN_FREE_GB=${FD_MIN_FREE_GB:-20}
DRY=${FD_DRYRUN:-0}
SSHO="-o BatchMode=yes -o ConnectTimeout=5"
S=$FD_TMUX_SESSION
LAB=$REPO/tools/xarm5/real_trials/lab.sh
ANNOUNCER=$HERE/fd_announcer.sh

# Rutas dentro del contenedor de la Jetson
RAW_MOUNT=/ros_ws/datasets/raw_freedrive
PARAMS_DIR=/ros_ws/src/visuomotor_bringup/config/xarm5   # montada en vivo desde el repo de la Jetson (docker-compose.yml)
REC_PARAMS=$PARAMS_DIR/xarm5_freedrive_recorder_params.yaml
BRIDGE_PARAMS=$PARAMS_DIR/xarm5_real_params.yaml
BRIDGE_NS=/xarm5_bridge
REC_NODE=/xarm5_freedrive_recorder
CAM_TOPIC=/camera/camera/color/camera_info
# Patrones de pgrep (con corchete para que el propio pgrep no se encuentre a sí mismo)
PAT_BRIDGE='[x]arm5_bridge.py --ros-args'
PAT_REC='[x]arm5_freedrive_recorder.py --ros-args'

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
err() { echo "ERROR: $*" >&2; }
note_dry() { echo "[DRYRUN] $*" >&2; }

# ---------------------------------------------------------------------------------------------------------------------
# Acceso a la Jetson. En FD_DRYRUN=1 solo se imprime lo que se ejecutaría y la salida queda vacía.
#   jh  <comando>   : en el HOST de la Jetson (docker inspect, rsync...)
#   jc  <script>    : DENTRO del contenedor, con el entorno ROS del entrypoint; el script va por stdin (sin problemas
#                     de comillas) y su línea de comandos es 'bash -s', así que un pgrep no se encuentra a sí mismo
jh() {
  if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON: $*"; return 0; fi
  ssh -n $SSHO "$JETSON" "$@"
}
jc() {
  if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -s <<'EOS'"; sed 's/^/[DRYRUN]   /' <<<"$1" >&2; return 0; fi
  printf '%s\n' "$1" | ssh $SSHO "$JETSON" "docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -s"
}
# Orden local con efectos (tmux, rsync, lab.sh): en dry-run solo se imprime
lrun() {
  if [ "$DRY" = 1 ]; then note_dry "local: $*"; return 0; fi
  "$@"
}
# Valor de clave=valor en el texto del ~/status del puente
kv() { local k=$1 t=${2//[\'\"]/}; tr ' ' '\n' <<<"$t" | grep -m1 "^$k=" | cut -d= -f2- || true; }
bridge_status() { jc "timeout 6 ros2 topic echo --once $BRIDGE_NS/status --field data 2>/dev/null | grep -v '^WARNING' | head -1" || true; }
recorder_running() { [ -n "$(jc "pgrep -af '$PAT_REC' || true")" ]; }
bridge_running() { [ -n "$(jc "pgrep -af '$PAT_BRIDGE' || true")" ]; }
jetson_ok() { [ "$DRY" = 1 ] && return 0; jh true >/dev/null 2>&1; }
need_jetson() { jetson_ok || { err "la Jetson no responde por ssh ($JETSON)"; exit 1; }; }
valid_ds() { [[ ${1:-} =~ ^[A-Za-z0-9._-]+$ ]] || { err "nombre de dataset inválido: ${1:-}"; exit 2; }; }
# Carpeta de los episodios en el host de la Jetson (el origen del volumen montado), o JETSON_REPO como respaldo
raw_host_dir() {
  local src
  src=$(jh "docker inspect -f '{{range .Mounts}}{{if eq .Destination \"$RAW_MOUNT\"}}{{.Source}}{{end}}{{end}}' $CONTAINER" || true)
  if [ -z "$src" ] && [ -n "$JETSON_REPO" ]; then src=$JETSON_REPO/datasets/raw_freedrive; fi
  echo "$src"
}
has_mount() {
  [ "$DRY" = 1 ] && { jh "docker inspect -f '{{range .Mounts}}{{.Destination}} {{end}}' $CONTAINER"; return 0; }
  jh "docker inspect -f '{{range .Mounts}}{{.Destination}} {{end}}' $CONTAINER" 2>/dev/null | tr ' ' '\n' | grep -qx "$RAW_MOUNT"
}
compose_hint() {
  cat <<EOF
Falta el montaje $RAW_MOUNT en el contenedor $CONTAINER. NO se recrea solo (mataría lo que corre en él).
Con la cámara, el puente y el recolector detenidos (fd_session.sh down --stack), en la Jetson:
  cd <repo de la Jetson>/deploy/jetson && mkdir -p ../../datasets/raw_freedrive && \\
  docker compose -f docker-compose.yml -f docker-compose.realsense.yml -f docker-compose.freedrive.yml up -d
(desde entonces, levantar SIEMPRE con esos tres -f). Si el contenedor no usa el override de la cámara, quitar ese -f.
EOF
}

# ---------------------------------------------------------------------------------------------------------------------
cmd_check() {
  local crit=0
  ok() { echo "OK     $1"; }
  falta() { echo "FALTA  $1"; crit=1; }
  info() { echo "INFO   $1"; }
  aviso() { echo "AVISO  $1"; }
  echo "== Jetson ($JETSON, contenedor $CONTAINER)"
  if [ "$DRY" = 1 ]; then
    note_dry "ssh responde; contenedor corriendo; montaje $RAW_MOUNT; ejecutable; YAML; disco; cámara y puente"
    jh true; jh "docker inspect -f '{{.State.Running}}' $CONTAINER"; has_mount
    jc "ros2 pkg executables visuomotor_bringup | grep xarm5_freedrive_recorder.py"
    jc "python3 -c 'import yaml; ...lee $BRIDGE_PARAMS: free_drive_payload_measured, kg, cog, services...'"
    jc "df -BG --output=avail $RAW_MOUNT | tail -1"
    jc "timeout 6 ros2 topic echo --once $CAM_TOPIC ...; timeout 6 ros2 topic echo --once $BRIDGE_NS/status ..."
  else
    if jh true >/dev/null 2>&1; then ok "ssh responde ($JETSON)"; else falta "ssh no responde ($JETSON)"; echo "críticos fallidos: no se sigue con la Jetson"; fi
    if [ "$crit" = 0 ]; then
      if [ "$(jh "docker inspect -f '{{.State.Running}}' $CONTAINER 2>/dev/null" || true)" = "true" ]; then ok "contenedor $CONTAINER corriendo"
      else falta "contenedor $CONTAINER no corre"; fi
    fi
    if [ "$crit" = 0 ]; then
      if has_mount; then ok "montaje $RAW_MOUNT presente"; else falta "montaje $RAW_MOUNT ausente (usar -f docker-compose.freedrive.yml; ver 'up')"; fi
      if [ -n "$(jc "ros2 pkg executables visuomotor_bringup 2>/dev/null | grep xarm5_freedrive_recorder.py || true")" ]; then
        ok "xarm5_freedrive_recorder.py está en la imagen (ros2 pkg executables)"
      else falta "la imagen no tiene xarm5_freedrive_recorder.py (reconstruir la imagen de la Jetson)"; fi
      local yml
      yml=$(jc "python3 - <<'PY'
import yaml
d = yaml.safe_load(open('$BRIDGE_PARAMS'))
b = d['xarm5_bridge']['ros__parameters']
s = d['ufactory_driver']['ros__parameters'].get('services', {})
print('payload_measured=%s kg=%s cog_mm=%s enabled=%s set_tcp_load_param=%s sensitivity=%s' % (
    b.get('free_drive_payload_measured'), b.get('free_drive_tcp_load_kg'), b.get('free_drive_tcp_load_cog_mm'),
    b.get('free_drive_enabled'), b.get('free_drive_set_tcp_load'), b.get('free_drive_teach_sensitivity')))
print('driver_set_tcp_load=%s driver_set_teach_sensitivity=%s' % (s.get('set_tcp_load'), s.get('set_teach_sensitivity')))
PY" 2>&1 || true)
      if [ -n "$yml" ] && grep -q "^payload_measured=" <<<"$yml"; then
        echo "       $(sed -n 1p <<<"$yml")"; echo "       $(sed -n 2p <<<"$yml")"
        if grep -q "payload_measured=True" <<<"$yml"; then ok "free_drive_payload_measured: true (carga y centro de masa medidos)"
        else falta "free_drive_payload_measured: false: medir la carga y escribirla en el YAML (README, sección e)"; fi
        if grep -q "driver_set_tcp_load=True" <<<"$yml" && grep -q "driver_set_teach_sensitivity=True" <<<"$yml"; then
          ok "ufactory_driver.services: set_tcp_load y set_teach_sensitivity habilitados"
        else falta "ufactory_driver.services sin set_tcp_load o set_teach_sensitivity habilitado"; fi
        grep -q "enabled=True" <<<"$yml" && aviso "free_drive_enabled: true en el YAML (el defecto debe ser false; 'up' lo habilita por sesión)"
      else falta "no se pudo leer $BRIDGE_PARAMS en el contenedor: ${yml:-sin salida}"; fi
      local free; free=$(jc "df -BG --output=avail $RAW_MOUNT 2>/dev/null | tail -1 | tr -dc '0-9'" || true)
      if [ -z "$free" ]; then falta "no se pudo leer el disco libre de $RAW_MOUNT"
      elif [ "$free" -ge "$FD_MIN_FREE_GB" ]; then ok "disco libre en la Jetson: ${free} GB (mínimo $FD_MIN_FREE_GB)"
      else falta "disco libre en la Jetson: ${free} GB (mínimo $FD_MIN_FREE_GB; ~100-150 MB por demo)"; fi
      if [ -n "$(jc "timeout 6 ros2 topic echo --once $CAM_TOPIC --field header.frame_id 2>/dev/null | grep -v '^WARNING' | head -1" || true)" ]; then
        info "cámara corriendo ($CAM_TOPIC)"; else info "cámara NO corre todavía (la lanza 'up')"; fi
      local st; st=$(bridge_status)
      if [ -n "$st" ]; then info "puente corriendo: armed=$(kv armed "$st") dry_run=$(kv dry_run "$st") free_drive=$(kv free_drive "$st") free_drive_enabled=$(kv free_drive_enabled "$st")"
      else info "puente NO corre todavía (lo lanza 'up')"; fi
    fi
  fi
  echo "== PC"
  if command -v tmux >/dev/null; then ok "tmux"; else falta "tmux no está instalado"; fi
  if command -v spd-say >/dev/null || command -v espeak >/dev/null; then ok "voz ($(command -v spd-say >/dev/null && echo spd-say || echo espeak))"
  else aviso "sin voz (spd-say/espeak): solo se verán los avisos en la ventana del recolector"; fi
  if command -v paplay >/dev/null || command -v pw-play >/dev/null || command -v aplay >/dev/null; then ok "pitidos (paplay/pw-play/aplay)"
  else aviso "sin reproductor de pitidos (paplay/pw-play/aplay)"; fi
  [ -x "$LAB" ] && ok "lab.sh disponible" || falta "falta $LAB"
  [ -f "$REPO/$FD_SCHEDULE" ] && ok "programa $FD_SCHEDULE ($(($(wc -l <"$REPO/$FD_SCHEDULE") - 1)) entradas)" || falta "falta el programa $FD_SCHEDULE"
  if [ "$crit" = 0 ]; then echo "TODO LO CRÍTICO OK"; else echo "HAY FALTAS CRÍTICAS"; fi
  return "$crit"
}

# ---------------------------------------------------------------------------------------------------------------------
cmd_up() {
  need_jetson
  if [ "$DRY" = 1 ]; then note_dry "rechaza si corre un puente: pgrep -af '$PAT_BRIDGE' en el contenedor"; jc "pgrep -af '$PAT_BRIDGE' || true"
  elif bridge_running; then
    err "ya corre un puente en la Jetson (un solo dueño del puente). Detenerlo antes:"
    echo "  JETSON=$JETSON tools/xarm5/real_trials/lab.sh stack bridge-stop     (o: fd_session.sh down --stack)" >&2
    echo "y volver a 'up': el puente de un ensayo normal se lanza sin free_drive_enabled." >&2
    exit 1
  fi
  if ! has_mount; then compose_hint >&2; exit 1; fi
  echo "== cámara"
  JETSON=$JETSON CONTAINER=$CONTAINER JETSON_REPO=$JETSON_REPO lrun "$LAB" stack camera-start
  echo "== puente (real, DESARMADO, gripper_type:=$FD_GRIPPER_TYPE, free_drive_enabled:=true)"
  JETSON=$JETSON CONTAINER=$CONTAINER JETSON_REPO=$JETSON_REPO \
    BRIDGE_EXTRA_ARGS="gripper_type:=$FD_GRIPPER_TYPE free_drive_enabled:=true" lrun "$LAB" stack bridge-start real
  echo "Listo: puente DESARMADO (este flujo nunca llama a ~/arm). Siguiente: fd_session.sh collect"
}

# ---------------------------------------------------------------------------------------------------------------------
cmd_collect() {
  local ds=${1:-$FD_DATASET}; valid_ds "$ds"
  local sched_local=$REPO/$FD_SCHEDULE
  [ -f "$sched_local" ] || { err "no existe el programa $sched_local"; exit 1; }
  command -v tmux >/dev/null || { err "tmux no está instalado"; exit 1; }
  need_jetson
  if [ "$DRY" != 1 ]; then
    bridge_running || { err "no corre el puente: primero fd_session.sh up"; exit 1; }
    recorder_running && { err "ya corre un recolector en la Jetson (nunca dos; ver 'status'). Cerrarlo con [Q] o 'down'"; exit 1; }
    tmux has-session -t "=$S" 2>/dev/null && { err "ya existe la sesión tmux $S (fd_session.sh down)"; exit 1; }
  else
    jc "pgrep -af '$PAT_BRIDGE' || true"; jc "pgrep -af '$PAT_REC' || true"
  fi
  # Programa de la sesión: se copia una vez a la carpeta del dataset (queda junto a los episodios)
  local rdir=$RAW_MOUNT/$ds sched_remote=$RAW_MOUNT/$ds/schedule.csv sha_local sha_remote
  sha_local=$(sha256sum "$sched_local" | cut -d' ' -f1)
  sha_remote=$(jc "sha256sum $sched_remote 2>/dev/null | cut -d' ' -f1 || true")
  if [ -z "$sha_remote" ]; then
    echo "copiando el programa a la Jetson: $sched_remote"
    if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON docker exec -i $CONTAINER sh -c 'mkdir -p $rdir && cat > $sched_remote && chown 1000:1000 $rdir $sched_remote' < $sched_local"
    else
      ssh $SSHO "$JETSON" "docker exec -i $CONTAINER sh -c 'mkdir -p $rdir && cat > $sched_remote && chown 1000:1000 $rdir $sched_remote'" <"$sched_local"
    fi
  elif [ "$sha_remote" = "$sha_local" ]; then echo "el programa de la Jetson ya es este ($FD_SCHEDULE)"
  elif [ "${FD_FORCE_SCHEDULE:-0}" = 1 ]; then
    echo "AVISO: el programa de la Jetson difiere; se reemplaza (FD_FORCE_SCHEDULE=1)"
    ssh $SSHO "$JETSON" "docker exec -i $CONTAINER sh -c 'cat > $sched_remote && chown 1000:1000 $sched_remote'" <"$sched_local"
  else
    err "el programa de $sched_remote difiere del local $FD_SCHEDULE. Una sesión no cambia de programa a medias (el avance se mide con él)."
    echo "  Si es a propósito: FD_FORCE_SCHEDULE=1 fd_session.sh collect $ds" >&2; exit 1
  fi
  local commit=""
  [ -n "$JETSON_REPO" ] && commit=$(jh "git -C $JETSON_REPO rev-parse HEAD 2>/dev/null" || true)
  [ -n "$JETSON_REPO" ] || echo "AVISO: JETSON_REPO sin definir: el episodio guardará git_commit vacío"
  local logdir=$REPO/experiments/freedrive_sessions/$(date +%F)
  local log=$logdir/recorder_$(date +%H%M%S).log
  local rec="command ssh -t $SSHO $JETSON \"docker exec -it -e VISUOMOTOR_GIT_COMMIT=$commit $CONTAINER /ros_ws/entrypoint.sh ros2 run visuomotor_bringup xarm5_freedrive_recorder.py --ros-args --params-file $REC_PARAMS -p dataset_name:=$ds -p schedule_file:=$sched_remote${FD_RECORDER_ARGS:+ $FD_RECORDER_ARGS}\""
  if [ "$DRY" = 1 ]; then
    note_dry "mkdir -p $logdir"
    note_dry "tmux new-session -d -s $S -n recolector -c $REPO"
    note_dry "tmux send-keys -t =$S:recolector '$rec' Enter"
    note_dry "tmux pipe-pane -o -t =$S:recolector \"cat >> '$log'\""
    note_dry "tmux new-window -d -t =$S -n voz  (ejecuta: $ANNOUNCER '$log')"
    return 0
  fi
  mkdir -p "$logdir"; : >"$log"
  tmux new-session -d -s "$S" -n recolector -c "$REPO" -x 200 -y 50
  tmux pipe-pane -o -t "=$S:recolector" "cat >> '$log'"
  tmux new-window -d -t "=$S" -n voz -c "$REPO"
  tmux send-keys -t "=$S:voz" "'$ANNOUNCER' '$log'" Enter
  tmux send-keys -t "=$S:recolector" "$rec" Enter
  tmux select-window -t "=$S:recolector"
  echo "registro: $log"
  echo "Recolector en tmux (sesión $S): tmux attach -t =$S   (Ctrl-b d lo deja corriendo; Ctrl-b n cambia de ventana)"
  echo "Teclas del recolector: [B] confirmar frenos  [Espacio] empezar/parar  [I] empezar sin HOME3  [S] guardar  [F] forzar  [D] descartar (grabando: cancelar; [C])  [H][H] HOME3  [U][U] deshacer la última guardada  [A] repetir anuncio  [N] saltar  [Q] salir"
}

# ---------------------------------------------------------------------------------------------------------------------
cmd_pull() {
  local ds=${1:-$FD_DATASET}; valid_ds "$ds"
  need_jetson
  local src; src=$(raw_host_dir)
  if [ "$DRY" = 1 ]; then src="<origen del montaje $RAW_MOUNT en el host de la Jetson>"; fi
  if [ -z "$src" ] && [ "$DRY" != 1 ]; then err "no se encontró la carpeta de episodios en la Jetson (montaje $RAW_MOUNT ni JETSON_REPO)"; exit 1; fi
  local dst=$REPO/datasets/raw_freedrive/$ds
  echo "origen  $JETSON:$src/$ds/"; echo "destino $dst/"
  if [ "$DRY" = 1 ]; then
    note_dry "mkdir -p $dst"
    note_dry "rsync -a --ignore-existing --exclude='*.tmp' --exclude='.recorder.lock' -e 'ssh $SSHO' $JETSON:$src/$ds/ $dst/"
    jh "cd '$src/$ds' && cat episode_*.sha256   # se compara con el PC para detectar conflictos"
    jh "ls '$src/$ds'/episode_*.sha256 | wc -l"
    note_dry "(cd $dst && sha256sum -c episode_*.sha256)"
    return 0
  fi
  mkdir -p "$dst"
  jh "test -d '$src/$ds'" || { err "no existe $src/$ds en la Jetson"; exit 1; }
  rsync -a --ignore-existing --exclude='*.tmp' --exclude='.recorder.lock' -e "ssh $SSHO" "$JETSON:$src/$ds/" "$dst/"
  local rc=0
  # Conflictos: un mismo episodio con otro sha256 en la Jetson y en el PC. rsync no sobrescribe: se informa y se sigue.
  local rem loc
  rem=$(jh "cd '$src/$ds' && cat episode_*.sha256 2>/dev/null" | LC_ALL=C sort || true)
  loc=$(cd "$dst" && cat episode_*.sha256 2>/dev/null | LC_ALL=C sort || true)
  local conflicts
  conflicts=$(LC_ALL=C join -j 2 -o 1.1,2.1,0 <(LC_ALL=C sort -k2 <<<"$rem") <(LC_ALL=C sort -k2 <<<"$loc") 2>/dev/null | awk '$1 != $2 {print $3 " (Jetson " substr($1,1,12) " != PC " substr($2,1,12) ")"}' || true)
  if [ -n "$conflicts" ]; then
    echo "CONFLICTO: existen en el PC con otro contenido (NO se sobrescribieron; revisar a mano):"; echo "$conflicts" | sed 's/^/  /'; rc=1
  fi
  echo "== sha256sum -c en el PC"
  if compgen -G "$dst/episode_*.sha256" >/dev/null; then
    local chk bad
    chk=$(cd "$dst" && sha256sum -c episode_*.sha256 2>&1 || true)
    bad=$(grep -v ': OK$' <<<"$chk" || true)
    if [ -n "$bad" ]; then echo "$bad" | head -20; echo "FALLA la verificación de integridad"; rc=1
    else echo "todos los episodios coinciden con su sha256"; fi
  else echo "AVISO: el PC no tiene episodios (.sha256) en $dst"; fi
  local nj np
  nj=$(jh "ls '$src/$ds'/episode_*.sha256 2>/dev/null | wc -l" || echo 0); np=$(ls "$dst"/episode_*.sha256 2>/dev/null | wc -l || true)
  echo "episodios: Jetson $nj, PC $np"
  [ "${nj:-0}" -le "$np" ] || { echo "FALTAN episodios en el PC (Jetson $nj > PC $np)"; rc=1; }
  if [ "$rc" = 0 ]; then
    echo "Pull verificado. La copia de la Jetson es un búfer: se limpia a mano (este script nunca borra nada allí)."
    echo "Crudo maestro: $dst (no se altera; respaldarlo como los otros crudos)."
  fi
  return "$rc"
}

# ---------------------------------------------------------------------------------------------------------------------
cmd_build() {
  local ds=${1:-$FD_DATASET}; valid_ds "$ds"
  local args=("$ds"); [ -n "${2:-}" ] && args+=("$2")
  export FD_ROBOT_TIME_OFFSET_S=${FD_ROBOT_TIME_OFFSET_S:-0.0} FD_WITH_DEPTH=${FD_WITH_DEPTH:-0}
  [ -n "${FD_MIN_DONE_FRAMES:-}" ] && export FD_MIN_DONE_FRAMES
  [ -n "${FD_REFERENCE:-}" ] && export FD_REFERENCE
  [ -n "${FD_EXTRA_ARGS:-}" ] && export FD_EXTRA_ARGS
  echo "armado: ${args[*]} (FD_ROBOT_TIME_OFFSET_S=$FD_ROBOT_TIME_OFFSET_S FD_WITH_DEPTH=$FD_WITH_DEPTH)"
  lrun "$HERE/make_freedrive_training_set.sh" "${args[@]}"
}

# ---------------------------------------------------------------------------------------------------------------------
cmd_status() {
  need_jetson
  echo "== puente"
  local st; st=$(bridge_status)
  if [ "$DRY" = 1 ]; then :
  elif [ -z "$st" ]; then echo "sin ~/status del puente (no corre o no hay red)"
  else
    echo "armed=$(kv armed "$st") dry_run=$(kv dry_run "$st") free_drive=$(kv free_drive "$st") mode=$(kv mode "$st") state=$(kv state "$st") err=$(kv err "$st") free_drive_exit_reason=$(kv free_drive_exit_reason "$st")"
    echo "free_drive_enabled=$(kv free_drive_enabled "$st") payload_measured=$(kv payload_measured "$st") free_drive_age_s=$(kv free_drive_age_s "$st")"
  fi
  echo "== recolector (~/state)"
  local rs; rs=$(jc "timeout 6 ros2 topic echo --once $REC_NODE/state --field data 2>/dev/null | head -1" || true)
  [ "$DRY" = 1 ] || echo "${rs:-sin ~/state (el recolector no corre)}"
  echo "== episodios y disco ($FD_DATASET)"
  local nj np
  nj=$(jc "ls $RAW_MOUNT/$FD_DATASET/episode_*.sha256 2>/dev/null | wc -l; df -BG --output=avail $RAW_MOUNT 2>/dev/null | tail -1" || true)
  [ "$DRY" = 1 ] || echo "Jetson: $(sed -n 1p <<<"$nj") episodios; disco libre $(sed -n 2p <<<"$nj" | tr -d ' ')"
  np=$(ls "$REPO/datasets/raw_freedrive/$FD_DATASET"/episode_*.sha256 2>/dev/null | wc -l || true)
  echo "PC:     ${np:-0} episodios en datasets/raw_freedrive/$FD_DATASET"
  df -h --output=avail "$REPO" | tail -1 | sed 's/^ */PC: disco libre /'
  tmux has-session -t "=$S" 2>/dev/null && echo "tmux: sesión $S activa" || echo "tmux: sin sesión $S"
}

# ---------------------------------------------------------------------------------------------------------------------
# Sin preguntas: es una emergencia. Orden: el servicio del puente; si falla, el driver directo; confirmar el modo 0.
cmd_emergency_exit() {
  printf '\a'; echo "!!! SUJETA EL BRAZO !!! (al salir del modo manual los frenos lo bloquean; si estaba por caer, que no te agarre)"
  if [ "$DRY" = 1 ]; then note_dry "local: $ANNOUNCER --beep error; spd-say -l es 'Sujeta el brazo'"
  else
    "$ANNOUNCER" --beep error >/dev/null 2>&1 &
    if command -v spd-say >/dev/null; then spd-say -l es "Sujeta el brazo" 2>/dev/null || true; fi
  fi
  echo "1) $BRIDGE_NS/free_drive_off (espera hasta 8 s)"
  local out ok=0
  out=$(jc "timeout 8 ros2 service call $BRIDGE_NS/free_drive_off std_srvs/srv/Trigger '{}' 2>&1 | tail -3" || true)
  echo "$out" | sed 's/^/   /'
  grep -q "success=True" <<<"$out" && ok=1
  if [ "$ok" = 0 ]; then
    echo "2) el puente no respondió o falló: set_mode(0) + set_state(0) directo al driver (/xarm/set_mode, /xarm/set_state: xarm_msgs/srv/SetInt16)"
    jc "timeout 8 ros2 service call /xarm/set_mode xarm_msgs/srv/SetInt16 '{data: 0}' 2>&1 | tail -2; timeout 8 ros2 service call /xarm/set_state xarm_msgs/srv/SetInt16 '{data: 0}' 2>&1 | tail -2" | sed 's/^/   /' || true
  fi
  echo "3) confirmando el modo en /xarm/robot_states"
  local mode
  mode=$(jc "timeout 6 ros2 topic echo --once /xarm/robot_states --field mode 2>/dev/null | head -1 | tr -dc '0-9'" || true)
  if [ "$DRY" = 1 ]; then return 0; fi
  if [ "$mode" = "0" ]; then echo "OK: el controlador está en modo 0 (posición); el brazo queda bloqueado."; return 0; fi
  if [ "$mode" = "2" ]; then
    echo "SIGUE EN MODO 2 (manual): usar la parada de emergencia, o en UFACTORY Studio apagar 'Manual Mode' (la interfaz web del controlador)." >&2
    return 1
  fi
  echo "No se pudo leer el modo (leído: '${mode:-nada}'). Si el brazo sigue suelto: parada de emergencia o 'Manual Mode' apagado en UFACTORY Studio." >&2
  return 1
}

# ---------------------------------------------------------------------------------------------------------------------
cmd_down() {
  local stack=0
  case "${1:-}" in "") ;; --stack) stack=1 ;; *) usage; exit 2 ;; esac
  need_jetson
  # Rechaza si el brazo está en modo manual (por el puente o por el controlador): soltarlo así lo dejaría sin dueño
  local st fd mode
  st=$(bridge_status); fd=$(kv free_drive "$st")
  mode=$(jc "timeout 6 ros2 topic echo --once /xarm/robot_states --field mode 2>/dev/null | head -1 | tr -dc '0-9'" || true)
  if [ "$DRY" != 1 ]; then
    if [ "$fd" = "True" ] || [ "$mode" = "2" ]; then
      err "el brazo está en modo manual (free_drive=${fd:-?}, mode=${mode:-?}): terminar la demo o usar emergency-exit; down no toca eso."; exit 1
    fi
    [ -z "$st" ] && [ -z "$mode" ] && echo "AVISO: sin estado del puente ni del controlador: no se pudo comprobar que el brazo esté fuera del modo manual"
  fi
  if [ "$DRY" = 1 ]; then
    note_dry "tmux send-keys -t =$S:recolector q   (espera hasta 15 s a que termine; luego cierra la ventana)"
    note_dry "tmux kill-window recolector y voz; tmux kill-session -t =$S"
  elif tmux has-session -t "=$S" 2>/dev/null; then
    if tmux list-windows -t "=$S" -F '#W' | grep -qx recolector; then
      tmux send-keys -t "=$S:recolector" q
      for _ in $(seq 1 30); do recorder_running || break; sleep 0.5; done
      recorder_running && echo "AVISO: el recolector sigue corriendo tras 15 s; se cierra la ventana (Ctrl-C)" && tmux send-keys -t "=$S:recolector" C-c && sleep 2
      tmux kill-window -t "=$S:recolector" 2>/dev/null || true
    fi
    tmux list-windows -t "=$S" -F '#W' 2>/dev/null | grep -qx voz && { tmux send-keys -t "=$S:voz" C-c; sleep 1; tmux kill-window -t "=$S:voz" 2>/dev/null || true; }
    tmux kill-session -t "=$S" 2>/dev/null || true
  else echo "no hay sesión tmux $S"; fi
  if [ "$stack" = 1 ]; then
    JETSON=$JETSON CONTAINER=$CONTAINER JETSON_REPO=$JETSON_REPO lrun "$LAB" stack bridge-stop
    JETSON=$JETSON CONTAINER=$CONTAINER JETSON_REPO=$JETSON_REPO lrun "$LAB" stack camera-stop
  else echo "Cámara y puente siguen corriendo (down --stack los detiene)."; fi
}

case "${1:-}" in
  check) cmd_check ;;
  up) cmd_up ;;
  collect) shift; cmd_collect "$@" ;;
  pull) shift; cmd_pull "$@" ;;
  build) shift; cmd_build "$@" ;;
  status) cmd_status ;;
  emergency-exit) cmd_emergency_exit ;;
  down) shift; cmd_down "$@" ;;
  -h|--help|help|"") usage; [ -n "${1:-}" ] || exit 2 ;;
  *) usage; exit 2 ;;
esac
