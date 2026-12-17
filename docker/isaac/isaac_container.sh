#!/usr/bin/env bash
# ==============================================================================
# isaac_container.sh — Replica del contenedor de Isaac Sim 6.0 en otra máquina
# ==============================================================================
# Crea (o inventaría) el contenedor `isaac-sim-6.0-wayland` que usa
# tools/sim/run_headless_system.sh, con pantalla X11, Wayland (vía XWayland)
# o solo headless. La creación pasa por Dockerfile + compose.yaml (esta carpeta).
# Funciona con Docker rootful y rootless (se detecta solo):
#   - rootful: cachés con dueño 1234:1234.
#   - rootless: cachés con dueño 1234:0 y directorios 2775 (el UID 1234 se ve
#     como subuid en el host y el GID 0 es el grupo del usuario).
# En GUI usa siempre X11 por cookie (compose.x11-cookie.yaml), sin xhost +local:.
# Nunca borra ni reemplaza contenedores existentes.
# Documentación: docker/isaac/README.md y docker/isaac/README_DOCKER_ROOTLESS.md
# ==============================================================================
set -euo pipefail

ISAAC_NAME="${ISAAC_NAME:-isaac-sim-6.0-wayland}"
ISAAC_IMAGE="${ISAAC_IMAGE:-nvcr.io/nvidia/isaac-sim:6.0.0}"
ISAAC_DIGEST="${ISAAC_DIGEST:-sha256:68735a60b6c15c85e0dd0098570c6d2cc79e928f2d068ce2790aa43284ac165d}"
ISAAC_CACHE_ROOT="${ISAAC_CACHE_ROOT:-$HOME/docker/isaac-sim}"
ROBO_IMITATE_DIR="${ROBO_IMITATE_DIR:-$HOME/Documents/gits/robo_imitate}"
ISAAC_HUSKY_DIR="${ISAAC_HUSKY_DIR:-$HOME/docker/isaac-sim/assets/husky_standalone_5}"
ISAAC_SHM="${ISAAC_SHM:-16gb}"
ISAAC_BASE_IMAGE="${ISAAC_BASE_IMAGE:-$ISAAC_IMAGE@$ISAAC_DIGEST}"
ISAAC_UID="${ISAAC_UID:-1234}"
MIN_DRIVER_VERSION="${MIN_DRIVER_VERSION:-570.169}"
MIN_FREE_GB="${MIN_FREE_GB:-30}"
ISAAC_HOSTNAME="${ISAAC_HOSTNAME:-$(hostname 2>/dev/null || echo localhost)}"
ISAAC_X11_DIR="${ISAAC_X11_DIR:-$ISAAC_CACHE_ROOT/x11}"
ISAAC_XAUTH_COPY="${ISAAC_XAUTH_COPY:-$ISAAC_X11_DIR/xauthority}"
ISAAC_XAUTH_SOURCE="${ISAAC_XAUTH_SOURCE:-${XAUTHORITY:-$HOME/.Xauthority}}"

SELF="docker/isaac/isaac_container.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="$HERE/compose.yaml"
X11_COOKIE_OVERRIDE="$HERE/compose.x11-cookie.yaml"
N_ERR=0
IS_ROOTLESS=""

ok()    { echo "[OK]     $*"; }
warn()  { echo "[AVISO]  $*"; }
err()   { echo "[ERROR]  $*"; N_ERR=$((N_ERR + 1)); }

usage() {
    cat <<EOF
Uso: $SELF <subcomando> [opciones]

Subcomandos:
  check                      Comprueba requisitos (solo lectura). Sale != 0 si hay ERROR.
  pull                       docker pull de la imagen por digest fijo y la etiqueta.
  save ARCHIVO               Exporta la imagen (zstd si existe, si no gzip).
  load ARCHIVO               Importa la imagen desde un archivo de save (.zst/.gz/.tar).
  prepare                    Crea las carpetas de caché del host con dueño correcto
                             (rootful: UID $ISAAC_UID; rootless: ${ISAAC_UID}:0 y directorios 2775).
  build                      Construye la imagen visuomotor/isaac-sim:6.0.0 (Dockerfile).
  create [--display auto|x11|wayland|headless] [--name N] [--dry-run]
                             prepare + cookie X11 (si GUI) + build + compose up.
                             Rechaza si el nombre existe. No usa xhost +local:.
  refresh-x11                Copia/actualiza la cookie X11 para el contenedor GUI.
  shell [--name N]           Inicia el contenedor si hace falta y abre bash.
  inventory [NOMBRE]         Resume imagen, montajes y capa escribible (solo lectura).

Variables (valor por defecto):
  ISAAC_NAME=$ISAAC_NAME
  ISAAC_IMAGE=$ISAAC_IMAGE
  ISAAC_DIGEST=$ISAAC_DIGEST
  ISAAC_CACHE_ROOT=$ISAAC_CACHE_ROOT
  ROBO_IMITATE_DIR=$ROBO_IMITATE_DIR
  ISAAC_HUSKY_DIR=$ISAAC_HUSKY_DIR
  ISAAC_SHM=$ISAAC_SHM   ISAAC_UID=$ISAAC_UID
  ISAAC_BASE_IMAGE=$ISAAC_BASE_IMAGE
  ISAAC_HOSTNAME=$ISAAC_HOSTNAME
  ISAAC_XAUTH_SOURCE=$ISAAC_XAUTH_SOURCE
  ISAAC_XAUTH_COPY=$ISAAC_XAUTH_COPY
EOF
}

need_docker() {
    command -v docker >/dev/null 2>&1 || { echo "[ERROR]  docker no está instalado" >&2; exit 1; }
}

is_rootless() {
    if [[ -z "$IS_ROOTLESS" ]]; then
        if docker info --format '{{.SecurityOptions}}' 2>/dev/null | grep -q 'name=rootless'; then
            IS_ROOTLESS=1
        else
            IS_ROOTLESS=0
        fi
    fi
    [[ "$IS_ROOTLESS" == 1 ]]
}

# Exporta las variables que lee compose.yaml y compose.x11-cookie.yaml.
export_compose_env() {
    export ISAAC_NAME ISAAC_CACHE_ROOT ROBO_IMITATE_DIR ISAAC_HUSKY_DIR ISAAC_SHM ISAAC_BASE_IMAGE
    export ISAAC_HOSTNAME ISAAC_XAUTH_COPY
}

container_exists() { docker container inspect "$1" >/dev/null 2>&1; }

detect_display() {
    if [[ -n "${WAYLAND_DISPLAY:-}" && -n "${DISPLAY:-}" ]]; then echo wayland
    elif [[ -n "${DISPLAY:-}" ]]; then echo x11
    else echo headless; fi
}

# Crea o refresca la copia de la cookie X11 que monta isaac-gui.
# Escribe desde un contenedor desechable con `>` (truncado) para conservar el
# inodo: si el contenedor GUI ya existe y Chrome Remote Desktop cambia la cookie,
# el bind mount ve el contenido nuevo sin recrear el contenedor.
refresh_x11_cookie() {
    local src="$ISAAC_XAUTH_SOURCE"
    local dst="$ISAAC_XAUTH_COPY"
    local dir base owner
    [[ -r "$src" ]] || {
        echo "[ERROR]  no se puede leer la cookie X11: $src (exportar XAUTHORITY o ISAAC_XAUTH_SOURCE)" >&2
        return 1
    }
    docker image inspect "$ISAAC_IMAGE" >/dev/null 2>&1 || {
        echo "[ERROR]  imagen ausente: $ISAAC_IMAGE (usar '$SELF pull' o '$SELF load ARCHIVO')" >&2
        return 1
    }
    dir="$(dirname "$dst")"
    base="$(basename "$dst")"
    mkdir -p "$dir"
    if is_rootless; then owner="$ISAAC_UID:0"; else owner="$ISAAC_UID:$ISAAC_UID"; fi
    docker run --rm -u 0 --entrypoint bash \
        -e DST_NAME="$base" -e OWNER="$owner" \
        -v "$dir:/c" -v "$src:/xauthority-src:ro" \
        "$ISAAC_IMAGE" -lc \
        'cat /xauthority-src > "/c/$DST_NAME" && chown "$OWNER" "/c/$DST_NAME" && chmod 640 "/c/$DST_NAME"'
    ok "cookie X11 lista en $dst (hostname del contenedor: $ISAAC_HOSTNAME)"
}

verify_digest() {
    local digests
    digests="$(docker image inspect "$ISAAC_IMAGE" --format '{{range .RepoDigests}}{{println .}}{{end}}' 2>/dev/null || true)"
    if [[ -z "$digests" ]]; then
        warn "la imagen no tiene RepoDigest (¿cargada con 'docker load'? el digest no se conserva en todos los casos)"
    elif grep -q "@$ISAAC_DIGEST\$" <<<"$digests"; then
        ok "digest de la imagen coincide: $ISAAC_DIGEST"
    else
        warn "digest distinto: local $(sed -n 's/.*@//p' <<<"$digests" | paste -sd, -), esperado $ISAAC_DIGEST."
        warn "NVIDIA pudo re-publicar el tag. Para la versión exacta: docker pull nvcr.io/nvidia/isaac-sim@$ISAAC_DIGEST && docker tag nvcr.io/nvidia/isaac-sim@$ISAAC_DIGEST $ISAAC_IMAGE"
    fi
}

cmd_check() {
    need_docker
    ok "docker presente: $(docker --version 2>/dev/null)"
    if docker compose version >/dev/null 2>&1; then
        ok "docker compose presente: $(docker compose version --short 2>/dev/null)"
    else
        err "falta el plugin 'docker compose' (docker-compose-plugin)"
    fi
    local info
    if ! info="$(docker info 2>/dev/null)"; then
        err "docker no responde (¿daemon detenido o sin permisos? prueba 'docker info')"
        return 1
    fi
    if is_rootless; then
        ok "Docker rootless detectado (contexto: $(docker context show 2>/dev/null || echo '?'); data-root: $(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo '?'))"
    else
        ok "Docker rootful detectado (data-root: $(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo '?'))"
    fi
    # GPU en Docker
    if grep -qi 'nvidia' <<<"$info" || command -v nvidia-ctk >/dev/null 2>&1; then
        ok "soporte GPU para Docker detectado (runtime nvidia / nvidia-ctk)"
    else
        err "sin soporte GPU en Docker: instalar nvidia-container-toolkit y configurar el runtime"
    fi
    # Driver
    if command -v nvidia-smi >/dev/null 2>&1; then
        local drv gpu
        drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ')"
        gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1)"
        if [[ -z "$drv" ]]; then
            err "nvidia-smi no devolvió el driver"
        elif [[ "$(printf '%s\n%s\n' "$MIN_DRIVER_VERSION" "$drv" | sort -V | head -n1)" == "$MIN_DRIVER_VERSION" ]]; then
            ok "driver NVIDIA $drv (>= $MIN_DRIVER_VERSION) en $gpu"
        else
            err "driver NVIDIA $drv < mínimo $MIN_DRIVER_VERSION requerido por la imagen"
        fi
    else
        err "nvidia-smi no encontrado: sin driver NVIDIA"
    fi
    # Espacio en disco
    local root free_gb
    root="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)"
    if [[ -n "$root" && -d "$root" ]] || [[ -n "$root" ]]; then
        free_gb="$(df -P --block-size=1G "$root" 2>/dev/null | awk 'NR==2{print $4}' || true)"
        if [[ -z "$free_gb" ]]; then
            warn "no se pudo medir el espacio libre en $root (¿sin permiso de lectura?)"
        elif docker image inspect "$ISAAC_IMAGE" >/dev/null 2>&1; then
            ok "espacio libre en $root: ${free_gb} GB (la imagen ya está)"
        elif (( free_gb < MIN_FREE_GB )); then
            warn "espacio libre en $root: ${free_gb} GB < ${MIN_FREE_GB} GB y la imagen (~21 GB comprimida; ~32 GB local en Docker 29) no está"
        else
            ok "espacio libre en $root: ${free_gb} GB"
        fi
    fi
    # Imagen
    if docker image inspect "$ISAAC_IMAGE" >/dev/null 2>&1; then
        ok "imagen presente: $ISAAC_IMAGE"
        verify_digest
    else
        warn "imagen ausente: $ISAAC_IMAGE (usar '$SELF pull' o '$SELF load ARCHIVO')"
    fi
    # robo_imitate
    if [[ -d "$ROBO_IMITATE_DIR" ]]; then
        ok "ROBO_IMITATE_DIR existe: $ROBO_IMITATE_DIR"
        local f
        for f in xarm_bringup/isaac/headless_autorun.py xarm_bringup/isaac/run_headless_stage.py \
                 xarm_bringup/isaac/new_world_3.usda xarm_bringup/isaac/lite6_cam.usd xarm_bringup/isaac/others; do
            if [[ -e "$ROBO_IMITATE_DIR/$f" ]]; then
                ok "$f presente"
            else
                err "falta $ROBO_IMITATE_DIR/$f. La carpeta xarm_bringup/isaac/ no está en GitHub: copiarla con croc desde la máquina de origen (README, paso 2)"
            fi
        done
        f=xarm_bringup/isaac/others/backgrounds/grasslands_sunset_4k.exr
        if [[ -f "$ROBO_IMITATE_DIR/$f" ]]; then
            ok "$f presente"
        else
            warn "falta $f (fondo de la escena, excluido por *.exr del .gitignore): la escena carga sin ese cielo y las imágenes simuladas cambian"
        fi
    else
        err "ROBO_IMITATE_DIR no existe: $ROBO_IMITATE_DIR (clonar robo_imitate o fijar la variable)"
    fi
    # Pantalla
    local m
    m="$(detect_display)"
    case "$m" in
        wayland) ok "pantalla detectada: Wayland con XWayland (DISPLAY=$DISPLAY, WAYLAND_DISPLAY=$WAYLAND_DISPLAY) -> --display wayland" ;;
        x11)     ok "pantalla detectada: X11 (DISPLAY=$DISPLAY) -> --display x11" ;;
        *)       ok "sin pantalla (DISPLAY vacío) -> --display headless" ;;
    esac
    [[ "$m" != headless && ! -d /tmp/.X11-unix ]] && warn "no existe /tmp/.X11-unix"
    if [[ "$m" != headless ]]; then
        if [[ -r "$ISAAC_XAUTH_SOURCE" ]]; then
            ok "cookie X11 legible: $ISAAC_XAUTH_SOURCE (hostname del contenedor: $ISAAC_HOSTNAME)"
        else
            warn "cookie X11 no legible: $ISAAC_XAUTH_SOURCE (exportar XAUTHORITY o ISAAC_XAUTH_SOURCE para GUI)"
        fi
        if [[ -x "$ISAAC_XAUTH_SOURCE" ]]; then
            warn "ISAAC_XAUTH_SOURCE apunta a un ejecutable; usar el archivo de cookie (~/.Xauthority)"
        fi
        if command -v xauth >/dev/null 2>&1; then
            if xauth -f "$ISAAC_XAUTH_SOURCE" list "$DISPLAY" 2>/dev/null | grep -q .; then
                ok "xauth contiene entrada para $DISPLAY"
            else
                warn "xauth no muestra entrada para $DISPLAY en $ISAAC_XAUTH_SOURCE (revisar XAUTHORITY/hostname)"
            fi
        fi
    fi
    # Contenedor
    if container_exists "$ISAAC_NAME"; then
        warn "ya existe un contenedor llamado $ISAAC_NAME ('create' lo rechazará; usar --name otro)"
    else
        ok "no existe un contenedor llamado $ISAAC_NAME"
    fi
    (( N_ERR == 0 )) || { echo "check: $N_ERR error(es)"; return 1; }
    echo "check: sin errores"
}

cmd_pull() {
    need_docker
    local ref="$ISAAC_IMAGE@$ISAAC_DIGEST"
    docker pull "$ref"
    docker tag "$ref" "$ISAAC_IMAGE"
    ok "imagen $ISAAC_IMAGE fijada al digest $ISAAC_DIGEST"
    verify_digest
}

cmd_save() {
    need_docker
    local out="${1:-}"
    [[ -n "$out" ]] || { echo "Uso: $SELF save ARCHIVO" >&2; exit 1; }
    docker image inspect "$ISAAC_IMAGE" >/dev/null 2>&1 || { echo "[ERROR]  imagen ausente: $ISAAC_IMAGE" >&2; exit 1; }
    if command -v zstd >/dev/null 2>&1; then
        [[ "$out" == *.zst ]] || out="$out.tar.zst"
        echo "Guardando en $out (zstd)..."
        docker save "$ISAAC_IMAGE" | zstd -T0 > "$out"
    else
        [[ "$out" == *.gz ]] || out="$out.tar.gz"
        echo "Guardando en $out (gzip; zstd no está instalado)..."
        docker save "$ISAAC_IMAGE" | gzip > "$out"
    fi
    echo "Listo: $out ($(du -h "$out" | cut -f1)). Digest de origen: $ISAAC_DIGEST"
}

cmd_load() {
    need_docker
    local in="${1:-}"
    [[ -f "$in" ]] || { echo "Uso: $SELF load ARCHIVO (no existe: $in)" >&2; exit 1; }
    case "$in" in
        *.zst)    zstd -dc "$in" | docker load ;;
        *.gz|*.tgz) gzip -dc "$in" | docker load ;;
        *)        docker load -i "$in" ;;
    esac
    verify_digest
}

cmd_prepare() {
    need_docker
    local d
    for d in cache/kit cache/main cache/computecache logs config data pkg x11; do
        mkdir -p "$ISAAC_CACHE_ROOT/$d"
    done
    if is_rootless; then
        docker image inspect "$ISAAC_IMAGE" >/dev/null 2>&1 || {
            echo "[ERROR]  imagen ausente: $ISAAC_IMAGE (necesaria para ajustar permisos en rootless)" >&2
            return 1
        }
        # En rootless, dentro del contenedor la imagen ve 1234:0 (UID 1234 del
        # contenedor -> subuid del host; GID 0 -> grupo del usuario del host).
        # Se comprueba dentro del espacio de nombres del contenedor: en el host
        # `stat` daría 166769:1001 y la comparación con 1234 fallaría siempre.
        local need_fix
        need_fix="$(docker run --rm -u 0 --entrypoint bash \
            -v "$ISAAC_CACHE_ROOT:/c" "$ISAAC_IMAGE" -lc "
                if find /c -maxdepth 2 \\( ! -user $ISAAC_UID -o ! -group 0 \\) -print -quit 2>/dev/null | grep -q .; then
                    echo 1; exit 0
                fi
                if find /c -maxdepth 2 -type d ! -perm -2775 -print -quit 2>/dev/null | grep -q .; then
                    echo 1; exit 0
                fi
                echo 0
            " 2>/dev/null || echo 1)"
        if [[ "$need_fix" != "0" ]]; then
            echo "[AVISO]  $ISAAC_CACHE_ROOT: en rootless se ajusta con un contenedor desechable a dueño $ISAAC_UID:0 y directorios 2775 (el UID $ISAAC_UID se ve como subuid en el host; el GID 0 es el grupo del usuario)"
            docker run --rm -u 0 --entrypoint bash \
                -v "$ISAAC_CACHE_ROOT:/c" "$ISAAC_IMAGE" -lc \
                "chown -R $ISAAC_UID:0 /c && find /c -type d -exec chmod 2775 {} +"
        fi
        ok "carpetas listas en $ISAAC_CACHE_ROOT (rootless: dueño $ISAAC_UID:0, directorios 2775)"
    else
        local owner
        owner="$(stat -c %u "$ISAAC_CACHE_ROOT" 2>/dev/null || echo -1)"
        if [[ "$owner" != "$ISAAC_UID" ]]; then
            echo "[AVISO]  $ISAAC_CACHE_ROOT no es del UID $ISAAC_UID: se cambiará el dueño con un contenedor desechable de la misma imagen (la imagen no se modifica)"
            docker image inspect "$ISAAC_IMAGE" >/dev/null 2>&1 || {
                echo "[ERROR]  imagen ausente: $ISAAC_IMAGE (necesaria para ajustar permisos)" >&2
                return 1
            }
            docker run --rm -u 0 --entrypoint chown -v "$ISAAC_CACHE_ROOT:/c" "$ISAAC_IMAGE" -R "$ISAAC_UID:$ISAAC_UID" /c
        fi
        ok "carpetas listas en $ISAAC_CACHE_ROOT (rootful: dueño $ISAAC_UID:$ISAAC_UID)"
    fi
}

cmd_build() {
    need_docker
    (( $# == 0 )) || { echo "[ERROR]  build no acepta opciones: $*" >&2; exit 1; }
    export_compose_env
    docker compose -f "$COMPOSE_FILE" build isaac-headless
}

cmd_create() {
    need_docker
    local mode=auto dry=0
    while (( $# )); do
        case "$1" in
            --display) mode="${2:-}"; shift 2 ;;
            --name)    ISAAC_NAME="${2:-}"; shift 2 ;;
            --dry-run) dry=1; shift ;;
            *) echo "[ERROR]  opción desconocida: $1" >&2; exit 1 ;;
        esac
    done
    [[ "$mode" == auto ]] && mode="$(detect_display)"
    local profile service
    case "$mode" in
        x11)
            [[ -n "${DISPLAY:-}" ]] || { echo "[ERROR]  --display x11 exige DISPLAY definido" >&2; exit 1; }
            profile=gui; service=isaac-gui ;;
        wayland)
            [[ -n "${DISPLAY:-}" ]] || { echo "[ERROR]  --display wayland exige DISPLAY (XWayland): Isaac Sim (Kit) no habla Wayland nativo y corre sobre XWayland" >&2; exit 1; }
            profile=gui; service=isaac-gui ;;
        headless) profile=headless; service=isaac-headless ;;
        *) echo "[ERROR]  --display debe ser auto|x11|wayland|headless (recibido: $mode)" >&2; exit 1 ;;
    esac
    export_compose_env
    local name="$ISAAC_NAME" tag="visuomotor/isaac-sim:6.0.0"
    local docker_mode="rootful"
    is_rootless && docker_mode="rootless"
    local compose_gui=(-f "$COMPOSE_FILE")
    if [[ "$profile" == gui ]]; then
        compose_gui+=(-f "$X11_COOKIE_OVERRIDE")
    fi

    local exists=0 other="" other_name=""
    local project="${COMPOSE_PROJECT_NAME:-isaac-sim-6}"
    container_exists "$name" && exists=1
    if (( ! exists )); then
        # Por defecto el proyecto compose se llama isaac-sim-6. Con --no-recreate,
        # si ya existe otro contenedor del mismo proyecto/servicio, compose lo
        # reutiliza aunque ISAAC_NAME sea otro; se avisa en vez de crear nada.
        other="$(docker ps -aq \
            --filter "label=com.docker.compose.project=$project" \
            --filter "label=com.docker.compose.service=$service" 2>/dev/null | head -n1 || true)"
        if [[ -n "$other" ]]; then
            other_name="$(docker inspect -f '{{.Name}}' "$other" 2>/dev/null | sed 's#^/##' || true)"
        fi
    fi

    if (( dry )); then
        echo "== create --dry-run (pantalla: $mode, contenedor: $name, Docker: $docker_mode) =="
        (( exists )) && warn "ya existe un contenedor llamado $name: el create real lo rechazaría"
        [[ -n "$other_name" && "$other_name" != "$name" ]] && warn "el proyecto compose $project ya usa el nombre $other_name para $service: usar ISAAC_NAME=$other_name o retirar el anterior"
        docker image inspect "$ISAAC_IMAGE" >/dev/null 2>&1 || warn "la imagen $ISAAC_IMAGE no está local (usar pull o load antes)"
        echo "Pasos:"
        echo "  1. prepare: mkdir -p cache/{kit,main,computecache} logs config data pkg x11 bajo $ISAAC_CACHE_ROOT;"
        if [[ "$docker_mode" == rootless ]]; then
            echo "     rootless: contenedor desechable con chown -R $ISAAC_UID:0 y find -type d -exec chmod 2775 (en el host el dueño se ve como subuid:grupo del usuario)"
        else
            echo "     rootful: si no es del UID $ISAAC_UID: docker run --rm -u 0 --entrypoint chown -v \"$ISAAC_CACHE_ROOT:/c\" $ISAAC_IMAGE -R $ISAAC_UID:$ISAAC_UID /c"
        fi
        if [[ "$profile" == gui ]]; then
            echo "  2. cookie X11: copia $ISAAC_XAUTH_SOURCE -> $ISAAC_XAUTH_COPY (dueño $ISAAC_UID:0 en rootless o $ISAAC_UID:$ISAAC_UID en rootful, modo 640)"
            echo "     hostname del contenedor: $ISAAC_HOSTNAME (debe coincidir con la entrada de 'xauth list')"
        fi
        echo "  3. build: docker compose -f $COMPOSE_FILE build isaac-headless   (imagen $tag)"
        if [[ "$profile" == gui ]]; then
            echo "  4. docker compose -f $COMPOSE_FILE -f $X11_COOKIE_OVERRIDE --profile $profile up -d --no-recreate $service"
        else
            echo "  4. docker compose -f $COMPOSE_FILE --profile $profile up -d --no-recreate $service"
        fi
        echo "Configuración resuelta por compose:"
        docker compose "${compose_gui[@]}" --profile "$profile" config "$service"
        return 0
    fi

    if (( exists )); then
        echo "[ERROR]  ya existe un contenedor llamado $name; este script nunca borra ni reemplaza. Usar --name otro (y ISAAC_CONTAINER=otro para run_headless_system.sh)" >&2
        exit 1
    fi
    if [[ -n "$other_name" && "$other_name" != "$name" ]]; then
        echo "[ERROR]  el proyecto compose $project ya tiene el contenedor $other_name para $service; usar ISAAC_NAME=$other_name o retirar el anterior (este script nunca borra ni reemplaza)" >&2
        exit 1
    fi
    docker image inspect "$ISAAC_IMAGE" >/dev/null 2>&1 || { echo "[ERROR]  imagen ausente: $ISAAC_IMAGE (usar pull o load)" >&2; exit 1; }

    cmd_prepare
    if [[ "$profile" == gui ]]; then
        refresh_x11_cookie
    fi
    docker compose -f "$COMPOSE_FILE" build isaac-headless
    docker compose "${compose_gui[@]}" --profile "$profile" up -d --no-recreate "$service"

    echo "[OK]     contenedor $name creado e iniciado (pantalla: $mode, Docker: $docker_mode)"
    echo "Siguientes pasos:"
    if [[ "$mode" != headless ]]; then
        echo "  GUI:       docker exec -it $name ./runapp.sh   (X11 por cookie; no usar xhost +local:)"
        echo "             Si se reinicia la sesión X11 (p. ej. Chrome Remote Desktop): $SELF refresh-x11"
    fi
    echo "  Headless:  docker exec -it $name ./runheadless.sh"
    echo "             ISAAC_CONTAINER=$name tools/sim/run_headless_system.sh sim-only"
    if [[ "$docker_mode" == rootless ]]; then
        echo "  Rootless:  el contenedor no comparte DDS/multicast con el daemon rootful; ver README_DOCKER_ROOTLESS.md"
    fi
}

cmd_refresh_x11() {
    need_docker
    (( $# == 0 )) || { echo "[ERROR]  refresh-x11 no acepta opciones: $*" >&2; exit 1; }
    refresh_x11_cookie
}

cmd_shell() {
    need_docker
    local name="$ISAAC_NAME"
    while (( $# )); do
        case "$1" in
            --name) name="${2:-}"; shift 2 ;;
            *) echo "[ERROR]  opción desconocida: $1" >&2; exit 1 ;;
        esac
    done
    container_exists "$name" || { echo "[ERROR]  no existe el contenedor $name" >&2; exit 1; }
    [[ "$(docker inspect -f '{{.State.Running}}' "$name")" == true ]] || docker start "$name" >/dev/null
    exec docker exec -it "$name" bash
}

cmd_inventory() {
    need_docker
    local name="${1:-$ISAAC_NAME}"
    container_exists "$name" || { echo "[ERROR]  no existe el contenedor $name" >&2; exit 1; }
    TMPD="$(mktemp -d)"
    trap 'rm -rf "${TMPD:-}"' EXIT
    local tmp="$TMPD"

    echo "== Contenedor $name =="
    docker inspect "$name" --format \
'Id:          {{printf "%.12s" .Id}}
Imagen:      {{.Config.Image}}  ({{.Image}})
Creado:      {{.Created}}
Estado:      {{.State.Status}}
Entrypoint:  {{json .Config.Entrypoint}}
Cmd:         {{json .Config.Cmd}}
Usuario:     {{if .Config.User}}{{.Config.User}}{{else}}(el de la imagen){{end}}
Red:         {{.HostConfig.NetworkMode}}
IPC:         {{.HostConfig.IpcMode}}
SHM:         {{.HostConfig.ShmSize}} bytes
Restart:     {{.HostConfig.RestartPolicy.Name}}
Dispositivos GPU: {{json .HostConfig.DeviceRequests}}'
    echo "Etiquetas visuomotor:"
    docker inspect "$name" --format '{{range $k,$v := .Config.Labels}}{{$k}}={{$v}}{{"\n"}}{{end}}' | grep '^visuomotor' | sed 's/^/  /' || echo "  (ninguna)"
    local img
    img="$(docker inspect -f '{{.Image}}' "$name")"
    echo "Imagen id completo: $img"
    echo "RepoDigests de la imagen: $(docker image inspect "$img" --format '{{join .RepoDigests ", "}}' 2>/dev/null || echo '?')"
    echo "Usuario de la imagen: $(docker image inspect "$img" --format '{{.Config.User}}' 2>/dev/null || echo '?')"
    echo "Entorno:"
    docker inspect "$name" --format '{{range .Config.Env}}{{println .}}{{end}}' | grep -E '^(ACCEPT_EULA|PRIVACY_CONSENT|NVIDIA_|DISPLAY|GDK_BACKEND|QT_QPA_PLATFORM|SDL_VIDEODRIVER|WAYLAND|MIN_DRIVER|ROS_)' | sed 's/^/  /'

    echo "Montajes:"
    local imguser home
    imguser="$(docker image inspect "$img" --format '{{.Config.User}}' 2>/dev/null || true)"
    home="/isaac-sim"
    docker inspect "$name" --format '{{range .Mounts}}{{.Source}}|{{.Destination}}|{{.Mode}}{{println}}{{end}}' | while IFS='|' read -r src dst mode; do
        [[ -n "$src" ]] || continue
        local note=""
        if [[ "$dst" == /root/* && -n "$imguser" && "$imguser" != root && "$imguser" != 0 ]]; then
            note="  <-- INEFECTIVO: el usuario es '$imguser' (HOME $home), no root"
        fi
        echo "  $src -> $dst (${mode:-rw})$note"
    done

    echo "== Capa escribible (docker diff) =="
    docker diff "$name" > "$tmp/diff.txt" 2>/dev/null || true
    local nadd
    nadd="$(grep -c '^A ' "$tmp/diff.txt" || true)"
    echo "Entradas agregadas (A): $nadd; cambiadas (C): $(grep -c '^C ' "$tmp/diff.txt" || true); borradas (D): $(grep -c '^D ' "$tmp/diff.txt" || true)"
    echo "ROS 2 en /opt/ros:"
    grep -E '^A /opt/ros/[^/]+$' "$tmp/diff.txt" | sed 's/^A /  /' || true
    [[ -n "$(grep -E '^A /opt/ros/[^/]+$' "$tmp/diff.txt" || true)" ]] || echo "  (ninguno)"
    echo "Paquetes pip agregados (*.dist-info) en el Python de Kit:"
    grep -E '^A /isaac-sim/kit/python/lib/python[0-9.]+/site-packages/[^/]+\.dist-info$' "$tmp/diff.txt" \
        | sed -E 's|.*/([^/]+)\.dist-info$|\1|' | sort | sed 's/^/  /' > "$tmp/pip.txt" || true
    if [[ -s "$tmp/pip.txt" ]]; then cat "$tmp/pip.txt"; else echo "  (ninguno)"; fi
    echo "Workspaces extra en /isaac-sim y /workspace:"
    grep -E '^A /(isaac-sim|workspace)/[^/]+$' "$tmp/diff.txt" | sed 's/^A /  /' || true
    echo "Historial de apt (/var/log/apt/history.log, sin --reinstall):"
    if docker cp "$name:/var/log/apt/history.log" "$tmp/history.log" 2>/dev/null; then
        grep '^Commandline:' "$tmp/history.log" | grep -v -e '--reinstall' | sed 's/^Commandline: /  /' || true
    else
        echo "  (no se pudo leer history.log)"
    fi
}

main() {
    local sub="${1:-}"
    [[ $# -gt 0 ]] && shift
    case "$sub" in
        check)     cmd_check "$@" ;;
        pull)      cmd_pull "$@" ;;
        save)      cmd_save "$@" ;;
        load)      cmd_load "$@" ;;
        prepare)   cmd_prepare "$@" ;;
        build)     cmd_build "$@" ;;
        create)    cmd_create "$@" ;;
        refresh-x11) cmd_refresh_x11 "$@" ;;
        shell)     cmd_shell "$@" ;;
        inventory) cmd_inventory "$@" ;;
        -h|--help|help|"") usage ;;
        *) echo "[ERROR]  subcomando desconocido: $sub" >&2; usage >&2; exit 1 ;;
    esac
}

main "$@"
