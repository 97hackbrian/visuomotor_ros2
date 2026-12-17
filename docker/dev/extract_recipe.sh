#!/usr/bin/env bash
# extract_recipe.sh - Regenera la "foto" de versiones de un contenedor SOLO LEYENDO (funciona con el contenedor
# detenido): paquetes apt, paquetes pip y commits de los workspaces del xArm. Nunca usa `docker exec` ni `start`.
#
# Uso: docker/dev/extract_recipe.sh [--container NOMBRE] [--out DIR] [--check]
#   --container  contenedor a leer (por defecto visuomotor_ros2)
#   --out DIR    escribe apt-packages.lock y requirements.lock en DIR (por ejemplo docker/dev/lock)
#                Sin --out, escribe en un directorio temporal e imprime su ruta (se conserva)
#   --check      compara lo extraído con docker/dev/lock/ (y los commits del xArm con los ARG del Dockerfile);
#                imprime las diferencias y sale con 1 si hay alguna
#   -h, --help   esta ayuda
#
# Lee: docker inspect, docker diff, docker cp (dpkg/status, extended_states, .git de los workspaces del xArm),
# `docker run --rm --entrypoint cat` sobre la imagen base (solo lectura) y, en el host, el .local del montaje /ros.
# Las cabeceras y las marcas "# directo" se conservan del lock actual de docker/dev/lock/.
set -euo pipefail

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCK_DIR="${AQUI}/lock"
DOCKERFILE="${AQUI}/Dockerfile"
CONTENEDOR="visuomotor_ros2"
OUT=""
CHECK=0

while [ $# -gt 0 ]; do
    case "$1" in
        --container) CONTENEDOR="${2:?falta el nombre del contenedor}"; shift 2 ;;
        --out) OUT="${2:?falta el directorio}"; shift 2 ;;
        --check) CHECK=1; shift ;;
        -h|--help) sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Argumento desconocido: $1 (ver --help)" >&2; exit 2 ;;
    esac
done

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
if [ -z "${OUT}" ]; then
    OUT="$(mktemp -d)"
    echo "Salida en: ${OUT}"
fi
mkdir -p "${OUT}"

# Cabeceras: líneas "#" iniciales del lock actual (se leen antes de escribir, por si --out es el mismo lock)
cabecera() { [ -f "$1" ] && awk '/^#/ {print; next} {exit}' "$1" || true; }
cabecera "${LOCK_DIR}/apt-packages.lock" > "${TMP}/cab_apt"
cabecera "${LOCK_DIR}/requirements.lock" > "${TMP}/cab_pip"
# Marcas "# directo" del lock actual (por nombre normalizado)
if [ -f "${LOCK_DIR}/requirements.lock" ]; then
    grep -v '^#' "${LOCK_DIR}/requirements.lock" | grep '# directo' | sed 's/==.*//' > "${TMP}/directos" || true
else
    : > "${TMP}/directos"
fi

IMAGEN_BASE="$(docker inspect --format '{{.Image}}' "${CONTENEDOR}")"
ORIGEN_ROS="$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/ros"}}{{.Source}}{{end}}{{end}}' "${CONTENEDOR}")"

# ------------------------------------------------------------------------------ apt
docker cp "${CONTENEDOR}:/var/lib/dpkg/status" "${TMP}/status_cont"
docker cp "${CONTENEDOR}:/var/lib/apt/extended_states" "${TMP}/extended_states" 2>/dev/null || : > "${TMP}/extended_states"
docker run --rm --entrypoint cat "${IMAGEN_BASE}" /var/lib/dpkg/status > "${TMP}/status_base"

# "paquete[:arch] versión" de los instalados (el sufijo de arquitectura solo si no es amd64 ni all)
lista_dpkg() {
    awk -v RS= -F'\n' '
        {
            p = a = v = s = ""
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^Package: /) p = substr($i, 10)
                else if ($i ~ /^Architecture: /) a = substr($i, 15)
                else if ($i ~ /^Version: /) v = substr($i, 10)
                else if ($i ~ /^Status: /) s = substr($i, 9)
            }
            if (s == "install ok installed") {
                if (a != "amd64" && a != "all" && a != "") p = p ":" a
                print p, v
            }
        }' "$1" | LC_ALL=C sort
}
lista_dpkg "${TMP}/status_cont" > "${TMP}/inst_cont"
lista_dpkg "${TMP}/status_base" > "${TMP}/inst_base"

# Marcados Auto-Installed: 1
awk -v RS= -F'\n' '
    {
        p = a = au = ""
        for (i = 1; i <= NF; i++) {
            if ($i ~ /^Package: /) p = substr($i, 10)
            else if ($i ~ /^Architecture: /) a = substr($i, 15)
            else if ($i ~ /^Auto-Installed: /) au = substr($i, 17)
        }
        if (au == "1") {
            if (a != "amd64" && a != "all" && a != "") p = p ":" a
            print p
        }
    }' "${TMP}/extended_states" | LC_ALL=C sort -u > "${TMP}/autos"

# En el contenedor y no en la base, o con otra versión en la base
LC_ALL=C comm -23 "${TMP}/inst_cont" "${TMP}/inst_base" | awk '
    FNR == NR { auto[$1] = 1; next }
    { print $1, $2, (($1 in auto) ? "auto" : "manual") }' "${TMP}/autos" - > "${TMP}/apt_cuerpo"
{ cat "${TMP}/cab_apt"; cat "${TMP}/apt_cuerpo"; } > "${OUT}/apt-packages.lock"

# ------------------------------------------------------------------------------ pip
# Sistema: dist-info nuevos en la capa del contenedor; usuario: .local del montaje /ros (gana el de usuario)
docker diff "${CONTENEDOR}" \
    | sed -n 's#^[AC] /usr/local/lib/python3\.12/dist-packages/\([^/]*\)\.dist-info$#\1#p' > "${TMP}/pip_sistema"
: > "${TMP}/pip_usuario"
SITIO_USUARIO="${ORIGEN_ROS}/.local/lib/python3.12/site-packages"
if [ -d "${SITIO_USUARIO}" ]; then
    find "${SITIO_USUARIO}" -maxdepth 1 -name '*.dist-info' -printf '%f\n' | sed 's/\.dist-info$//' > "${TMP}/pip_usuario"
fi
# nombre-versión -> nombre normalizado (minúsculas, [-_.]+ -> -) y versión; el origen va en la 3.ª columna
normalizar() {
    awk -v origen="$2" '{
        i = match($0, /-[^-]*$/)
        n = tolower(substr($0, 1, i - 1)); v = substr($0, i + 1)
        gsub(/[-_.]+/, "-", n)
        print n, v, origen
    }' "$1"
}
{ normalizar "${TMP}/pip_sistema" 1; normalizar "${TMP}/pip_usuario" 2; } \
    | grep -v '^visuomotor-core ' | LC_ALL=C sort -k1,1 -k3,3n \
    | awk '{ v[$1] = $2 } END { for (n in v) print n, v[n] }' | LC_ALL=C sort > "${TMP}/pip_final"
{
    cat "${TMP}/cab_pip"
    awk 'FNR == NR { d[$1] = 1; next } { printf "%s==%s%s\n", $1, $2, (($1 in d) ? "  # directo" : "") }' \
        "${TMP}/directos" "${TMP}/pip_final"
} > "${OUT}/requirements.lock"

# ------------------------------------------------------------------------------ xArm (.git de los workspaces)
arg_dockerfile() { sed -n "s/^ARG $1=\\([0-9a-f]\\{40\\}\\).*/\\1/p" "${DOCKERFILE}"; }
esperado() {  # ruta -> nombre del ARG del Dockerfile
    case "$1" in
        /tmp/xarm_ws/src/xarm_ros2) echo XARM_ROS2_COMMIT ;;
        /opt/xarm_ws/src/xarm_ros2) echo XARM_ROS2_OPT_COMMIT ;;
        /tmp/xarm_ws/src/cartesian_controllers) echo CARTESIAN_CONTROLLERS_COMMIT ;;
        /tmp/xarm_ws/src/topic_based_ros2_control) echo TOPIC_BASED_COMMIT ;;
        *) echo "" ;;
    esac
}
XARM_DIF=0
comparar() {  # ruta commit nombre_arg
    local esp
    if [ -z "$3" ]; then echo "sin ARG"; return; fi
    esp="$(arg_dockerfile "$3")"
    if [ "$2" = "${esp}" ]; then echo "= ARG $3"; else echo "DIFERENTE de ARG $3 (${esp})"; XARM_DIF=1; fi
}
docker diff "${CONTENEDOR}" | sed -n 's#^A \(/\(tmp\|opt\)/xarm_ws/src/[^/]*\)$#\1#p' | LC_ALL=C sort > "${TMP}/xarm_dirs"
{
    echo "# ruta | url | rama | commit | comparación con el Dockerfile"
    while read -r ruta; do
        [ -n "${ruta}" ] || continue
        d="${TMP}/git_$(echo "${ruta}" | tr '/' '_')"; mkdir -p "${d}"
        docker cp "${CONTENEDOR}:${ruta}/.git/HEAD" "${d}/HEAD" 2>/dev/null || continue   # sin .git: se omite
        docker cp "${CONTENEDOR}:${ruta}/.git/config" "${d}/config" 2>/dev/null || : > "${d}/config"
        url="$(awk '/^\[remote "origin"\]/ {f=1; next} /^\[/ {f=0} f && $1 == "url" {print $3}' "${d}/config")"
        cabeza="$(cat "${d}/HEAD")"
        if [[ "${cabeza}" == ref:* ]]; then
            ref="${cabeza#ref: }"; rama="${ref#refs/heads/}"
            if docker cp "${CONTENEDOR}:${ruta}/.git/${ref}" "${d}/ref" 2>/dev/null; then
                commit="$(cat "${d}/ref")"
            elif docker cp "${CONTENEDOR}:${ruta}/.git/packed-refs" "${d}/packed" 2>/dev/null; then
                commit="$(awk -v r="${ref}" '$2 == r {print $1}' "${d}/packed")"
            else
                commit="?"
            fi
        else
            rama="(HEAD suelto)"; commit="${cabeza}"
        fi
        echo "${ruta} | ${url:-?} | ${rama} | ${commit} | $(comparar "${ruta}" "${commit}" "$(esperado "${ruta}")")"
        if docker cp "${CONTENEDOR}:${ruta}/.git/modules/xarm_sdk/cxx/HEAD" "${d}/sdk_HEAD" 2>/dev/null; then
            sdk="$(cat "${d}/sdk_HEAD")"
            echo "${ruta}/xarm_sdk/cxx | (submódulo) | - | ${sdk} | $(comparar "${ruta}/xarm_sdk/cxx" "${sdk}" XARM_SDK_COMMIT)"
        fi
    done < "${TMP}/xarm_dirs"
} > "${TMP}/xarm_commits"
echo "--- Workspaces del xArm en ${CONTENEDOR} ---"
cat "${TMP}/xarm_commits"

# ------------------------------------------------------------------------------ resumen y comprobación
echo "--- Extraído en ${OUT}: apt $(grep -vc '^#' "${OUT}/apt-packages.lock") paquetes, pip $(grep -vc '^#' "${OUT}/requirements.lock") paquetes ---"
if [ "${CHECK}" -eq 1 ]; then
    DIF=${XARM_DIF}
    for f in apt-packages.lock requirements.lock; do
        # Solo el cuerpo: la cabecera es texto del lock y no se extrae del contenedor
        if diff -u <(grep -v '^#' "${LOCK_DIR}/${f}") <(grep -v '^#' "${OUT}/${f}") > "${TMP}/dif_${f}"; then
            echo "OK   ${f}: sin diferencias con ${LOCK_DIR}/${f}"
        else
            echo "DIFF ${f}:"; cat "${TMP}/dif_${f}"; DIF=1
        fi
    done
    [ "${XARM_DIF}" -eq 0 ] && echo "OK   xArm: commits iguales a los ARG del Dockerfile" || echo "DIFF xArm: ver arriba"
    exit "${DIF}"
fi
