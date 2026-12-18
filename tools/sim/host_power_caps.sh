#!/usr/bin/env bash
# Topes de potencia del HOST para una CPU inestable bajo carga sostenida (practicas-Disc): frecuencia máxima de la CPU,
# límites RAPL y límite de potencia de la GPU. REQUIERE ROOT (salvo --dry-run, show o un SYSFS_ROOT de prueba).
#
#   sudo tools/sim/host_power_caps.sh apply [--dry-run]    # guarda los valores previos y aplica los topes
#   tools/sim/host_power_caps.sh show                      # valores actuales
#   sudo tools/sim/host_power_caps.sh restore [--dry-run]  # vuelve a los valores guardados
#   tools/sim/host_power_caps.sh print-unit                # unidad systemd (oneshot) de ejemplo para aplicarlos al arrancar
#
# Variables de entorno (valores por defecto entre paréntesis):
#   CPU_MAX_FREQ_KHZ (4500000)  tope de scaling_max_freq de cada CPU
#   RAPL_PL1_W (125)  RAPL_PL2_W (180)  RAPL_DOMAIN (intel-rapl:0)   constraint_0 = largo plazo (PL1), constraint_1 = corto (PL2)
#   GPU_POWER_LIMIT_W (350)     nvidia-smi -pl, en todas las GPU; vacío o 0 = no tocar la GPU
#   PREV_FILE (/var/tmp/visuomotor_power_caps.prev)   valores previos (si ya existe NO se sobrescribe: guarda los originales)
#   SYSFS_ROOT (/sys)           raíz de sysfs (para pruebas con un árbol falso)     NVIDIA_SMI (nvidia-smi)
set -u

SYSFS_ROOT="${SYSFS_ROOT:-/sys}"
NVIDIA_SMI="${NVIDIA_SMI:-nvidia-smi}"
CPU_MAX_FREQ_KHZ="${CPU_MAX_FREQ_KHZ:-4500000}"
RAPL_DOMAIN="${RAPL_DOMAIN:-intel-rapl:0}"
RAPL_PL1_W="${RAPL_PL1_W:-125}"
RAPL_PL2_W="${RAPL_PL2_W:-180}"
GPU_POWER_LIMIT_W="${GPU_POWER_LIMIT_W:-350}"
PREV_FILE="${PREV_FILE:-/var/tmp/visuomotor_power_caps.prev}"
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

die() { echo "[host_power_caps] ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

[[ $# -ge 1 ]] || usage 1
SUB="$1"; shift
DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        -h|--help) usage 0 ;;
        *) die "argumento desconocido: $1" ;;
    esac
done
[[ "$SUB" == -h || "$SUB" == --help ]] && usage 0

RAPL_DIR="${SYSFS_ROOT}/class/powercap/${RAPL_DOMAIN}"
cpu_files() { compgen -G "${SYSFS_ROOT}/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_max_freq" || true; }
gpu_indices() { command -v "$NVIDIA_SMI" >/dev/null 2>&1 && "$NVIDIA_SMI" --query-gpu=index --format=csv,noheader 2>/dev/null || true; }
gpu_limit_w() { "$NVIDIA_SMI" -i "$1" --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null | awk '{printf "%d", $1 + 0.5}'; }

need_root() {
    [[ $DRY -eq 1 || "$SYSFS_ROOT" != /sys || $EUID -eq 0 ]] || die "se necesita root (sudo); use --dry-run para ver qué se haría"
}

# Escribe un valor en un archivo de sysfs (o lo imprime con --dry-run).
put() {  # $1 = archivo, $2 = valor
    if [[ $DRY -eq 1 ]]; then echo "+ echo $2 > $1"; return 0; fi
    echo "$2" > "$1" || echo "AVISO: no se pudo escribir $2 en $1" >&2
}

cmd_show() {
    local f
    echo "== CPU: scaling_max_freq (kHz) =="
    for f in $(cpu_files); do echo "$(basename "$(dirname "$(dirname "$f")")") $(cat "$f")"; done
    echo "== RAPL (${RAPL_DOMAIN}) =="
    for f in "${RAPL_DIR}"/constraint_[01]_power_limit_uw; do
        [[ -f "$f" ]] && echo "$(basename "$f") $(cat "$f") uW ($(cat "${f%power_limit_uw}name" 2>/dev/null || echo '?'))"
    done
    echo "== GPU =="
    for f in $(gpu_indices); do echo "gpu $f power.limit ${f:+$(gpu_limit_w "$f")} W"; done
}

cmd_apply() {
    need_root
    local f i w
    if [[ -f "$PREV_FILE" ]]; then
        echo "Ya existe ${PREV_FILE}: se conservan los valores originales (no se sobrescribe)."
    else
        # Antes de cambiar nada: una línea "tipo:objeto=valor" por cada valor que se va a tocar.
        local tmp; tmp="$(mktemp)"
        for f in $(cpu_files); do echo "cpu:${f}=$(cat "$f")"; done >> "$tmp"
        for i in 0 1; do
            f="${RAPL_DIR}/constraint_${i}_power_limit_uw"
            [[ -f "$f" ]] && echo "rapl:${f}=$(cat "$f")" >> "$tmp"
        done
        if [[ -n "$GPU_POWER_LIMIT_W" && "$GPU_POWER_LIMIT_W" != 0 ]]; then
            for i in $(gpu_indices); do echo "gpu:${i}=$(gpu_limit_w "$i")" >> "$tmp"; done
        fi
        if [[ $DRY -eq 1 ]]; then echo "+ guardar valores previos en ${PREV_FILE}:"; sed 's/^/    /' "$tmp"; rm -f "$tmp"
        else mv "$tmp" "$PREV_FILE" || die "no se pudo escribir ${PREV_FILE}"; echo "Valores previos guardados en ${PREV_FILE}"; fi
    fi
    for f in $(cpu_files); do put "$f" "$CPU_MAX_FREQ_KHZ"; done
    if [[ -d "$RAPL_DIR" ]]; then
        for i in 0 1; do
            [[ -f "${RAPL_DIR}/constraint_${i}_name" ]] && echo "constraint_${i}: $(cat "${RAPL_DIR}/constraint_${i}_name") (se espera 0 = long_term/PL1, 1 = short_term/PL2)"
        done
        put "${RAPL_DIR}/constraint_0_power_limit_uw" "$((RAPL_PL1_W * 1000000))"
        put "${RAPL_DIR}/constraint_1_power_limit_uw" "$((RAPL_PL2_W * 1000000))"
    else
        echo "AVISO: no existe ${RAPL_DIR}; RAPL sin tocar" >&2
    fi
    if [[ -n "$GPU_POWER_LIMIT_W" && "$GPU_POWER_LIMIT_W" != 0 ]]; then
        for i in $(gpu_indices); do
            if [[ $DRY -eq 1 ]]; then echo "+ ${NVIDIA_SMI} -i ${i} -pl ${GPU_POWER_LIMIT_W}"; else "$NVIDIA_SMI" -i "$i" -pl "$GPU_POWER_LIMIT_W" || echo "AVISO: nvidia-smi -pl falló en la GPU ${i}" >&2; fi
        done
    fi
}

cmd_restore() {
    need_root
    [[ -f "$PREV_FILE" ]] || die "no existe ${PREV_FILE}: no hay valores guardados"
    local line kind rest obj val
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        kind="${line%%:*}"; rest="${line#*:}"; obj="${rest%=*}"; val="${rest##*=}"
        case "$kind" in
            cpu|rapl) put "$obj" "$val" ;;
            gpu) if [[ $DRY -eq 1 ]]; then echo "+ ${NVIDIA_SMI} -i ${obj} -pl ${val}"; else "$NVIDIA_SMI" -i "$obj" -pl "$val" || echo "AVISO: nvidia-smi -pl falló en la GPU ${obj}" >&2; fi ;;
        esac
    done < "$PREV_FILE"
    [[ $DRY -eq 1 ]] || { echo "Restaurado desde ${PREV_FILE} (el archivo se conserva)"; }
}

cmd_print_unit() {
    cat <<EOF
# /etc/systemd/system/visuomotor-power-caps.service   (instalarla es decisión del usuario)
#   sudo cp <este texto> /etc/systemd/system/visuomotor-power-caps.service
#   sudo systemctl daemon-reload && sudo systemctl enable --now visuomotor-power-caps.service
# Quitarla: sudo systemctl disable --now visuomotor-power-caps.service   (ExecStop restaura los valores previos)
[Unit]
Description=Topes de potencia de CPU/GPU para los trabajos largos de simulación
After=multi-user.target nvidia-persistenced.service

[Service]
Type=oneshot
RemainAfterExit=yes
Environment=CPU_MAX_FREQ_KHZ=${CPU_MAX_FREQ_KHZ}
Environment=RAPL_PL1_W=${RAPL_PL1_W}
Environment=RAPL_PL2_W=${RAPL_PL2_W}
Environment=GPU_POWER_LIMIT_W=${GPU_POWER_LIMIT_W}
ExecStart=${SELF} apply
ExecStop=${SELF} restore

[Install]
WantedBy=multi-user.target
EOF
}

case "$SUB" in
    apply) cmd_apply ;;
    show) cmd_show ;;
    restore) cmd_restore ;;
    print-unit) cmd_print_unit ;;
    *) die "subcomando desconocido: $SUB" ;;
esac
