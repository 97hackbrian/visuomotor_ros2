#!/usr/bin/env bash
# Empaqueta lo que el mundo de la celda necesita y NO está en git, para llevarlo a otro PC.
#   tools/sim/celda_xarm5/pack_cell.sh [carpeta de salida]        (por defecto, el disco WD: /mnt/wdc/backup_bc/isaac_respaldos)
# Lleva el acople sacado del CAD del usuario: se pasa por croc o USB, nunca a un sitio público.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-/mnt/wdc/backup_bc/isaac_respaldos}"
[ -n "${1:-}" ] || [ -d /mnt/wdc/backup_bc ] || { echo "el disco WD no está montado: dar la carpeta de salida"; exit 1; }
source "$HERE/rutas.sh"
DIR="$HOST_ISAAC"
SHAPES="$(cd "$HERE/../../.." && pwd)/visuomotor_bringup/config/xarm5/self_collision"          # las formas de choque del brazo, que tampoco están en git
[ -f "$SHAPES/xarm5_wrist_v2.npz" ] || { echo "faltan las formas de choque: tools/xarm5/collision/build_collision_model.sh"; exit 1; }
was="$(docker inspect -f '{{.State.Running}}' "$C")"
docker start "$C" >/dev/null
docker exec "$C" mkdir -p /tmp/celda
for f in usd_python.sh world_fingerprint.py; do docker cp "$HERE/$f" "$C:/tmp/celda/$f" >/dev/null; done
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
docker exec "$C" bash /tmp/celda/usd_python.sh /tmp/celda/world_fingerprint.py "$BOX_ISAAC/celda_xarm5.usda" > "$T/lista.txt" 2> >(grep -v "@OmniPBR.mdl@" >&2)      # los mismos archivos que cuenta la huella
[ "$was" = true ] || docker stop "$C" >/dev/null
(cd "$DIR" && xargs -d '\n' sha256sum < "$T/lista.txt"; cd "$SHAPES" && sha256sum xarm5_wrist_v2.npz) > "$T/SHA256SUMS"
sed -n '/^## En otro PC/,/^## Rehacer/p' "$HERE/README.md" | sed '$d' > "$T/LEEME.md"
mkdir -p "$OUT"
F="$OUT/celda_xarm5_$(date +%F)_$(sha256sum "$DIR/celda_xarm5.usda" | cut -c1-8).tar.gz"                # con la huella del mundo: el mismo día puede haber varios
[ ! -e "$F" ] || { echo "ya existe $F"; exit 1; }
tar -czf "$F" --owner=0 --group=0 -C "$DIR" -T "$T/lista.txt" -C "$SHAPES" xarm5_wrist_v2.npz -C "$T" SHA256SUMS LEEME.md
echo "$F | $(wc -l < "$T/lista.txt") archivos, $(du -h "$F" | cut -f1) | sha256 $(sha256sum "$F" | cut -c1-16)…"
