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
was="$(docker inspect -f '{{.State.Running}}' "$C")"
docker start "$C" >/dev/null
docker exec "$C" mkdir -p /tmp/celda
docker cp "$HERE/usd_python.sh" "$C:/tmp/celda/usd_python.sh" >/dev/null
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
docker exec -i -e RAIZ="$BOX_ISAAC/" "$C" bash /tmp/celda/usd_python.sh - > "$T/lista.txt" 2> >(grep -v "@OmniPBR.mdl@" >&2) <<'EOF'
import os
import re
import sys
from pxr import Usd, UsdUtils
root = os.path.realpath(os.environ["RAIZ"]) + "/"
layers, assets, missing = UsdUtils.ComputeAllDependencies(root + "celda_xarm5.usda")
files = {os.path.realpath(p) for p in [x.realPath for x in layers] + list(assets) if p}
# El nodo de ambiente nombra cielos y manteles dentro de un texto: USD no los ve como dependencias
stage = Usd.Stage.Open(root + "celda_xarm5.usda")
for prim in stage.Traverse():
    for attr in prim.GetAttributes():
        text = attr.Get() if attr.GetTypeName() == "string" else None
        for f in re.findall(r"celda_xarm5/[\w./-]+\.(?:png|jpg|hdr|exr|usd[ac]?)", text or ""):
            files.add(os.path.realpath(root + f))
gone = sorted(f for f in files if not os.path.exists(f))
if gone:
    sys.exit(f"faltan archivos que el mundo usa: {gone}")
outside = sorted(f for f in files if not f.startswith(root))
missing = [str(m) for m in missing if str(m) != "OmniPBR.mdl"]          # OmniPBR viene con Isaac Sim
if outside or missing:
    sys.exit(f"el mundo depende de archivos que no se pueden empaquetar: {outside + missing}")
print("\n".join(sorted(f[len(root):] for f in files)))
EOF
[ "$was" = true ] || docker stop "$C" >/dev/null
(cd "$DIR" && xargs -d '\n' sha256sum < "$T/lista.txt") > "$T/SHA256SUMS"
sed -n '/^## En otro PC/,/^## Rehacer/p' "$HERE/README.md" | sed '$d' > "$T/LEEME.md"
mkdir -p "$OUT"
F="$OUT/celda_xarm5_$(date +%F)_$(sha256sum "$DIR/celda_xarm5.usda" | cut -c1-8).tar.gz"                # con la huella del mundo: el mismo día puede haber varios
[ ! -e "$F" ] || { echo "ya existe $F"; exit 1; }
tar -czf "$F" --owner=0 --group=0 -C "$DIR" -T "$T/lista.txt" -C "$T" SHA256SUMS LEEME.md
echo "$F | $(wc -l < "$T/lista.txt") archivos, $(du -h "$F" | cut -f1) | sha256 $(sha256sum "$F" | cut -c1-16)…"
