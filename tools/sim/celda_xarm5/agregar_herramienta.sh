#!/usr/bin/env bash
# Copia herramientas escaneadas (salida de tools/scan/refine/refine.py) junto al mundo, con la textura a 2048 px: a 15 cm, un píxel de la cámara de la muñeca
# (640 x 480) son 0,25 mm y un texel 0,2; a 4096, cinco herramientas ocuparían 0,5 GB de GPU por simulador.
#   tools/sim/celda_xarm5/agregar_herramienta.sh pruning_shears=datasets/scans/tijera_poda/refinado_v10 [nombre=carpeta …]
# Después: agregarla en cell_params.yaml y rehacer el mundo (README, «Poner una herramienta escaneada»).
set -euo pipefail
cd "$(dirname "$0")/../../.."
source tools/sim/celda_xarm5/rutas.sh
docker start "$C" >/dev/null
BOX="$BOX_ISAAC/celda_xarm5/herramientas"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
for a in "$@"; do
  n="${a%%=*}"; d="${a#*=}"
  [[ "$n" =~ ^[a-z_0-9]+$ ]] && [ -f "$d/herramienta.usda" ] || { echo "uso: nombre=carpeta con herramienta.usda ($a)"; exit 1; }
  python3 - "$d" <<'P' || exit 1
import json, sys
r = json.load(open(sys.argv[1] + "/refinado.json"))
g = r.get("punto_de_sujecion")
if not g:
    sys.exit(f"{sys.argv[1]}: falta el punto de sujeción (run_capture.sh agarre)")
P
  mkdir -p "$T/$n"
  cp "$d/herramienta.usda" "$d/modelo.usda" "$T/$n/"
  [ ! -f "$d/rest_poses.json" ] || cp "$d/rest_poses.json" "$T/$n/"    # las que ruedan o se dejan sobre cualquiera de sus caras
  for f in textura orm; do                                              # orm: rugosidad y metal de cada parte (tools/scan/refine/materials.py); las de antes no la tienen
    [ ! -f "$d/$f.png" ] || python3 -c "import cv2, sys; t = cv2.imread(sys.argv[1]); cv2.imwrite(sys.argv[2], cv2.resize(t, (2048, 2048), interpolation=cv2.INTER_AREA) if t.shape[0] > 2048 else t)" "$d/$f.png" "$T/$n/$f.png"
  done
  printf 'origen: %s\nsha256 del modelo: %s\n' "$d" "$(sha256sum "$d/modelo.usda" | cut -c1-16)" > "$T/$n/ORIGEN.txt"
  docker exec -u 0 "$C" bash -c "mkdir -p $BOX && rm -rf $BOX/$n"
  docker cp "$T/$n" "$C:$BOX/" >/dev/null
  docker exec -u 0 "$C" bash -c "chown -R 1234:1234 $BOX && chmod -R u+rwX,go+rX $BOX/$n && du -sh $BOX/$n"
done
