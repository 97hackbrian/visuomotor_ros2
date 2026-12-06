#!/usr/bin/env bash
# Congela un dataset de entrenamiento para entrenar con él. Crea una copia con fecha, de SOLO LECTURA, que ya no se
# toca (dataset FUNCIONAL, AGENTS.md §2.3, decisión del usuario del 2026-11-26). Se entrena SIEMPRE con la copia, y así
# el training_meta.json del modelo la nombra. El nombre fijo no sirve: make_v8_training_set.sh lo rehace cada vez que
# se suman demos.
#
#   tools/xarm5/freeze_training_set.sh [dataset=demonstrations_real_v8_xarm5] [etiqueta=AAAA-MM-DD]
#   -> datasets/<dataset>_<etiqueta>.zarr y su informe de conversión.
#   Si existen, congela TAMBIÉN con el mismo sufijo (solo lectura) los acompañantes del dataset único:
#   <dataset>_geom.zarr (lote geométrico; su atributo source_dataset pasa a apuntar a la copia congelada y la huella de
#   ZarrDataset(aux_root) sigue valiendo), <dataset>_episodes.csv, <dataset>_val_episodes.json (su campo "dataset" pasa
#   al nombre congelado) y <dataset>_conversion_report.json.
#   DATASETS_DIR=<carpeta> cambia la carpeta (pruebas).
#   Borrar una copia congelada (solo a pedido del usuario): chmod -R u+w <copia> && rm -rf <copia>
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
D=${DATASETS_DIR:-datasets}
SRC=${1:-demonstrations_real_v8_xarm5}
TAG=${2:-$(date +%F)}
DST=${SRC}_${TAG}
[ -d "$D/$SRC.zarr" ] || { echo "ERROR: no existe $D/$SRC.zarr"; exit 1; }
[ ! -e "$D/$DST.zarr" ] || { echo "ERROR: $D/$DST.zarr ya existe (una copia congelada no se sobrescribe): usa otra etiqueta"; exit 1; }
tmp="$D/.$DST.zarr"                               # oculta hasta que la copia está completa y protegida
rm -rf "$tmp"
cp -a "$D/$SRC.zarr" "$tmp"
if [ -f "$D/${SRC}_conversion_report.json" ]; then
  cp -a "$D/${SRC}_conversion_report.json" "$D/${DST}_conversion_report.json"
  chmod a-w "$D/${DST}_conversion_report.json"
fi
# acompañantes del dataset único (v8 + v9 + Free-Drive): lote geométrico, tabla de episodios y partición de validación
if [ -d "$D/${SRC}_geom.zarr" ]; then
  [ ! -e "$D/${DST}_geom.zarr" ] || { echo "ERROR: $D/${DST}_geom.zarr ya existe"; exit 1; }
  rm -rf "$D/.${DST}_geom.zarr"
  cp -a "$D/${SRC}_geom.zarr" "$D/.${DST}_geom.zarr"
  chmod -R u+w "$D/.${DST}_geom.zarr"
  python3 - "$D/.${DST}_geom.zarr/.zattrs" "$D/$DST.zarr" <<'PY'
import json, sys
p, frozen = sys.argv[1], sys.argv[2]
a = json.load(open(p))
a["frozen_from_source_dataset"] = a.get("source_dataset")
a["source_dataset"] = frozen
json.dump(a, open(p, "w"), indent=4, sort_keys=True)
PY
  chmod -R a-w "$D/.${DST}_geom.zarr"
fi
if [ -f "$D/${SRC}_episodes.csv" ]; then
  cp -a "$D/${SRC}_episodes.csv" "$D/${DST}_episodes.csv"
  chmod a-w "$D/${DST}_episodes.csv"
fi
if [ -f "$D/${SRC}_val_episodes.json" ]; then
  python3 - "$D/${SRC}_val_episodes.json" "$D/${DST}_val_episodes.json" "$DST.zarr" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
a["frozen_from_dataset"] = a.get("dataset")
a["dataset"] = sys.argv[3]
json.dump(a, open(sys.argv[2], "w"), indent=1)
PY
  chmod a-w "$D/${DST}_val_episodes.json"
fi
chmod -R a-w "$tmp"
mv "$tmp" "$D/$DST.zarr"
[ ! -d "$D/.${DST}_geom.zarr" ] || mv "$D/.${DST}_geom.zarr" "$D/${DST}_geom.zarr"
echo "Congelado (solo lectura): $D/$DST.zarr ($(du -sh "$D/$DST.zarr" | cut -f1))"
[ ! -d "$D/${DST}_geom.zarr" ] || echo "Lote geométrico congelado: $D/${DST}_geom.zarr (--aux_geometry_root)"
echo "Entrenar con: --root /ros/$D/$DST.zarr"
