#!/usr/bin/env python3
"""Parte una pasada en dos cuando la herramienta se movió a la mitad (por ejemplo, al despegar la pieza de unión). El tablero no se movió, así que las poses valen.

    python3 tools/scan/capture/split_pass.py datasets/scans/tijera_poda/<pasada> 64      # la foto 64 ya es de la segunda parte

No toca lo capturado: crea ``<pasada>a`` y ``<pasada>b`` con enlaces a las fotos y su parte de ``frames.json``, y deja ``partida.json`` en la original para que las
demás herramientas la salten. Después, ``run_capture.sh check`` corrige las poses de cada parte.
"""
import json
import os
import sys
from pathlib import Path

d, cut = Path(sys.argv[1]), int(sys.argv[2])
frames, meta = json.loads((d / "frames.json").read_text()), json.loads((d / "meta.json").read_text())
parts = {"a": [f for f in frames if f["i"] < cut], "b": [f for f in frames if f["i"] >= cut]}
assert all(parts.values()), "una de las partes queda vacía"
for k, fr in parts.items():
    out = d.with_name(d.name + k)
    for sub in ("color", "depth", "depth_native"):
        (out / sub).mkdir(parents=True)
        for f in fr:
            src = d / sub / f"{f['i']:05d}.png"
            if src.exists():
                (out / sub / src.name).symlink_to(os.path.relpath(src, out / sub))
    (out / "frames.json").write_text(json.dumps(fr))
    (out / "meta.json").write_text(json.dumps({**meta, "tomas": len(fr), "parte_de": d.name}, indent=1, ensure_ascii=False))
    for name in ("intrinsics.json", "calibracion.json"):
        (out / name).write_text((d / name).read_text())
    print(out, len(fr), "fotos")
(d / "partida.json").write_text(json.dumps({"corte": cut, "partes": [d.name + k for k in parts]}))
