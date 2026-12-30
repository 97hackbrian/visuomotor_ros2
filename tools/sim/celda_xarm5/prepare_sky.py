#!/usr/bin/env python3
"""Prepara los cielos (HDRI) de la celda: separa el sol del resto para que el fondo y la luz de la escena coincidan.

    bash usd_python.sh prepare_sky.py SALIDA cielo1.hdr cielo2.exr ...
Por cada cielo escribe ``<nombre>.hdr`` sin el disco del sol (lo pone una luz aparte, que da sombras limpias) y, en ``cielos.json``: hacia
dónde está el sol, su altura, su color y cuánta luz da el cielo sobre un plano horizontal. Medido en Isaac Sim 6.0 (Z arriba, sin rotar
el cielo): la columna u de la imagen queda en el azimut -360·u, y un sol de intensidad I alumbra lo mismo que un cielo uniforme de
intensidad I (por el seno de su altura).
"""
import json
import os
import sys
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2  # noqa: E402
import numpy as np  # noqa: E402

LUM = np.array([0.2126, 0.7152, 0.0722])


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((out / "cielos.json").read_text()) if (out / "cielos.json").exists() else {}
    for f in map(Path, sys.argv[2:]):
        im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if im is None:
            sys.exit(f"no se pudo leer {f}")
        im = np.maximum(im[:, :, 2::-1].astype(np.float64), 0)
        h, w = im.shape[:2]
        el = np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi
        cosw = (np.cos(el) * np.maximum(np.sin(el), 0))[:, None] * (2 * np.pi / w) * (np.pi / h)     # aporte a un plano horizontal
        lum = im @ LUM
        sky = np.median(lum[el > 0])
        cap = 25 * sky                                           # por encima de esto es el disco del sol y su borde
        k = np.minimum(1.0, cap / np.maximum(lum, 1e-9))[..., None]
        clean, sun = im * k, im * (1 - k)
        i = np.unravel_index(np.argmax(cv2.GaussianBlur(lum, (0, 0), w / 700)), lum.shape)
        solid = (np.cos(el)[:, None] * (2 * np.pi / w) * (np.pi / h))[..., None]
        rgb = (sun * solid).sum((0, 1))
        has_sun = float(rgb @ LUM) > 0.02 * sky
        name = f.stem.replace("_2k", "").replace("_4k", "")
        cv2.imwrite(str(out / f"{name}.hdr"), clean[:, :, ::-1].astype(np.float32))
        meta[name] = {"sol": bool(has_sun), "azimut_deg": round((-360.0 * (i[1] + 0.5) / w) % 360, 1), "altura_deg": round(float(np.degrees(el[i[0]])), 1),
                      "color_sol": [round(float(c), 3) for c in (rgb / max(rgb @ LUM, 1e-9) if has_sun else np.ones(3))],
                      "luz_horizontal": round(float((clean @ LUM * cosw).sum()), 4),
                      "relacion_sol": round(float((sun @ LUM * cosw).sum() / (clean @ LUM * cosw).sum()), 3), "fuente": "Poly Haven (CC0)"}
        print(name, clean.shape[:2], meta[name])
    (out / "cielos.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
