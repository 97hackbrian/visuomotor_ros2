#!/usr/bin/env python3
"""Dibuja las celdas de la mesa (verde) y sus nombres sobre una vista de HOME3.

Uso: view_cells.py IN.png OUT.png [--highlight c5] [--cells YAML]
Los polígonos están en píxeles de 640x480 (v8_cells_home3.yaml); si la imagen difiere se reescalan.
"""
import argparse
import os

import cv2
import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CELLS = os.path.join(REPO, "visuomotor_bringup/config/realsense/v8_cells_home3.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--highlight", default="", help="celda a resaltar, p. ej. c5 o 5")
    ap.add_argument("--cells", default=CELLS)
    a = ap.parse_args()
    img = cv2.imread(a.inp)
    if img is None:
        raise SystemExit(f"ERROR: no se pudo leer {a.inp}")
    cfg = yaml.safe_load(open(a.cells))["v8_cells_home3"]
    w0, h0 = cfg["image_size"]
    sx, sy = img.shape[1] / w0, img.shape[0] / h0
    hl = a.highlight.lower().lstrip("c")
    over = img.copy()
    for k, c in cfg["cells"].items():
        pts = (np.array(c["polygon_home3_px"], float) * [sx, sy]).astype(np.int32)
        sel = str(k) == hl
        if sel:
            cv2.fillPoly(over, [pts], (0, 200, 255))
        cv2.polylines(img, [pts], True, (0, 215, 255) if sel else (0, 220, 0), 3 if sel else 1, cv2.LINE_AA)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(img, f"c{k}", (cx - 14, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"c{k}", (cx - 14, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 215, 255) if sel else (0, 255, 0), 2, cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.25, img, 0.75, 0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cv2.imwrite(a.out, img)
    print(f"celdas dibujadas: {a.out}")


if __name__ == "__main__":
    main()
