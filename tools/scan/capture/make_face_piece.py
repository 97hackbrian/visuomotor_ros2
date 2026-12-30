#!/usr/bin/env python3
"""PDF A4 a escala 1:1 con la pieza de unión de caras: un ArUco por lado (DICT_6X6_50, ids 0 y 1, 30 mm), con líneas de corte
de 40 x 40 mm, la flecha X de cada lado y una regla de 100 mm para comprobar la escala. Imprimir al 100 % (sin "ajustar").

    python3 tools/scan/capture/make_face_piece.py --out datasets/scans/pieza_union.pdf

Montaje y uso: docs/escaneo_3d/README.md, sección «Pieza de unión de caras». Debe coincidir con ``scan_core.FacePiece``.
"""
import argparse

import cv2
import numpy as np
from PIL import Image

DPI = 600
MM = DPI / 25.4


def px(mm):
    return int(round(mm * MM))


def text(img, s, x_mm, y_mm, scale=1.4, th=3):
    cv2.putText(img, s, (px(x_mm), px(y_mm)), cv2.FONT_HERSHEY_SIMPLEX, scale * DPI / 300, 0, th * DPI // 300, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size-mm", type=float, default=30.0)
    ap.add_argument("--plate-mm", type=float, default=40.0)
    a = ap.parse_args()
    W, H = 210, 297
    img = np.full((px(H), px(W)), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
    text(img, "Pieza de union de caras - DICT_6X6_50, marcador 30 mm - IMPRIMIR AL 100 %", 12, 18, 1.0, 2)
    for k, (mid, label) in enumerate(((0, "LADO A (id 0): arriba en la cara 1"), (1, "LADO B (id 1): debajo de A"))):
        cx, cy = 60 + 90 * k, 80
        s = px(a.size_mm)
        m = cv2.aruco.generateImageMarker(d, mid, s)
        x0, y0 = px(cx) - s // 2, px(cy) - s // 2
        img[y0:y0 + s, x0:x0 + s] = m
        h = px(a.plate_mm / 2)                                     # línea de corte (fina) y marcas de esquina
        cv2.rectangle(img, (px(cx) - h, px(cy) - h), (px(cx) + h, px(cy) + h), 0, 1)
        for sx in (-1, 1):
            for sy in (-1, 1):
                p = (px(cx) + sx * h, px(cy) + sy * h)
                cv2.line(img, (p[0] + sx * px(2), p[1]), (p[0] + sx * px(8), p[1]), 0, 3)
                cv2.line(img, (p[0], p[1] + sy * px(2)), (p[0], p[1] + sy * px(8)), 0, 3)
        y_ar = cy + a.plate_mm / 2 + 12                            # flecha X (debajo, fuera de la pieza)
        cv2.arrowedLine(img, (px(cx - 12), px(y_ar)), (px(cx + 12), px(y_ar)), 0, 6, tipLength=0.25)
        text(img, "X", cx + 14, y_ar + 2, 1.2, 3)
        text(img, label, cx - 40, cy - a.plate_mm / 2 - 14, 0.75, 2)
    y = 160                                                        # regla de 100 mm
    cv2.line(img, (px(55), px(y)), (px(155), px(y)), 0, 4)
    for i in range(11):
        L = 6 if i % 5 == 0 else 3
        cv2.line(img, (px(55 + 10 * i), px(y)), (px(55 + 10 * i), px(y - L)), 0, 3)
    text(img, "100 mm: medir con regla o calibre; si no da 100,0 +- 0,5 mm, reimprimir al 100 %", 20, y + 10, 0.8, 2)
    lines = [
        "1. Imprimir en laser, papel mate. Recortar los dos cuadrados JUSTO sobre la linea fina (40 x 40 mm).",
        "2. Placa rigida y plana de 40 x 40 mm, 2-4 mm (acrilico, PVC, carton piedra; no espuma blanda).",
        "3. Pegar A en una cara con pegamento en barra o doble contacto fino, bordes al ras de la placa.",
        "4. Dar vuelta la placa girandola sobre la flecha X (como pasar una pagina hacia arriba) y pegar B",
        "   con su flecha X hacia el MISMO lado que la de A y los bordes al ras. Centros alineados: < 0,5 mm.",
        "5. Medir con calibre el espesor total (placa + papeles + pegamento) en 3 puntos: va a --espesor-mm.",
        "6. Sujetar la pieza a un costado de la herramienta (masilla o doble contacto), saliendo hacia fuera,",
        "   sin tapar la zona de agarre ni apoyar sobre el tablero. NO moverla entre las pasadas de las 2 caras.",
    ]
    for i, s in enumerate(lines):
        text(img, s, 12, 185 + 8 * i, 0.72, 2)
    Image.fromarray(img).save(a.out, "PDF", resolution=DPI)
    print(f"PDF: {a.out} (A4, {DPI} ppp, 1:1)")


if __name__ == "__main__":
    main()
