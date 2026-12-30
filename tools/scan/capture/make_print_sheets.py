#!/usr/bin/env python3
"""Hojas del escaneo para imprimir a escala 1:1, en carta (por defecto), oficio o A4:

* ``1_pieza_union_<papel>.pdf``: la pieza que une las dos caras (ArUco DICT_6X6_50, ids 0 y 1, 30 mm). Cada tira se recorta, se dobla
  y abraza una placa de 40 x 40 mm: A queda delante y B detrás, ya alineados como los espera ``scan_core.FacePiece`` (B girado
  180° sobre x). Hay una tira por espesor de placa, porque el doblez tiene que medir lo mismo que la placa.
* ``2_tablero_repuesto_<papel>.pdf``: el ChArUco de ``charuco_board.yaml`` partido en dos hojas, para cuando no está el impreso en A3.

    python3 tools/scan/capture/make_print_sheets.py --out-dir datasets/scans/imprimir [--papel carta]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[3]
DPI = 600
PAPERS = {"carta": (215.9, 279.4), "oficio": (215.9, 330.2), "a4": (210.0, 297.0)}      # mm, vertical
MARKER, PLATE = 30.0, 40.0
OVERLAP = 12.0                                                                         # franja que queda debajo al pegar las dos hojas


def px(mm):
    return int(round(mm * DPI / 25.4))


def font(size_mm, bold=False):
    for name in (("LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf") if bold else ("LiberationSans-Regular.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, px(size_mm))
        except OSError:
            continue
    return ImageFont.load_default(px(size_mm))


class Page:
    """Hoja en 1 bit; coordenadas en mm desde la esquina superior izquierda."""

    def __init__(self, paper):
        self.w, self.h = PAPERS[paper]
        self.im = Image.new("1", (px(self.w), px(self.h)), 1)
        self.d = ImageDraw.Draw(self.im)

    def paste(self, gray, x, y):
        self.im.paste(Image.fromarray(np.where(gray > 127, 255, 0).astype(np.uint8)).convert("1"), (px(x), px(y)))

    def line(self, x0, y0, x1, y1, w=0.15, dash=0.0):
        if not dash:
            self.d.line([(px(x0), px(y0)), (px(x1), px(y1))], fill=0, width=max(1, px(w)))
            return
        n = max(1, int(round(np.hypot(x1 - x0, y1 - y0) / dash)))
        for i in range(0, n, 2):
            a, b = i / n, min(1.0, (i + 1) / n)
            self.line(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a, x0 + (x1 - x0) * b, y0 + (y1 - y0) * b, w)

    def rect(self, x, y, w, h, lw=0.15):
        for s in ((x, y, x + w, y), (x + w, y, x + w, y + h), (x + w, y + h, x, y + h), (x, y + h, x, y)):
            self.line(*s, w=lw)

    def text(self, x, y, s, size=3.6, bold=False, anchor="ls"):
        self.d.text((px(x), px(y)), s, font=font(size, bold), fill=0, anchor=anchor)

    def paragraph(self, x, y, s, width, size=3.6, step=5.0, indent=0.0):
        """Texto con salto de línea al ancho pedido; devuelve la y de la línea siguiente."""
        f, row = font(size), ""
        rows = []
        for word in s.split():
            if row and f.getlength(f"{row} {word}") > px(width - indent):
                rows.append(row)
                row = word
            else:
                row = f"{row} {word}".strip()
        for i, r in enumerate(rows + [row]):
            self.text(x + (indent if i else 0), y, r, size)
            y += step
        return y


def piece_page(paper):
    p = Page(paper)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
    p.text(15, 18, "Pieza de unión para escanear las dos caras", 5.4, bold=True)
    p.text(15, 25, "Imprime al 100 % (tamaño real), sin «ajustar a la página», en papel mate.", 3.8)
    y0 = 42.0
    for cx, t in zip((45.0, 110.0, 175.0), (2.0, 3.0, 4.0)):
        x0 = cx - PLATE / 2
        p.text(cx, y0 - 4, f"Placa de {t:.0f} mm", 3.8, bold=True, anchor="ms")
        # B arriba y A abajo, los dos derechos: al doblar B hacia atrás, x se conserva e y, z cambian de signo (FacePiece.T_A_B)
        for mid, name, y in ((1, "B", y0), (0, "A", y0 + PLATE + t)):
            p.paste(cv2.aruco.generateImageMarker(d, mid, px(MARKER)), cx - MARKER / 2, y + (PLATE - MARKER) / 2)
            p.text(x0 - 3, y + PLATE / 2 + 2.2, name, 6.0, bold=True, anchor="rs")
        p.rect(x0, y0, PLATE, 2 * PLATE + t)
        for y in (y0 + PLATE, y0 + PLATE + t):
            p.line(x0, y, x0 + PLATE, y, w=0.2, dash=1.2)
    y = y0 + 2 * PLATE + 4 + 14
    p.line(58, y, 158, y, w=0.3)
    for i in range(11):
        p.line(58 + 10 * i, y, 58 + 10 * i, y - (4 if i % 5 == 0 else 2.2), w=0.25)
    p.text(108, y + 6, "Esta regla debe medir 100 mm. Si no, la hoja salió a otra escala: reimprime al 100 %.", 3.6, anchor="ms")
    y += 19
    p.text(15, y, "Cómo armarla", 4.4, bold=True)
    y += 7
    for i, s in enumerate((
            "Consigue una placa rígida y plana de unos 40 x 40 mm: acrílico, PVC, cartón piedra o cuatro tarjetas plásticas viejas pegadas "
            "(3 mm). No uses cartón corrugado ni espuma.",
            "Elige la tira que corresponde al espesor de tu placa. Solo usas una; las otras son repuestos.",
            "Recorta la tira entera por la línea continua. No separes A de B.",
            "Dobla por las dos líneas de puntos, con los dibujos hacia afuera, y abraza la placa por el borde de arriba: A queda en una "
            "cara y B en la otra.",
            "Pégala con pegamento en barra, sin arrugas y con los bordes al ras de la placa.",
            "Mide con el calibre el espesor total, papel incluido, y anótalo:  ____________ mm"), 1):
        y = p.paragraph(15, y, f"{i}.  {s}", 128, indent=4.0) + 1.6
    x, yt = 172.0, y0 + 2 * PLATE + 4 + 14 + 32                                      # corte lateral: la tira abraza la placa
    p.text(x, yt - 9, "Vista de costado", 3.6, bold=True, anchor="ms")
    p.d.rectangle([px(x - 2), px(yt), px(x + 2), px(yt + 40)], outline=0, width=px(0.2))
    for k in range(1, 10):
        p.line(x - 2, yt + 4 * k + 2, x + 2, yt + 4 * k - 2, w=0.1)
    for s in ((x - 3, yt + 40, x - 3, yt - 1), (x - 3, yt - 1, x + 3, yt - 1), (x + 3, yt - 1, x + 3, yt + 40)):
        p.line(*s, w=0.6)
    p.text(x - 7, yt + 22, "A", 6.0, bold=True, anchor="rs")
    p.text(x + 7, yt + 22, "B", 6.0, bold=True)
    p.text(x, yt - 3, "doblez", 3.2, anchor="ms")
    p.text(x, yt + 46, "placa", 3.2, anchor="ms")
    return p.im


def board_pages(paper, cfg_path):
    c = yaml.safe_load(Path(cfg_path).read_text())["charuco_board"]
    nx, ny, sq = c["squares_x"], c["squares_y"], 1000 * c["square_length_m"]
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, c["dictionary"]))
    board = cv2.aruco.CharucoBoard((nx, ny), c["square_length_m"], c["marker_length_m"], d)
    W, H = nx * sq, ny * sq
    img = board.generateImage((px(W), px(H)), None, 0, 1)
    n1 = (nx + 1) // 2
    left, right = n1 * sq, (nx - n1) * sq
    out = []
    for k, (x_from, width) in enumerate(((0.0, left), (left - OVERLAP, right + OVERLAP))):
        p = Page(paper)
        x0, y0 = (p.w - width) / 2, (p.h - H) / 2
        p.paste(img[:, px(x_from):px(x_from + width)], x0, y0)
        seam = x0 + (left if k == 0 else OVERLAP)
        for a, b in ((y0 - 5.5, y0 - 0.6), (y0 + H + 0.6, y0 + H + 5.5)):                  # la unión, arriba y abajo del dibujo
            p.line(seam, a, seam, b, w=0.2)
        side = ("izquierda", "derecha")[k]
        head = f"Tablero, hoja {k + 1} de 2 ({side}). Imprime al 100 %."
        foot = (f"Los {n1} cuadros deben medir {left:.0f} mm de ancho. Corta de marca a marca por el borde derecho.",
                f"Pega la hoja 1 encima, con su borde en las dos marcas. Total: {W:.0f} mm de ancho.")[k]
        p.text(x0 if k == 0 else seam + 3, y0 - 2.6, head, 3.4, bold=True)
        p.text(x0 if k == 0 else seam + 3, y0 + H + 5.0, foot, 3.2)
        out.append(p.im)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(REPO / "datasets/scans/imprimir"))
    ap.add_argument("--papel", choices=sorted(PAPERS), default="carta")
    ap.add_argument("--board", default=str(REPO / "visuomotor_bringup/config/realsense/charuco_board.yaml"))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, pages in ((f"1_pieza_union_{a.papel}.pdf", [piece_page(a.papel)]), (f"2_tablero_repuesto_{a.papel}.pdf", board_pages(a.papel, a.board))):
        pages[0].save(out / name, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
        print(f"{out / name}: {len(pages)} hoja(s) {a.papel}, {DPI} ppp, 1:1")


if __name__ == "__main__":
    main()
