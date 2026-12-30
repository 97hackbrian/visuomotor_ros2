"""Texturas de ``video_escaneo.py`` sacadas de los PDF que se imprimen: tablero A3, hoja 1 y la tira de la placa de 3 mm.
    python3 tools/scan/sintetico/texturas_video.py <salida>       # necesita pdftoppm"""
import subprocess, sys
from pathlib import Path
import cv2
R, out = Path(__file__).resolve().parents[3], Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
def page(pdf, dpi): subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", "-singlefile", str(pdf), str(out / "tmp")], check=True); im = cv2.imread(str(out / "tmp.pgm"), 0); (out / "tmp.pgm").unlink(); return im
tone = lambda im: cv2.cvtColor((14 + im.astype("float32") * (228 - 14) / 255).astype("uint8"), cv2.COLOR_GRAY2BGR)                 # tóner y papel no son 0 y 255
cv2.imwrite(str(out / "tablero_a3.png"), tone(page(R / "docs/hardware/charuco_board_9x7_36mm_A3.pdf", 400)))
one = R / "datasets/scans/imprimir/1_pieza_union_carta.pdf"; cv2.imwrite(str(out / "hoja1.png"), tone(page(one, 300)))
p = lambda mm: int(round(mm * 1200 / 25.4)); cv2.imwrite(str(out / "tira_3mm.png"), tone(page(one, 1200)[p(42):p(125), p(90):p(130)])); print("texturas en", out)
