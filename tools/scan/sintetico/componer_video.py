"""Junta la vista externa de ``video_escaneo.py`` con la ventana del programa de captura y los textos del guion.

    python3 tools/scan/sintetico/componer_video.py <externa> <pantalla_cara_a> <pantalla_cara_b> <salida.mp4> [--resultado <carpeta de cuadros>]
                                                   [--texto-resultado "..."]
Las pantallas son las carpetas de ``scan_capture.py --guardar-pantalla`` (un cuadro por toma simulada, a 10 por segundo). Necesita ffmpeg.
"""
import argparse, json, subprocess
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(); ap.add_argument("externa"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("salida"); ap.add_argument("--resultado", default=""); ap.add_argument("--texto-resultado", default=""); ap.add_argument("--pieza", default="", help="conjunto_gt.json de la cara 1, para señalar la pieza pegada a la herramienta"); ap.add_argument("--solo", type=int, nargs="*", default=None, help="guardar solo estos cuadros como imágenes")
A = ap.parse_args(); X = Path(A.externa); G = json.loads((X / "guion.json").read_text()); FPS, SEG = G["fps"], G["segmentos"]; ends = np.cumsum([s[1] for s in SEG])
LET = {int(k): v for f in X.glob("letras_*.json") for k, v in json.loads(f.read_text()).items()}; PAN = {"cara1": sorted(Path(A.a).glob("*.jpg")), "cara2": sorted(Path(A.b).glob("*.jpg"))}
F = lambda size, bold=True: ImageFont.truetype("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf", size)
TITLE = {"hoja": "1. Arma la pieza de unión", "recortar": "1. Arma la pieza de unión", "placa": "1. Arma la pieza de unión", "doblar": "1. Arma la pieza de unión", "girar": "1. Arma la pieza de unión", "pegar": "2. Pégala en la herramienta",
         "inicio": "3. Escanea la primera cara", "cara1": "3. Escanea la primera cara", "voltear": "4. Da vuelta la herramienta", "cara2": "5. Escanea la segunda cara"}


def piece_px():
    """Centro de la pieza en la vista cercana de la herramienta (la misma cámara que E_TOOL de video_escaneo.py)."""
    g = json.loads(Path(A.pieza).read_text()); P = (np.diag([1.0, -1.0, -1.0, 1.0]) @ np.array(g["T_board_conjunto"]) @ np.array(g["T_conjunto_marcador"]["0"]))[:3, 3]
    c = np.array([0.162, -0.126, 0.0]); eye, tgt = c + [0.10, -0.36, 0.34], c + [0.0, 0.01, 0.045]; f = (tgt - eye) / np.linalg.norm(tgt - eye); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); q = P - eye
    return 960 + 1920 * (q @ r) / (q @ f), 540 - 1920 * (q @ np.cross(r, f)) / (q @ f)


def ring(d, dx=0, dy=0):
    """Óvalo y rótulo sobre la pieza pegada."""
    x, y = piece_px(); x, y = x + dx, y + dy; d.ellipse([x - 120, y - 78, x + 120, y + 78], outline=(255, 150, 0), width=9); d.rounded_rectangle([x - 190, y - 172, x + 190, y - 100], 14, fill=(255, 190, 60)); d.text((x, y - 136), "pieza de unión", font=F(46), fill=(20, 20, 20), anchor="mm")


def wrap(d, text, font, width):
    rows, row = [], ""
    for w in text.split():
        if row and d.textlength(f"{row} {w}", font=font) > width: rows.append(row); row = w
        else: row = f"{row} {w}".strip()
    return rows + [row]


def panel(face, i, pause=False):
    P = PAN[face]; im = cv2.imread(str(P[min(max(i, 0), len(P) - 1)]))
    if face == "cara2": im[682:718, 8:100] = 30; cv2.putText(im, "cara 2", (16, 707), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)      # la captura simulada fue otra corrida
    if pause: im[:52] = 40; cv2.putText(im, "PAUSA: da vuelta la herramienta y aprieta P", (16, 37), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 140, 255), 3, cv2.LINE_AA)
    return cv2.resize(im, (856, 722), interpolation=cv2.INTER_AREA)


def side(left, right, title, text):
    """Vista externa a la izquierda; a la derecha, la ventana del programa y el texto."""
    out = np.full((1080, 1920, 3), 24, np.uint8); out[:, :1064] = left; out[:722, 1064:] = right; im = Image.fromarray(out[..., ::-1]); d = ImageDraw.Draw(im); y = 752
    d.text((1096, y), title, font=F(40), fill=(255, 190, 60)); y += 66
    for r in wrap(d, text, F(36, False), 790): d.text((1096, y), r, font=F(36, False), fill=(240, 240, 240)); y += 48
    return np.asarray(im)[..., ::-1]


def make(j):
    t = j / FPS; i = int(np.searchsorted(ends, t, side="right"))
    if i >= len(SEG):
        R = sorted(Path(A.resultado).glob("*.jpg")); return side(cv2.imread(str(R[min(j - int(ends[-1] * FPS), len(R) - 1)])), panel("cara2", 10 ** 9), "6. Resultado", A.texto_resultado)
    name, dur, vel, start, text = SEG[i]; u = (t - (ends[i] - dur)) / dur; ext = cv2.imread(str(X / f"ext_{j:05d}.jpg"))
    if name in ("inicio", "cara1", "voltear", "cara2"):
        if name == "voltear": right = panel("cara1", 10 ** 9, u > .06) if u < .8 else panel("cara2", 0)
        elif name == "cara2": right = panel("cara2", int((start + u * dur * vel) / G["duracion_escaneo_s"] * len(PAN["cara2"])))
        else: right = panel("cara1", int((start + u * dur * vel) * 10))
        return side(ext if ext.shape[1] == 1064 else ext[:, 428:1492], right, TITLE[name], text)
    im = Image.fromarray(ext[..., ::-1]); d = ImageDraw.Draw(im, "RGBA"); rows = wrap(d, text, F(42, False), 1780); h = 96 + 54 * len(rows); d.rectangle([0, 1080 - h, 1920, 1080], fill=(18, 18, 18, 215)); d.text((60, 1080 - h + 14), TITLE[name], font=F(38), fill=(255, 190, 60))
    for k, r in enumerate(rows): d.text((60, 1080 - h + 66 + 54 * k), r, font=F(42, False), fill=(245, 245, 245))
    if name == "pegar" and u > .66 and A.pieza: ring(d)
    for k, (x, y) in LET.get(j, {}).items():
        d.ellipse([x - 38, y - 38, x + 38, y + 38], fill=(255, 190, 60, 255)); d.text((x, y), k, font=F(52), fill=(20, 20, 20), anchor="mm")
    return np.asarray(im)[..., ::-1]


n = int(ends[-1] * FPS) + (len(list(Path(A.resultado).glob("*.jpg"))) if A.resultado else 0)
if A.solo is not None:
    for j in A.solo: cv2.imwrite(f"{A.salida}_{j:05d}.jpg", make(j))
else:
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", A.salida], stdin=subprocess.PIPE)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        for k in range(0, n, 64):
            for im in ex.map(make, range(k, min(k + 64, n))): ff.stdin.write(np.ascontiguousarray(im).tobytes())
    ff.stdin.close(); ff.wait(); print(A.salida, f"{n / FPS:.1f} s")
