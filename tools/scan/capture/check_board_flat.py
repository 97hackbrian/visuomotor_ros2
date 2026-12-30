#!/usr/bin/env python3
"""¿Está plana la hoja del tablero? Lo muestra en vivo, para ir pegándola hasta que quede bien (run_capture.sh flat, con la cámara abierta).

La pose de cada toma supone un tablero plano. Una hoja apoyada sobre un mantel, o que estuvo enrollada, se curva varios milímetros y el programa de escaneo
rechaza todas las vistas (más de 1 px de error). Aquí cada marcador muestra cuánto sube (+, rojo) o baja (-, azul) respecto del plano medio, en mm: lo que
explicaría el desvío de sus esquinas en la imagen. El veredicto es el error que tendría el escaneo, a 35 cm. Mirar el tablero inclinado (~45°) y quieto: desde arriba la altura no se nota. Sirve con o sin la
herramienta encima. No guarda nada. Teclas: Q o Esc.
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_core import Board  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


def heights(board, gray, K):
    """-> (error rms en px, {marcador: (altura mm, centro en la imagen)}, inclinación de la vista en grados) o None si se ven menos de 8 marcadores."""
    _, _, mc, mi = board.detector.detectBoard(gray)
    if mi is None or len(mi) < 8:
        return None
    ids = [int(i) for i in mi.ravel()]
    obj = np.concatenate([board.markers3d[i] for i in ids])
    q = np.concatenate([m.reshape(4, 2) for m in mc]).astype(np.float32)
    q = cv2.cornerSubPix(gray, q.reshape(-1, 1, 2), (4, 4), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)).reshape(-1, 2)
    ok, rv, tv = cv2.solvePnP(obj, q, K, None)
    if not ok:
        return None
    p = cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2)
    up = cv2.projectPoints(obj - [0, 0, 0.001], rv, tv, K, None)[0].reshape(-1, 2) - p            # 1 mm hacia arriba (z del tablero mira hacia abajo)
    e = q - p
    h = ((e * up).sum(1) / np.maximum((up ** 2).sum(1), 1e-3)).reshape(-1, 4).mean(1)
    tilt = np.degrees(np.arccos(abs((cv2.Rodrigues(rv)[0].T @ (-(cv2.Rodrigues(rv)[0] @ board.center + tv.ravel()) / np.linalg.norm(cv2.Rodrigues(rv)[0] @ board.center + tv.ravel())))[2])))
    return float(np.sqrt((e ** 2).sum(1).mean())), {i: (float(v), q.reshape(-1, 4, 2)[k].mean(0)) for k, (i, v) in enumerate(zip(ids, h))}, float(tilt)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--board", default=str(REPO / "visuomotor_bringup/config/realsense/charuco_board.yaml"))
    ap.add_argument("--camera-ns", default="/camera/camera")
    ap.add_argument("--max-px", type=float, default=1.0, help="el límite de scan_capture.py")
    ap.add_argument("--image", nargs=2, metavar=("FOTO", "INTRINSECOS"), help="prueba sin cámara: imagen y su intrinsics.json")
    ap.add_argument("--save", default="", help="guarda aquí la última vista (JPG)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--segundos", type=float, default=0, help="termina solo")
    a = ap.parse_args()
    board = Board.from_yaml(a.board)
    if a.image:
        Kc = json.loads(Path(a.image[1]).read_text())["color"]
        colors = iter([cv2.imread(a.image[0])])
    else:
        from sources import RosSource
        src = RosSource(a.camera_ns)
        Kc, _ = src.intrinsics()
        colors = (f.color for f in src)
    K = np.array([[Kc["fx"], 0, Kc["cx"]], [0, Kc["fy"], Kc["cy"]], [0, 0, 1]], float)
    past, t0, shown = deque(maxlen=8), time.time(), 0.0
    if not a.headless:
        cv2.namedWindow("Tablero plano", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Tablero plano", 1280, 800)
    for im in colors:
        r = heights(board, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), K)
        v = im.copy()
        if r is None:
            text, color = "NO SE VE EL TABLERO: aleja la camara o destapalo", (0, 160, 255)
            past.clear()
        else:
            past.append(r)
            h = {i: float(np.median([x[1][i][0] for x in past if i in x[1]])) for i in r[1]}
            span = max(h.values()) - min(h.values())
            err = float(np.sqrt(np.mean(np.square(list(h.values()))))) / 1000 * np.sin(np.radians(45)) * K[0, 0] / 0.35      # el que tendría el escaneo: a 35 cm y 45°
            for i, (_, c) in r[1].items():
                k = min(1.0, abs(h[i]) / 2.0)
                col = (60, int(200 * (1 - k)), int(255 * k)) if h[i] > 0 else (int(255 * k), int(200 * (1 - k)), 60)
                x, y = int(c[0]), int(c[1])
                cv2.circle(v, (x, y), 34, col, -1, cv2.LINE_AA)
                cv2.putText(v, f"{h[i]:+.1f}", (x - 31, y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            if r[2] < 25:
                text, color = "INCLINA LA CAMARA unos 45 grados", (0, 160, 255)
            elif err <= 0.7 * a.max_px:
                text, color = f"PLANO: {span:.1f} mm entre lo mas alto y lo mas bajo", (60, 170, 40)
            elif err <= a.max_px:
                text, color = f"CASI: {span:.1f} mm entre lo mas alto y lo mas bajo", (0, 160, 255)
            else:
                text, color = f"CURVO: {span:.1f} mm entre lo mas alto y lo mas bajo. Pega los bordes rojos", (40, 40, 220)
            if time.time() - shown > 1.0 or a.image:
                shown = time.time()
                print(f"{time.strftime('%H:%M:%S')} {text} | escaneando a 35 cm daría {err:.2f} px (máximo {a.max_px:.1f}) | {len(h)} marcadores, vista a {r[2]:.0f} grados", flush=True)
        cv2.rectangle(v, (0, 0), (v.shape[1], 80), color, -1)
        cv2.putText(v, text, (24, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.rectangle(v, (0, v.shape[0] - 52), (v.shape[1], v.shape[0]), (30, 30, 30), -1)
        cv2.putText(v, "mm respecto del plano: rojo = levantado, azul = hundido, verde = bien.  Q: salir", (24, v.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        if a.save:
            cv2.imwrite(a.save, v)
        if not a.headless:
            cv2.imshow("Tablero plano", v)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty("Tablero plano", cv2.WND_PROP_VISIBLE) < 1:
                break
        if a.segundos and time.time() - t0 > a.segundos:
            break
    sys.stdout.flush()
    import os
    os._exit(0)                                                            # el hilo de rclpy no termina solo


if __name__ == "__main__":
    main()
