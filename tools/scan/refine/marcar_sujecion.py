#!/usr/bin/env python3
"""Marca con dos clics por dónde toma la garra cada herramienta ya refinada, sobre el modelo visto desde arriba (como lo ve la garra al bajar).

    tools/scan/capture/run_capture.sh agarre datasets/scans/tijera_poda/refinado_v5 [otra_carpeta …]

Un clic por dedo: a un lado y al otro de la parte que se quiere tomar. La ventana dibuja la garra abierta, dónde tocaría cada dedo al cerrar y el ancho que queda, y avisa
si algo no entra. La garra se alinea sola con la parte elegida. La flecha muestra hacia dónde quedan las hojas, que el robot deja siempre adelante (arriba en la cámara): [F] la da vuelta. [R] repite, [ENTER] guarda y pasa a la siguiente, [S] la salta, [ESC] termina. Deja ``sujecion_marcada.json`` en cada carpeta; ``run_capture.sh agarre``
la pasa después a los USD con ``poner_sujecion.py``. También la deja en ``<herramienta>/sujecion.json``, en el tablero de la primera pasada, para que refine.py la use
si se rehace el modelo.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from vista_previa import Model  # noqa: E402

OPEN_M, PAD_M, THICK_M, TIP_M = 0.089, 0.020, 0.012, 0.010                  # garra AG1011: apertura, ancho y grosor de la yema; cuánto más arriba queda la punta abierta
DEEP_M = 0.025                                                              # lo que baja en una herramienta alta
VW, VH, TOP = 1250, 860, 96                                                 # ventana y franja de texto


class Marker:
    def __init__(self, folder: Path, title: str):
        self.folder, self.title, self.clicks, self.mouse, self.flip = folder, title, [], None, False
        m = Model(folder / "visual.obj", 0, folder / "textura.png")
        lo, hi = m.P.min(0), m.P.max(0)
        self.c, self.s = (lo + hi) / 2, max((hi[0] - lo[0] + 0.06) / VW, (hi[1] - lo[1] + 0.06) / VH)      # m por píxel, con 3 cm de aire
        x, y = self.c[0] + (np.arange(VW) + 0.5 - VW / 2) * self.s, self.c[1] - (np.arange(VH) + 0.5 - VH / 2) * self.s
        X, Y = np.meshgrid(x, y)
        ray = lambda z, d: np.concatenate([np.stack([X, Y, np.full_like(X, z)], -1), np.broadcast_to([0, 0, d], X.shape + (3,))], -1).astype(np.float32)
        a, b = m.cast(ray(hi[2] + 0.05, -1.0)), m.cast(ray(lo[2] - 0.05, 1.0))
        self.hit = np.isfinite(a["t_hit"].numpy())
        self.top = np.where(self.hit, hi[2] + 0.05 - a["t_hit"].numpy(), np.nan)
        self.bot = np.where(self.hit, lo[2] - 0.05 + b["t_hit"].numpy(), np.nan)
        img = np.full((VH, VW, 3), 236.0)
        tri, w = a["primitive_ids"].numpy()[self.hit], a["primitive_uvs"].numpy()[self.hit]
        uv = m.uv[tri]
        uv = uv[:, 0] * (1 - w.sum(1))[:, None] + uv[:, 1] * w[:, :1] + uv[:, 2] * w[:, 1:]
        n = m.tex.shape[0]
        shade = 0.72 + 0.28 * np.abs(a["primitive_normals"].numpy()[self.hit][:, 2:])
        img[self.hit] = m.tex[np.clip((n - uv[:, 1] * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)] * shade
        self.img = img.clip(0, 255).astype(np.uint8)
        f = folder / "refinado.json"
        g = json.loads(f.read_text()).get("punto_de_sujecion") if f.exists() else None
        self.old = (np.array(g["centro"][:2]), 2 * math.atan2(g["quat_wxyz"][3], g["quat_wxyz"][0])) if g else None

    def px(self, p):
        return int(round((p[0] - self.c[0]) / self.s + VW / 2)), int(round((self.c[1] - p[1]) / self.s + VH / 2))

    def m(self, u, v):
        return np.array([self.c[0] + (u + 0.5 - VW / 2) * self.s, self.c[1] - (v + 0.5 - VH / 2) * self.s])

    def square(self, c, d):
        """Dirección de cierre perpendicular a la parte: con los clics a ojo quedaba girada 5–7° y la garra torcía la herramienta antes de sujetarla. Solo corrige hasta 12°."""
        v, u = np.nonzero(self.hit)
        P = np.stack([self.c[0] + (u + 0.5 - VW / 2) * self.s, self.c[1] - (v + 0.5 - VH / 2) * self.s], 1) - c
        h0 = h = math.atan2(d[1], d[0])
        for _ in range(3):
            n, e, a = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)]), []
            x, y = P @ n, P @ e
            k = (np.abs(y) < 0.012) & (np.abs(x) < OPEN_M / 2)
            for s in (1, -1):
                b = np.array([(o, (s * x[k & (np.abs(y - o) < 0.001)]).max()) for o in np.arange(-0.010, 0.0101, 0.002) if (k & (np.abs(y - o) < 0.001)).any()])
                if len(b) < 8:
                    return d
                a.append(s * np.polyfit(b[:, 0], b[:, 1], 1)[0])
            if abs(a[0] - a[1]) > 0.35:                                      # los dos lados no son paralelos: no hay una perpendicular
                return d
            h -= math.atan(sum(a) / 2)
        return np.array([math.cos(h), math.sin(h)]) if abs(h - h0) < math.radians(12) else d

    def grasp(self, p, q):
        """Dos clics -> dónde tocaría cada dedo al cerrar, el centro que resulta y los avisos."""
        d = self.square((p + q) / 2, (q - p) / max(np.linalg.norm(q - p), 1e-9))
        if d[0] < 0:
            d = -d
        c, e = (p + q) / 2, np.array([-d[1], d[0]])
        v, u = np.nonzero(self.hit)
        P = np.stack([self.c[0] + (u + 0.5 - VW / 2) * self.s, self.c[1] - (v + 0.5 - VH / 2) * self.s], 1) - c
        x, y = P @ d, P @ e
        band = np.abs(y) < PAD_M / 2
        k = band & (np.abs(x) < OPEN_M / 2)
        if k.sum() < 20:
            return None
        x0, x1 = float(x[k].min()), float(x[k].max())
        t, b = self.top[v[k], u[k]], self.bot[v[k], u[k]]
        zt, zb = float(np.percentile(t, 95)), float(np.percentile(b, 5))
        warn = []
        if x1 - x0 > OPEN_M - 0.005:
            warn.append("no entra en la garra (84 mm)")
        c2 = c + d * (x0 + x1) / 2                                           # la garra se centra sola en lo que toca
        zc = max((zt + zb) / 2, zt - DEEP_M)
        x2, tip = (P - (c2 - c)) @ d, zc + TIP_M - 0.002                     # abierta, la punta de los dedos queda más arriba que cerrada
        if (band & (np.abs(x2) > OPEN_M / 2 - 0.001) & (np.abs(x2) < OPEN_M / 2 + THICK_M) & (self.top[v, u] > tip)).sum() > 15:
            warn.append("un dedo abierto cae encima de la herramienta")
        front = 1 if (y.max() >= -y.min()) != self.flip else -1               # el eje y del agarre va hacia las hojas: por defecto, el lado más largo
        return {"centro": [float(c2[0]), float(c2[1]), zc], "cierre_deg": math.degrees(math.atan2(front * d[1], front * d[0])), "ancho_m": x1 - x0, "avisos": warn}

    def draw_gripper(self, im, c, deg, width, color, opened=True):
        d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        e = np.array([-d[1], d[0]])
        for sgn in (-1, 1):
            for gap, col, t in (((OPEN_M / 2, (150, 150, 150), 1),) if opened else ()) + ((width / 2, color, 3),):
                box = [c + sgn * d * (gap + a) + e * b for a, b in ((0, -PAD_M / 2), (THICK_M, -PAD_M / 2), (THICK_M, PAD_M / 2), (0, PAD_M / 2))]
                cv2.polylines(im, [np.array([self.px(p) for p in box], np.int32)], True, col, t, cv2.LINE_AA)
        cv2.line(im, self.px(c - d * width / 2), self.px(c + d * width / 2), color, 1, cv2.LINE_AA)
        cv2.drawMarker(im, self.px(c), color, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
        cv2.arrowedLine(im, self.px(c + 0.014 * e), self.px(c + 0.060 * e), color, 3, cv2.LINE_AA, tipLength=0.25)

    def view(self):
        im, g = self.img.copy(), None
        msg, col = "Clic en un lado de la parte que toma la garra", (60, 60, 60)
        if self.old and not self.clicks:
            self.draw_gripper(im, self.old[0], math.degrees(self.old[1]), 0.05, (190, 120, 0), opened=False)
        pts = self.clicks + ([self.mouse] if len(self.clicks) == 1 and self.mouse is not None else [])
        if len(pts) == 2 and np.linalg.norm(pts[0] - pts[1]) > 0.004:
            g = self.grasp(*pts)
            if g:
                col = (0, 0, 220) if g["avisos"] else (0, 150, 0)
                self.draw_gripper(im, np.array(g["centro"][:2]), g["cierre_deg"], g["ancho_m"], col)
                msg = f"{1000 * g['ancho_m']:.0f} mm entre los dedos" + (": " + "; ".join(g["avisos"]) if g["avisos"] else "")
            else:
                msg, col = "ahi no hay herramienta", (0, 0, 220)
        for p in self.clicks:
            cv2.circle(im, self.px(p), 5, (255, 0, 160), -1, cv2.LINE_AA)
        if len(self.clicks) == 1:
            msg += "   |   ahora clic en el otro lado"
        elif len(self.clicks) == 2:
            msg += "   |   ENTER = guardar,  R = repetir,  F = dar vuelta la flecha (hojas)"
        bar = np.full((TOP, VW, 3), 255, np.uint8)
        cv2.putText(bar, self.title, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 40), 2, cv2.LINE_AA)
        cv2.putText(bar, "S = saltar   ESC = salir", (VW - 330, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 120), 1, cv2.LINE_AA)
        cv2.putText(bar, msg, (16, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2, cv2.LINE_AA)
        n = int(0.02 / self.s)
        cv2.line(im, (20, VH - 24), (20 + n, VH - 24), (90, 90, 90), 3)
        cv2.putText(im, "2 cm", (26 + n, VH - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1, cv2.LINE_AA)
        return np.vstack([bar, im]), g


def save(f, g):
    (f / "sujecion_marcada.json").write_text(json.dumps(g, indent=1, ensure_ascii=False))
    T, a = np.linalg.inv(np.array(json.loads((f / "marcos.json").read_text())["T_herramienta_tableroA"])), math.radians(g["cierre_deg"])
    (f.parent / "sujecion.json").write_text(json.dumps({"centro_m": (T[:3, :3] @ g["centro"] + T[:3, 3]).tolist(), "eje_cierre": (T[:3, :3] @ [math.cos(a), math.sin(a), 0]).tolist(),
                                                        "ancho_m": g["ancho_m"], "supera_apertura": g["ancho_m"] > OPEN_M - 0.005, "marcado_en": f.name}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("carpetas", type=Path, nargs="+", help="salidas de refine.py")
    ap.add_argument("--clics", type=float, nargs=4, help="prueba sin ventana: x1 y1 x2 y2 (m, marco de la herramienta); guarda la vista en sujecion_prueba.jpg")
    a = ap.parse_args()
    names = {"tijera_poda": "Tijera de poda roja", "tijera_fruta": "Tijera naranja", "recolector": "Recolector", "rociador": "Rociador", "hoz": "Hoz"}
    for i, f in enumerate(a.carpetas):
        m = Marker(f, f"{names.get(f.resolve().parent.name, f.name)}  ({i + 1} de {len(a.carpetas)})")
        if a.clics:
            m.clicks = [np.array(a.clics[:2]), np.array(a.clics[2:])]
            im, g = m.view()
            cv2.imwrite(str(f / "sujecion_prueba.jpg"), im)
            print(f, json.dumps(g))
            continue

        def mouse(ev, x, y, *_):
            if y < TOP:
                return
            m.mouse = m.m(x, y - TOP)
            if ev == cv2.EVENT_LBUTTONDOWN and len(m.clicks) < 2:
                m.clicks.append(m.mouse)
        cv2.namedWindow("agarre", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("agarre", mouse)
        while True:
            im, g = m.view()
            cv2.imshow("agarre", im)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("r"), ord("R")):
                m.clicks, m.flip = [], False
            elif k in (ord("f"), ord("F")):
                m.flip = not m.flip
            elif k in (13, 10) and len(m.clicks) == 2 and g:
                save(f, g)
                cv2.imwrite(str(f / "sujecion.jpg"), im)
                print(f"[agarre] {f}: {1000 * g['ancho_m']:.1f} mm, centro {np.round(g['centro'], 4).tolist()}, cierre {g['cierre_deg']:.0f} grados {g['avisos'] or ''}", flush=True)
                break
            elif k in (ord("s"), ord("S")):
                break
            elif k == 27:
                return


if __name__ == "__main__":
    main()
