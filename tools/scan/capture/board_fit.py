#!/usr/bin/env python3
"""Mapa real del tablero y lente de la cámara, ajustados con muchas vistas a la vez (ajuste de haces).

La pose de cada toma suponía una hoja plana, una impresión exacta, un lente sin distorsión (es lo que informa la D435i) y una cámara inmóvil. Medido con la hoja
sobre el mantel y 90 vistas (2026-12-30), en puntos que el ajuste no usó: 1,95 px de error suponiendo todo eso y 0,44 px con cada cosa en su lugar:
  - el lente: focal, centro y distorsión (hasta ~6 px a media imagen);
  - la hoja: cada esquina con su posición en 3D (ondas de 1–3 mm y corrimientos de impresión de ~0,1 mm);
  - el obturador rodante: la cámara avanza un poco mientras se leen las filas de la imagen.

    run_capture.sh calib                       # en vivo, tablero VACÍO: junta las vistas y ajusta (datasets/scans/_calibracion/<fecha>/calibracion.json)
    python3 board_fit.py fit <carpeta>         # repite el ajuste con las fotos guardadas
    python3 board_fit.py pass <pasada> ...     # corrige las poses de pasadas de escaneo con sus propias fotos
    python3 board_fit.py prueba                # con datos inventados de verdad conocida

``scan_capture.py`` usa la última calibración. ``pass`` no toca lo capturado: escribe ``<pasada>/correccion/`` (``frames.json`` y ``lente.json``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):                      # con todos los hilos, el ajuste tarda 20 veces más
    os.environ.setdefault(_k, "4")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scan_core import Board, FacePiece, K_of  # noqa: E402

REPO = HERE.parents[2]
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)
SL = np.array([0.01, 15.0, 15.0, 0.2, 0.4, 0.002, 0.002])                   # lente, desviación previa: focal (relativa), centro (px), k1, k2, p1, p2
# Avance de la cámara mientras se lee la imagen, desviación previa (rad y m). Elegido con la pieza de unión, que no entra en el ajuste (2026-12-30, tijera real,
# 43 tomas): error de la pieza 1,46 px con 5 mrad y 4 mm, 1,02 sin admitir avance y 0,59 (0,17 mm) con estos
STW = np.array([0.002] * 3 + [0.0002] * 3)


def nominal(board: Board):
    """Puntos del tablero tal como se imprimió: 48 esquinas y después 4 por marcador."""
    return np.concatenate([board.corners3d, *[board.markers3d[i] for i in sorted(board.markers3d)]]).astype(np.float64)


def detect(board: Board, gray, min_markers=6):
    """-> (índices en ``nominal``, puntos en la imagen n x 2) de esquinas y marcadores enteros, o None."""
    cc, ci, mc, mi = board.detector.detectBoard(gray)
    ids = [] if mi is None else [(k, int(i)) for k, i in enumerate(mi.ravel()) if int(i) in board.markers3d]
    if len(ids) < min_markers:
        return None
    n = len(board.corners3d)
    q = np.concatenate([mc[k].reshape(4, 1, 2) for k, _ in ids]).astype(np.float32)
    img, idx = [cv2.cornerSubPix(gray, q, (4, 4), (-1, -1), CRIT).reshape(-1, 2)], [np.concatenate([n + 4 * i + np.arange(4) for _, i in ids])]
    if ci is not None and len(ci):
        img.append(cc.reshape(-1, 2))
        idx.append(ci.ravel())
    return np.concatenate(idx).astype(int), np.concatenate(img).astype(np.float64)


def lens_KD(K0, L):
    return (np.array([[K0[0, 0] * (1 + L[0]), 0, K0[0, 2] + L[1]], [0, K0[1, 1] * (1 + L[0]), K0[1, 2] + L[2]], [0, 0, 1]]), np.array([L[3], L[4], L[5], L[6], 0.0]))


def fit(views, P0, K0, height, L0=None, sP=(1e-4, 1e-4, 3e-3), sL=SL, sT=STW, iters=22, hold=0.0, seed=0):
    """``views``: lista de (índices, puntos). ``P0``: mapa de partida (n x 3) y ``sP`` su desviación (m). ``hold``: fracción de puntos que se apartan para medir.
    -> dict con mapa ``P``, lente ``L``, poses (rv, tv) en la fila central, avance por imagen y errores."""
    V, NP = len(views), len(P0)
    P, L_ref = np.array(P0, float), np.zeros(7) if L0 is None else np.array(L0, float)
    L, sP, sL, sT = L_ref.copy(), np.broadcast_to(np.asarray(sP, float), (NP, 3)), np.maximum(sL, 1e-9), np.maximum(sT, 1e-9)
    rng = np.random.default_rng(seed)
    test = [rng.random(len(i)) < hold for i, _ in views]
    K, D = lens_KD(K0, L)
    poses, tw = [], np.zeros((V, 6))
    for i, q in views:
        _, rv, tv = cv2.solvePnP(P[i], q, K, D)
        poses.append(np.r_[rv.ravel(), tv.ravel()])
    m, N, noise = 12 * V, 12 * V + 3 * NP + 7, 2.0

    def project(k):
        K, D = lens_KD(K0, L)
        i, q = views[k]
        p, J = cv2.projectPoints(P[i], poses[k][:3], poses[k][3:], K, D)
        row = np.repeat((q[:, 1] - height / 2) / height, 2)[:, None]
        return p.reshape(-1, 2) + ((J[:, :6] * row) @ tw[k]).reshape(-1, 2), J, row, K

    for it in range(iters):
        H, g, seen = np.zeros((N, N)), np.zeros(N), []
        for k, (i, q) in enumerate(views):
            p, J, row, K = project(k)
            e, n = q - p, len(i)
            r = np.linalg.norm(e, axis=1)
            seen.append(r[~test[k]])
            w1 = np.minimum(1.0, 2.5 * noise / np.maximum(r, 1e-9)) * (r < 8 * noise + 0.5) * ~test[k]          # Huber y corte
            wt = np.repeat(w1, 2)
            Jl = np.c_[J[:, 6:7] * K0[0, 0] + J[:, 7:8] * K0[1, 1], J[:, 8:14]]
            A = np.c_[J[:, :6], J[:, :6] * row, Jl]
            JX = (J[:, 3:6] @ cv2.Rodrigues(poses[k][:3])[0]).reshape(n, 2, 3)                                  # respecto del punto del tablero
            c = np.r_[12 * k:12 * k + 12, N - 7:N]
            H[np.ix_(c, c)] += (A.T * wt) @ A
            g[c] += (A.T * wt) @ e.ravel()
            pt = (m + 3 * i[:, None] + np.arange(3))                                                            # n x 3
            H[pt[:, :, None], pt[:, None, :]] += np.einsum("nai,naj,n->nij", JX, JX, w1)
            g[pt] += np.einsum("nai,na,n->ni", JX, e, w1)
            C = np.einsum("nai,naj,n->nij", JX, A.reshape(n, 2, -1), w1)
            H[pt[:, :, None], c[None, None, :]] += C
            H[c[None, None, :], pt[:, :, None]] += C
        H /= noise ** 2
        g /= noise ** 2
        prior = np.r_[np.tile(np.r_[np.zeros(6), 1 / sT ** 2], V), (1 / sP ** 2).ravel(), 1 / sL ** 2]
        g -= prior * np.r_[np.c_[np.zeros((V, 6)), tw].ravel(), (P - P0).ravel(), L - L_ref]
        A = H + np.diag(prior)
        s = 1 / np.sqrt(np.maximum(np.diag(A), 1e-12))
        x = s * np.linalg.solve(A * s[:, None] * s, g * s)
        for k in range(V):
            poses[k] = poses[k] + x[12 * k:12 * k + 6]
            tw[k] += x[12 * k + 6:12 * k + 12]
        P += x[m:m + 3 * NP].reshape(-1, 3)
        L = L + x[-7:]
        noise = max(0.08, float(np.median(np.concatenate(seen))) / 1.18)
        if it > 8 and np.abs(x[m:m + 3 * NP]).max() < 2e-6:
            break
    rms = lambda r: float(np.sqrt(np.mean(r ** 2))) if len(r) else math.nan
    res = [np.linalg.norm(q - project(k)[0], axis=1) for k, (_, q) in enumerate(views)]
    return {"P": P, "L": L, "poses": [(p[:3], p[3:]) for p in poses], "avance": tw, "error_px": [rms(r[~t]) for r, t in zip(res, test)],
            "aparte_px": [rms(r[t]) for r, t in zip(res, test)] if hold else None}


def locate(view, P, K, D, height, sT=STW, iters=12):
    """Una foto sola, con el mapa y el lente ya conocidos: pose en la fila central y avance durante la lectura. -> (rv, tv, avance, error px)."""
    i, q = view
    _, rv, tv = cv2.solvePnP(P[i], q, K, D)
    x, tw, noise = np.r_[rv.ravel(), tv.ravel()], np.zeros(6), 1.5
    for _ in range(iters):
        p, J, row = project(P[i], x, tw, q[:, 1], height, K, D)
        e = q - p
        r = np.linalg.norm(e, axis=1)
        w = np.repeat(np.minimum(1.0, 2.5 * noise / np.maximum(r, 1e-9)) * (r < 8 * noise + 0.5), 2) / noise ** 2
        A = np.c_[J, J * row]
        H, g = (A.T * w) @ A, (A.T * w) @ e.ravel()
        H[range(6, 12), range(6, 12)] += 1 / sT ** 2
        g[6:] -= tw / sT ** 2
        if not (np.diag(H) > 0).all():                                       # ningún punto concuerda: foto movida o mal leída
            return x[:3], x[3:], tw, math.inf
        s = 1 / np.sqrt(np.diag(H))
        d = s * np.linalg.solve(H * s[:, None] * s, g * s)
        x, tw, noise = x + d[:6], tw + d[6:], max(0.15, float(np.median(r)) / 1.18)
        if np.abs(d).max() < 1e-7:
            break
    e = q - project(P[i], x, tw, q[:, 1], height, K, D)[0]
    return x[:3], x[3:], tw, float(np.sqrt(np.mean(np.sum(e ** 2, 1))))


def T_board_cam(rv, tv):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(np.asarray(rv, float))[0], np.ravel(tv)
    return np.linalg.inv(T)


def flat_error(views, P, K, D=None):
    out = []
    for i, q in views:
        _, rv, tv = cv2.solvePnP(P[i], q, K, D)
        out.append(float(np.sqrt(np.mean(np.sum((q - cv2.projectPoints(P[i], rv, tv, K, D)[0].reshape(-1, 2)) ** 2, 1)))))
    return out


def fit_and_save(views, board, K, height, out: Path):
    P0 = nominal(board)
    print(f"\n{len(views)} vistas. Hoja plana y lente de fábrica: error {np.median(flat_error(views, P0, K)):.2f} px (máx {max(flat_error(views, P0, K)):.2f})", flush=True)
    t = fit(views, P0, K, height, hold=0.2)
    print(f"todo ajustado: {np.median(t['error_px']):.2f} px; en puntos que no usó: {np.median(t['aparte_px']):.2f} px (peor vista {max(t['aparte_px']):.2f})", flush=True)
    r = fit(views, P0, K, height)
    L, d = r["L"], 1000 * (r["P"] - P0)
    Kt, D = lens_KD(K, L)
    live = flat_error(views, r["P"], Kt, D)
    print(f"en vivo, sin el obturador rodante: {np.median(live):.2f} px (p90 {np.percentile(live, 90):.2f})")
    print(f"lente: focal {100 * L[0]:+.2f} %, centro {L[1]:+.1f} {L[2]:+.1f} px, k1 {L[3]:+.3f}, k2 {L[4]:+.3f}, p1 {L[5]:+.4f}, p2 {L[6]:+.4f}")
    print(f"hoja: de {-d[:, 2].max():+.1f} a {-d[:, 2].min():+.1f} mm de alto; corrimiento en el plano {np.linalg.norm(d[:, :2], axis=1).mean():.2f} mm en promedio", flush=True)
    out.write_text(json.dumps({"K": Kt.tolist(), "D": D.tolist(), "lente": L.tolist(), "puntos_m": r["P"].tolist(), "K_fabrica": K.tolist(), "vistas": len(views),
                               "error_px_antes": float(np.median(flat_error(views, P0, K))), "error_px": float(np.median(r["error_px"])),
                               "error_px_puntos_aparte": float(np.median(t["aparte_px"])), "error_px_en_vivo": float(np.median(live))}, indent=1))
    print("escrito", out, flush=True)
    return r


def collect(board, a):
    """En vivo, con el tablero vacío: junta vistas quietas y variadas, y al terminar ajusta."""
    from scan_core import Coverage, rot_angle_deg, sharpness
    from sources import RosSource
    src = RosSource(a.camera_ns)
    Kc, Kd = src.intrinsics()
    K = np.array([[Kc["fx"], 0, Kc["cx"]], [0, Kc["fy"], Kc["cy"]], [0, 0, 1]], float)
    out = Path(a.out_root) / time.strftime("%Y-%m-%d_%H%M%S")
    (out / "color").mkdir(parents=True)
    (out / "intrinsics.json").write_text(json.dumps({"color": Kc, "depth": Kd}, indent=1))
    cov = Coverage(board.center, sectors=(8, 8, 4, 1), elev_edges=(15, 35, 55, 75, 90))
    keys, views, prev, shot, hist, win, P0 = [], [], None, -9.0, [], "Calibrar tablero", nominal(board)
    if not a.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 800)
    for fr in src:
        gray = cv2.cvtColor(fr.color, cv2.COLOR_BGR2GRAY)
        d, msg, ok, T = detect(board, gray, 8), "", False, None
        if d is None:
            msg, prev = "SE VEN POCOS MARCADORES: aleja la camara", None
        else:
            _, rv, tv = cv2.solvePnP(P0[d[0]], d[1], K, None)
            T = T_board_cam(rv.ravel(), tv.ravel())
            dist = float(np.linalg.norm(T[:3, 3] - board.center))
            sp, rs = (9, 99) if prev is None or fr.t <= prev[0] else (np.linalg.norm(T[:3, 3] - prev[1][:3, 3]) / (fr.t - prev[0]), rot_angle_deg(T[:3, :3], prev[1][:3, :3]) / (fr.t - prev[0]))
            prev = (fr.t, T)
            hist = (hist + [sharpness(gray)])[-200:]
            if not 0.24 < dist < 0.58:
                msg = "MUY CERCA" if dist <= 0.24 else "MUY LEJOS: acercate a unos 40 cm"
            elif sp > 0.04 or rs > 10:
                msg = "MOVIENDO: detente un instante"
            elif hist[-1] < 0.6 * np.median(hist):
                msg = "BORROSA"
            elif any(np.linalg.norm(k[:3, 3] - T[:3, 3]) < 0.05 and rot_angle_deg(k[:3, :3], T[:3, :3]) < 9 for k in keys):
                msg = "ESTA VISTA YA ESTA: avanza"
            else:
                ok = True
        if ok:
            cv2.imwrite(str(out / "color" / f"{len(keys):05d}.png"), fr.color)
            keys.append(T); views.append(d); cov.add(T)
            shot = fr.t
            print(f"\avista {len(keys)}", flush=True)
        done = len(keys) >= a.vistas and cov.fraction(1) >= 0.75
        if not a.headless:
            v = cv2.resize(fr.color, (1280, 720), interpolation=cv2.INTER_AREA)
            if fr.t - shot < 0.4:
                msg = "TOMADA: avanza"
                cv2.rectangle(v, (0, 0), (1279, 719), (0, 220, 0), 14)
            v[:52] = (v[:52] * 0.35).astype(np.uint8)
            cv2.putText(v, f"{msg}   {len(keys)} de {a.vistas}", (16, 37), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 0) if fr.t - shot < 0.4 else (0, 180, 255), 3, cv2.LINE_AA)
            v[-240:, -240:] = cov.image(240)
            v[-40:, :-240] = (v[-40:, :-240] * 0.35).astype(np.uint8)
            cv2.putText(v, "Tablero VACIO. Da la vuelta mirandolo desde todos los lados: bajo, en diagonal y desde arriba.  Q: terminar", (16, 707), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(win, v)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        if done or len(keys) >= 3 * a.vistas:
            break
    if not a.headless:
        cv2.destroyAllWindows()
    if len(views) < 12:
        print(f"solo {len(views)} vistas: hacen falta 12 o más; no se ajustó", flush=True)
        return
    fit_and_save(views, board, K, Kc["h"], out / "calibracion.json")


def load_views(folder: Path, board, min_markers=6):
    Kc = json.loads((folder / "intrinsics.json").read_text())["color"]
    from concurrent.futures import ThreadPoolExecutor
    names, views, files, local = [], [], sorted((folder / "color").glob("*.png")), __import__("threading").local()

    def look(f):
        if not hasattr(local, "board"):                                    # el detector no se comparte entre hilos
            local.board = Board(board.squares_x, board.squares_y, board.square, board.marker, board.dictionary)
        return detect(local.board, cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), min_markers)
    with ThreadPoolExecutor(8) as pool:
        for f, d in zip(files, pool.map(look, files)):
            if d is not None:
                names.append(int(f.stem))
                views.append(d)
    return Kc, names, views


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("modo", choices=("live", "fit", "pass", "prueba"))
    ap.add_argument("carpeta", nargs="*", type=Path)
    ap.add_argument("--calib", type=Path, help="con pass: por defecto, la calibracion.json de cada pasada")
    ap.add_argument("--board", default=str(REPO / "visuomotor_bringup/config/realsense/charuco_board.yaml"))
    ap.add_argument("--camera-ns", default="/camera/camera")
    ap.add_argument("--out-root", default=str(REPO / "datasets/scans/_calibracion"))
    ap.add_argument("--vistas", type=int, default=30)
    ap.add_argument("--headless", action="store_true")
    a = ap.parse_args()
    board = Board.from_yaml(a.board)
    if a.modo == "prueba":
        prueba(board)
    elif a.modo == "fit":
        Kc, _, views = load_views(a.carpeta[0], board)
        fit_and_save(views, board, K_of(Kc), Kc["h"], a.carpeta[0] / "calibracion.json")
    elif a.modo == "pass":
        for d in a.carpeta:
            correct_pass(d, board, a.calib)
    else:
        collect(board, a)
        sys.stdout.flush()
        os._exit(0)                                                        # el hilo de rclpy no termina solo


def project(P, pose, tw, rows, height, K, D):
    """Proyección con el lente real y la pose del instante en que se leyó cada fila."""
    p, J = cv2.projectPoints(np.asarray(P, float), pose[:3], pose[3:], K, D)
    row = np.repeat((rows - height / 2) / height, 2)[:, None]
    return p.reshape(-1, 2) + ((J[:, :6] * row) @ tw).reshape(-1, 2), J[:, :6], row


def fit_piece(piece: FacePiece, seen: list, height, K, D):
    """Pose de un marcador de la pieza (rígido) con sus esquinas en todas las tomas a la vez. ``seen``: lista de (esquinas 4 x 2, pose, avance).
    -> (T_tablero_marcador, error px, error equivalente en mm, corrimiento en mm entre la primera y la segunda mitad de las tomas, lado impreso en m)."""
    def solve(rows, size):
        c, pose, tw = rows[len(rows) // 2]
        obj = piece.obj * size / piece.size
        _, rv, tv = cv2.solvePnP(obj, c, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
        x = T_board_cam(pose[:3], pose[3:]) @ M
        noise = 1.0
        for _ in range(30):
            H, g, r = np.zeros((6, 6)), np.zeros(6), []
            X = obj @ x[:3, :3].T + x[:3, 3]
            for c, pose, tw in rows:
                p, J, _ = project(X, pose, tw, c[:, 1], height, K, D)
                e = c - p
                n = np.linalg.norm(e, axis=1)
                r.append(n)
                w = np.repeat(np.minimum(1.0, 2.0 * noise / np.maximum(n, 1e-9)), 2)
                JX = (J[:, 3:6] @ cv2.Rodrigues(pose[:3])[0]).reshape(4, 2, 3)
                Q = X - x[:3, 3]
                S = np.array([[[0, q[2], -q[1]], [-q[2], 0, q[0]], [q[1], -q[0], 0]] for q in Q])
                A = np.concatenate([JX @ S, JX], 2).reshape(8, 6)                  # giro y traslación alrededor del marcador
                H += (A.T * w) @ A
                g += (A.T * w) @ e.ravel()
            d = np.linalg.solve(H + 1e-9 * np.eye(6), g)
            x[:3, :3] = cv2.Rodrigues(d[:3])[0] @ x[:3, :3]
            x[:3, 3] += d[3:]
            noise = max(0.1, float(np.median(np.concatenate(r))) / 1.18)
            if np.abs(d).max() < 1e-7:
                break
        z = np.median([np.linalg.norm(pose[3:]) for _, pose, _ in rows])
        px = float(np.sqrt(np.mean(np.concatenate(r) ** 2)))
        return x, px, 1000 * px * z / K[0, 0]

    size = min(piece.size * np.linspace(0.98, 1.01, 13), key=lambda s: solve(seen, s)[1])          # la impresora no respeta el tamaño exacto
    x, px, mm = solve(seen, size)
    half = len(seen) // 2
    drift = 1000 * float(np.linalg.norm(solve(seen[:half], size)[0][:3, 3] - solve(seen[half:], size)[0][:3, 3])) if half >= 4 else 0.0
    return x, px, mm, drift, size


def correct_pass(d: Path, board, calib: Path | None = None):
    """Poses, lente, pieza de unión y escala de la profundidad de una pasada, con sus propias fotos. Escribe ``<pasada>/correccion/``; no toca lo capturado."""
    from scan_core import DepthScaleEstimator
    meta, frames = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}, json.loads((d / "frames.json").read_text())
    Kc, names, views = load_views(d, board, 4)
    Kd, units = json.loads((d / "intrinsics.json").read_text())["depth"], json.loads((d / "intrinsics.json").read_text())["depth_units_m"]
    K0, h = K_of(Kc), Kc["h"]
    c = json.loads((calib or d / "calibracion.json").read_text())
    Pc, P0 = np.array(c["puntos_m"]), nominal(board)
    # con la herramienta encima, la hoja puede asentarse distinto: se deja mover en altura; el lente casi no
    some = [views[i] for i in np.unique(np.linspace(0, len(views) - 1, min(110, len(views))).astype(int))]      # alcanzan para el mapa y el lente
    prior = dict(L0=c["lente"], sP=(3e-5, 3e-5, 1e-3), sL=np.array([1e-3, 1.0, 1.0, 0.005, 0.01, 2e-4, 2e-4]))
    held = float(np.median(fit(some, Pc, K0, h, hold=0.15, **prior)["aparte_px"]))
    r = fit(some, Pc, K0, h, **prior)
    K, D = lens_KD(K0, r["L"])
    each = [locate(v, r["P"], K, D, h) for v in views]
    r.update(poses=[(a, b) for a, b, _, _ in each], avance=np.array([t for _, _, t, _ in each]), error_px=[e for *_, e in each])
    ok = {n: k for k, n in enumerate(names) if r["error_px"][k] < 1.5}
    piece, seen = FacePiece(), {}
    for n, k in ok.items():
        corners, ids, _ = piece.det.detectMarkers(cv2.imread(str(d / "color" / f"{n:05d}.png"), cv2.IMREAD_GRAYSCALE))
        for q, i in zip(corners, [] if ids is None else ids.ravel()):
            if int(i) in (piece.id_a, piece.id_b):
                seen.setdefault(int(i), []).append((q.reshape(4, 2).astype(float), np.r_[r["poses"][k][0], r["poses"][k][1]], r["avance"][k]))
    pieza = {}
    for i, rows in seen.items():
        if len(rows) >= 4:
            x, px, mm, drift, size = fit_piece(piece, rows, h, K, D)
            pieza[str(i)] = {"T": x.tolist(), "tomas": len(rows), "error_px": px, "dispersion_mm": mm, "corrimiento_mm": drift, "lado_mm": 1000 * size}
    # escala de la profundidad contra la hoja con su forma real
    m, size = 0.045, (board.squares_x * board.square, board.squares_y * board.square)
    est, out = DepthScaleEstimator(), []
    from scipy.interpolate import RBFInterpolator
    f = RBFInterpolator(P0[:, :2], r["P"][:, 2], smoothing=1e-9, neighbors=30)
    gx, gy = np.linspace(0, size[0], 33), np.linspace(0, size[1], 25)
    est.height = (gx, gy, f(np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)).reshape(33, 25))
    for fr in frames:
        k = ok.get(fr["i"])
        if k is None:
            continue
        T = T_board_cam(*r["poses"][k])
        old = np.linalg.norm(T[:3, 3] - np.array(fr["T_board_cam"])[:3, 3])
        out.append({**fr, "T_board_cam": T.tolist(), "pieza_T_board_marker": {}, "error_px": round(r["error_px"][k], 3), "corregido_mm": round(1000 * old, 2),
                    "avance_mm": round(1000 * float(np.linalg.norm(r["avance"][k][3:])), 2)})
        u = cv2.imread(str(d / "depth" / f"{fr['i']:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * units
        est.add(u, K_of(Kd), T, size, ((m, m), (size[0] - m, size[1] - m)))
    scale, dst = est.fit(), d / "correccion"
    # la cámara de profundidad respecto de la de color, y la escala con la superficie de la herramienta (depth_color.py)
    import depth_color
    rng, good = np.random.default_rng(0), [x for x in out if x["error_px"] < 0.8 and x["avance_mm"] < 0.8]
    good = [good[i] for i in np.unique(np.linspace(0, len(good) - 1, min(90, len(good))).astype(int))]
    pts = [depth_color.sample(cv2.imread(str(d / "depth" / f"{x['i']:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * units, K_of(Kd), np.array(x["T_board_cam"]), rng,
                              a=scale["factor"], b=scale["desplazamiento_m"]) for x in good]
    X, sa, sb, n0, n1 = depth_color.fit(pts, scale["factor"], scale["desplazamiento_m"])
    scale = {**scale, "factor": sa, "desplazamiento_m": sb}
    extr = {"T_color_profundidad": X.tolist(), "giro_deg": np.degrees(cv2.Rodrigues(X[:3, :3])[0].ravel()).round(3).tolist(), "tomas": len(good),
            "ruido_mm": [round(n0, 3), round(n1, 3)]}
    (dst / "extrinseca.json").parent.mkdir(exist_ok=True)
    (dst / "extrinseca.json").write_text(json.dumps(extr, indent=1))
    dst.mkdir(exist_ok=True)
    (dst / "frames.json").write_text(json.dumps(out, indent=1))
    (dst / "pieza.json").write_text(json.dumps(pieza, indent=1))
    (dst / "lente.json").write_text(json.dumps({"K": K.tolist(), "D": D.tolist(), "K_fabrica": K0.tolist(), "w": Kc["w"], "h": h, "lente": r["L"].tolist(), "puntos_m": r["P"].tolist()}, indent=1))
    sag = 1000 * (r["P"] - Pc)[:, 2]
    info = {"tomas": len(frames), "usadas": len(out), "error_px": round(float(np.median(r["error_px"])), 3), "error_px_puntos_aparte": round(held, 3),
            "pose_corregida_mm_mediana": round(float(np.median([x["corregido_mm"] for x in out])), 2), "hoja_cambio_mm": round(float(sag.std()), 2),
            "profundidad_color": {k: extr[k] for k in ("giro_deg", "ruido_mm")}, "escala_profundidad": scale, "escala_en_vivo": meta.get("escala_profundidad"), "pieza": {k: {q: round(v[q], 3) for q in ("tomas", "error_px", "dispersion_mm", "corrimiento_mm", "lado_mm")} for k, v in pieza.items()}}
    (dst / "informe.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(f"{d.name}: {json.dumps(info, ensure_ascii=False)}", flush=True)
    return info


def prueba(board, seed=0):
    """Datos inventados con verdad conocida: hoja ondulada con arrugas, lente con distorsión, cámara que avanza y ruido. ¿Cuánto mejora la pose en la herramienta?"""
    K, rng, P0 = np.array([[1365.2, 0, 964.5], [0, 1364.6, 573.1], [0, 0, 1.0]]), np.random.default_rng(seed), nominal(board)
    tool, u = board.center + [0, 0, -0.05], P0[:, :2] / P0[:, :2].max(0)
    for name, amp, k1, k2, mov, tapado in (("como la real", 1.5, 0.10, -0.20, 1.0, False), ("como la real, con la herramienta tapando", 1.5, 0.10, -0.20, 1.0, True), ("todo ideal", 0, 0, 0, 0, False)):
        P = P0 + amp / 1.5 * np.c_[rng.normal(0, 1e-4, (len(P0), 2)), 1e-3 * (1.5 * np.cos(5 * u[:, 0] + 1) * np.cos(3 * u[:, 1]) + rng.normal(0, 0.3, len(P0)))]
        views, truth, D = [], [], np.array([k1, k2, 0, 0, 0.0])
        while len(views) < (70 if tapado else 40):
            az, el, r = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(22, 80)), rng.uniform(0.28, 0.45)
            eye = tool + r * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), -math.sin(el)])
            f = tool + rng.normal(0, 0.01, 3) - eye
            f /= np.linalg.norm(f)
            x = np.cross(f, [math.cos(az + 0.3), math.sin(az + 0.3), 0.2])
            x /= np.linalg.norm(x)
            R = np.stack([x, np.cross(f, x), f])
            rv, tv, tw = cv2.Rodrigues(R)[0].ravel(), -R @ eye, mov * np.r_[rng.normal(0, 0.0015, 3), rng.normal(0, 0.0007, 3)]
            q = cv2.projectPoints(P, rv, tv, K, D)[0].reshape(-1, 2)
            for _ in range(3):                                              # cada punto, con la pose del instante en que se leyó su fila
                q = np.array([cv2.projectPoints(P[j:j + 1], rv + tw[:3] * (q[j, 1] - 540) / 1080, tv + tw[3:] * (q[j, 1] - 540) / 1080, K, D)[0].ravel() for j in range(len(P))]) if mov else q
            ok = (q > 5).all(1) & (q[:, 0] < 1915) & (q[:, 1] < 1075)
            if tapado:
                ok &= np.linalg.norm(P0[:, :2] - board.center[:2], axis=1) > rng.uniform(0.05, 0.09)
            if ok.sum() >= 24:
                views.append((np.flatnonzero(ok), q[ok] + rng.normal(0, 0.2, (ok.sum(), 2))))
                truth.append((rv, tv))
        # el marco del tablero es convencional: se alinea el mapa ajustado con el verdadero antes de comparar
        def tool_err(poses, Pm):
            a, b = Pm - Pm.mean(0), P - P.mean(0)
            U, _, Vt = np.linalg.svd(a.T @ b)
            Ra = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            G = np.eye(4)
            G[:3, :3], G[:3, 3] = Ra, P.mean(0) - Ra @ Pm.mean(0)
            e = np.array([1000 * np.linalg.norm((G @ T_board_cam(*p) @ np.linalg.inv(T_board_cam(*t)) @ np.r_[tool, 1])[:3] - tool) for p, t in zip(poses, truth)])
            return f"{np.median(e):.2f} mm mediana, {e.max():.2f} máx"
        flat = [cv2.solvePnP(P0[i], q, K, None)[1:] for i, q in views]
        t = time.time()
        r = fit(views, P0, K, 1080)
        print(f"{name} ({len(views)} vistas, {time.time() - t:.1f} s)\n  antes: {np.median(flat_error(views, P0, K)):.2f} px, en la herramienta {tool_err(flat, P0)}\n  ajustado: "
              f"{np.median(r['error_px']):.2f} px, en la herramienta {tool_err(r['poses'], r['P'])}; k1 {r['L'][3]:+.3f} k2 {r['L'][4]:+.3f} focal {100 * r['L'][0]:+.2f} %", flush=True)


if __name__ == "__main__":
    main()
