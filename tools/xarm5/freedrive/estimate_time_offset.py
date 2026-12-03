#!/usr/bin/env python3
"""Estima el desfase entre los sellos del robot y los de la cámara en episodios crudos de Free-Drive.

Compara la velocidad del TCP (lineal y angular, de los encoders) con el movimiento de la imagen (mediana de la magnitud
del flujo óptico Farneback a 128 px entre imágenes consecutivas, dividida por dt; ``--method diff`` usa la diferencia
media en gris) mediante correlación cruzada (ajuste con ganancia lineal en el tiempo, R^2) en una rejilla de 100 Hz con desfases en ±``--max-lag-s``.

Signo: el resultado es el valor a SUMAR a los sellos del robot (``build_freedrive_dataset.py --robot-time-offset-s``) para
alinearlos con los de la imagen. Si la imagen de sello t muestra la pose que tenía el robot en t - d, el resultado es +d.

Cómo usarlo: grabar en el piloto 3-5 episodios con giros de muñeca rápidos frente a la mesa (movimiento con textura visible
y velocidad variable) y correr
    python3 tools/xarm5/freedrive/estimate_time_offset.py --raw datasets/raw_freedrive/<crudo> [--out-dir <dir>]
Se reporta por episodio el desfase y el pico de correlación, y la mediana, el rango p10-p90 y n entre los episodios con pico
>= ``--min-peak``. Escribe ``time_offset.json`` y ``time_offset.png/.pdf`` (curvas de correlación e histograma).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_freedrive_dataset import from_robot_pose, rpy_to_quat  # noqa: E402


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    return np.convolve(x, np.ones(n) / n, mode="same")


def robot_speeds(t, pose):
    """Velocidad lineal [m/s] y angular [rad/s] del TCP en los instantes medios de las muestras del robot."""
    xyz = np.array([from_robot_pose(p)[0] for p in pose])
    q = np.array([rpy_to_quat(*from_robot_pose(p)[1]) for p in pose])
    dt = np.diff(t)
    lin = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / dt
    dot = np.abs(np.sum(q[1:] * q[:-1], axis=1))
    ang = 2.0 * np.arccos(np.clip(dot, 0.0, 1.0)) / dt
    return 0.5 * (t[1:] + t[:-1]), lin, ang


def image_motion(images, t, method: str, size: int, crop_top_frac: float):
    """Movimiento de la imagen por segundo entre imágenes consecutivas (px/s en la imagen reducida) en sus instantes medios."""
    grays = []
    for im in images:
        g = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
        grays.append(g[int(crop_top_frac * size):])
    m = np.zeros(len(grays) - 1)
    for k in range(len(grays) - 1):
        if method == "farneback":
            fl = cv2.calcOpticalFlowFarneback(grays[k], grays[k + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            m[k] = float(np.median(np.linalg.norm(fl, axis=2)))
        else:
            m[k] = float(np.abs(grays[k + 1].astype(np.float32) - grays[k].astype(np.float32)).mean())
    dt = np.diff(t)
    return 0.5 * (t[1:] + t[:-1]), m / np.maximum(dt, 1e-6)


def xcorr(t_grid, s_img, t_rob, s_rob, lags):
    """Ajuste de ``s_img(t) ~ (a + b t) * s_rob(t - lag) + c`` para cada lag (valor a sumar a los sellos del robot); devuelve
    el R^2 (en 0..1; con ganancia constante equivale al cuadrado de la correlación normalizada). La ganancia lineal en el
    tiempo absorbe el cambio de escala de la imagen al acercarse a la mesa (el mismo movimiento se ve menor o mayor), que
    sin ella corre el pico unas decenas de ms."""
    out = np.zeros(len(lags))
    y = s_img - s_img.mean()
    den = float(y @ y)
    tn = (t_grid - t_grid.mean()) / max(np.ptp(t_grid), 1e-9)
    for k, lag in enumerate(lags):
        b = np.interp(t_grid - lag, t_rob, s_rob)
        x = np.stack([b, b * tn, np.ones_like(b)], axis=1)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        r = y - x @ coef
        out[k] = max(0.0, 1.0 - float(r @ r) / den) if den > 1e-12 else 0.0
    return out


def peak(lags, c):
    """(lag, valor) del máximo con refinamiento parabólico."""
    i = int(np.argmax(c))
    lag = float(lags[i])
    if 0 < i < len(c) - 1:
        d = c[i - 1] - 2 * c[i] + c[i + 1]
        if abs(d) > 1e-12:
            lag += 0.5 * (c[i - 1] - c[i + 1]) / d * float(lags[1] - lags[0])
    return lag, float(c[i])


def estimate_episode(npz_path: Path, a) -> Optional[dict]:
    z = np.load(npz_path)
    t_r, pose = np.asarray(z["robot_stamp"], dtype=np.float64), np.asarray(z["robot_pose"], dtype=np.float64)
    keep = np.r_[True, np.diff(t_r) > 0]
    t_r, pose = t_r[keep], pose[keep]
    t_i = np.asarray(z["image_stamp"], dtype=np.float64)
    if len(t_r) < 10 or len(t_i) < 10:
        return None
    tm_r, lin, ang = robot_speeds(t_r, pose)
    w = max(1, int(round(a.smooth_s * 100)))
    t0, t1 = max(tm_r[0], t_i[0]) + a.max_lag_s, min(tm_r[-1], t_i[-1]) - a.max_lag_s
    if t1 - t0 < 1.0:
        return None
    grid = np.arange(t0, t1, 0.01)
    r100 = np.arange(tm_r[0], tm_r[-1], 0.01)
    lin100 = smooth(np.interp(r100, tm_r, lin), w)
    ang100 = smooth(np.interp(r100, tm_r, ang), w)
    tm_i, mot = image_motion(np.asarray(z["image"]), t_i, a.method, a.size, a.crop_top_frac)
    mot100 = smooth(np.interp(np.arange(tm_i[0], tm_i[-1], 0.01), tm_i, mot), w)
    t_m100 = np.arange(tm_i[0], tm_i[-1], 0.01)
    img_s = np.interp(grid, t_m100, mot100)
    lags = np.arange(-a.max_lag_s, a.max_lag_s + 1e-9, 0.005)
    # señal combinada: solo las componentes con movimiento real (si no, el ruido numérico de la otra domina tras normalizar)
    comb = np.zeros_like(lin100)
    for sig, thr in ((lin100, a.min_lin_m_s), (ang100, a.min_ang_rad_s)):
        if np.percentile(sig, 95) > thr:
            comb = comb + sig / np.percentile(sig, 95)
    if not comb.any():
        return None
    res = {"n_robot": int(len(t_r)), "n_images": int(len(t_i))}
    curves = {}
    for name, sig in (("comb", comb), ("lin", lin100), ("ang", ang100)):
        c = xcorr(grid, img_s, r100, sig, lags)
        lag, pk = peak(lags, c)
        res[name] = {"offset_s": lag, "peak": pk}
        curves[name] = c
    res["offset_s"], res["peak"] = res["comb"]["offset_s"], res["comb"]["peak"]
    res["_lags"], res["_curve"] = lags, curves["comb"]
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", action="append", required=True, help="carpeta cruda (se puede repetir)")
    ap.add_argument("--out-dir", default="", help="salida (defecto: la primera carpeta cruda)")
    ap.add_argument("--max-lag-s", type=float, default=0.25)
    ap.add_argument("--smooth-s", type=float, default=0.05, help="media móvil de las velocidades")
    ap.add_argument("--method", choices=("farneback", "diff"), default="farneback")
    ap.add_argument("--size", type=int, default=128, help="lado de la imagen en gris para el movimiento")
    ap.add_argument("--crop-top-frac", type=float, default=0.0, help="fracción superior de la imagen que se ignora")
    ap.add_argument("--min-peak", type=float, default=0.5, help="pico mínimo de correlación para contar el episodio")
    ap.add_argument("--min-lin-m-s", type=float, default=0.02, help="velocidad lineal p95 mínima para usar esa componente")
    ap.add_argument("--min-ang-rad-s", type=float, default=0.1, help="velocidad angular p95 mínima para usar esa componente")
    ap.add_argument("--max-episodes", type=int, default=0)
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir) if a.out_dir else Path(a.raw[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    eps: Dict[str, dict] = {}
    curves = {}
    n = 0
    for raw in a.raw:
        for npz in sorted(Path(raw).glob("episode_[0-9][0-9][0-9][0-9].npz")):
            if a.max_episodes and n >= a.max_episodes:
                break
            n += 1
            r = estimate_episode(npz, a)
            key = f"{Path(raw).name}/{npz.stem}"
            if r is None:
                print(f"{key}: datos insuficientes")
                continue
            curves[key] = (r.pop("_lags"), r.pop("_curve"))
            eps[key] = r
            print(f"{key}: desfase {r['offset_s']:+.4f} s (pico {r['peak']:.2f}; lin {r['lin']['offset_s']:+.3f}, "
                  f"ang {r['ang']['offset_s']:+.3f})")
    good = [r["offset_s"] for r in eps.values() if r["peak"] >= a.min_peak]
    summary = {"n_total": len(eps), "n_used": len(good), "min_peak": a.min_peak,
               "sign": "valor a SUMAR a los sellos del robot (--robot-time-offset-s)"}
    if good:
        g = np.asarray(good)
        summary.update({"median_s": float(np.median(g)), "p10_s": float(np.percentile(g, 10)),
                        "p90_s": float(np.percentile(g, 90))})
        print(f"\nMediana {summary['median_s']:+.4f} s, p10-p90 [{summary['p10_s']:+.4f}, {summary['p90_s']:+.4f}] s, "
              f"n = {len(good)} de {len(eps)}")
        print(f"--robot-time-offset-s {summary['median_s']:.4f}")
    else:
        print("\nNingún episodio con pico suficiente: no se puede estimar el desfase.")
    (out_dir / "time_offset.json").write_text(json.dumps({"episodes": eps, "summary": summary}, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for key, (lags, c) in curves.items():
        ax1.plot(lags, c, lw=0.9, label=key.split("/")[-1])
    ax1.axvline(0, color="gray", lw=0.5)
    ax1.set(xlabel="offset to ADD to robot stamps [s]", ylabel="fit R$^2$ (cross-correlation)", title="Correlation per episode")
    if len(curves) <= 10:
        ax1.legend(fontsize=6)
    if good:
        ax2.hist(good, bins=max(5, min(20, len(good))), color="tab:blue")
        ax2.axvline(summary["median_s"], color="k", ls="--", label=f"median {summary['median_s']:+.3f} s")
        ax2.legend()
    ax2.set(xlabel="offset [s]", ylabel="episodes", title=f"Estimated offsets (n={len(good)}/{len(eps)})")
    fig.tight_layout()
    fig.savefig(out_dir / "time_offset.png", dpi=300)
    fig.savefig(out_dir / "time_offset.pdf")
    plt.close(fig)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
