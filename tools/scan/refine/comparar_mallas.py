#!/usr/bin/env python3
"""Dos modelos texturizados de la misma herramienta (p. ej. refinado_v2 y refinado_v3), medidos contra las mismas fotos apartadas (5, 15, 25…) con la
misma medida de ``comparar_splat.py``: IoU contra la silueta de la foto y PSNR en la zona común (foto ∩ A ∩ B).

    python tools/scan/refine/comparar_mallas.py datasets/scans_2026-12-31/recolector --a datasets/scans_2026-12-31/recolector/refinado_v2 \
        --b datasets/scans_2026-12-31/recolector/refinado_v3 --out <carpeta>

Las tomas y la corrección de color de las fotos salen de ``--a``, así las dos se comparan con las mismas imágenes. Si los marcos de la herramienta
difieren (``T_herramienta_tableroA``), la cámara de B se lleva a su marco. Solo herramientas con silueta de color (``contorno.huecos``); en las
demás, la silueta por profundidad no es fiable salvo en el rociador (ver ``experiments/escaneo_3d/2026-12-31_splat_real/README.md``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from comparar_splat import MallaTexturada, psnr, silueta_color  # noqa: E402
from refine import K_of  # noqa: E402
from splat import cargar_tomas  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tool_dir", type=Path)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ocluye-mm", type=float, default=10.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    col = yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text()).get(a.tool_dir.name, {}).get("contorno")
    if not (col and col.get("huecos")):
        sys.exit("solo con silueta de color de la herramienta entera")
    pas, _, W, H, kd, L, _ = cargar_tomas(a.tool_dir, a.a, a.ocluye_mm / 1000)
    K = K_of(kd)
    TA = np.array(json.loads((a.a / "marcos.json").read_text())["T_herramienta_tableroA"])
    TB = np.array(json.loads((a.b / "marcos.json").read_text())["T_herramienta_tableroA"])
    A_B = TB @ np.linalg.inv(TA)                                         # marco de A -> marco de B
    MA, MB = MallaTexturada(a.a), MallaTexturada(a.b)
    filas, vistas = [], []
    for j in [j for j, t in enumerate(L["test"]) if t]:
        p, i = L["ids"][j]
        T = L["Ts"][j].numpy().astype(np.float64)
        foto = L["imgs"][j].numpy().astype(np.float32) / 255
        valid = L["valid"][j].numpy()
        fh = silueta_color(p, i, col, W, H) & valid
        ia, ha = MA.dibujar(T, K, W, H)
        ib, hb = MB.dibujar(A_B @ T, K, W, H)
        comun = fh & ha & hb
        r = {"pasada": p.d.name, "foto": int(i)}
        for k, (img, h) in {"a": (ia, ha), "b": (ib, hb)}.items():
            h = h & valid
            r[f"iou_{k}"] = round(float((h & fh).sum() / max(int((h | fh).sum()), 1)), 4)
            r[f"psnr_comun_{k}_dB"] = psnr(img, foto, comun)
        filas.append(r)
        vistas.append((foto, fh, ia, ib, ha | hb))
    med = lambda k: round(float(np.median([f[k] for f in filas if f[k] is not None])), 4)  # noqa: E731
    gana = lambda k1, k2: int(sum(1 for f in filas if f[k1] is not None and f[k2] is not None and f[k2] > f[k1]))  # noqa: E731
    res = {"herramienta": a.tool_dir.name, "a": str(a.a), "b": str(a.b), "tomas_apartadas": len(filas),
           "iou_foto": {"a": med("iou_a"), "b": med("iou_b"), "tomas_en_que_b_supera_a": gana("iou_a", "iou_b")},
           "psnr_zona_comun_dB": {"a": med("psnr_comun_a_dB"), "b": med("psnr_comun_b_dB"), "tomas_en_que_b_supera_a": gana("psnr_comun_a_dB", "psnr_comun_b_dB")},
           "tomas": filas}
    (a.out / "comparacion_mallas.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    rows = []
    for k in np.linspace(0, len(vistas) - 1, 3).round().astype(int):
        foto, fh, ia, ib, u_ = vistas[k]
        ys, xs = np.nonzero(u_)
        y0, y1, x0, x1 = max(ys.min() - 25, 0), min(ys.max() + 25, H), max(xs.min() - 25, 0), min(xs.max() + 25, W)
        f8 = (foto * 255).astype(np.uint8).copy()
        cs, _ = cv2.findContours(fh.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(f8, cs, -1, (0, 255, 0), 2)
        rows.append(np.hstack([np.pad(cv2.resize(t[y0:y1, x0:x1], (420, int(420 * (y1 - y0) / (x1 - x0)))), ((4, 4), (4, 4), (0, 0)), constant_values=255)
                               for t in (f8, (ia * 255).astype(np.uint8), (ib * 255).astype(np.uint8))]))
    wmax = max(r_.shape[1] for r_ in rows)
    lam = np.vstack([np.full((40, wmax, 3), 255, np.uint8)] + [np.pad(r_, ((0, 0), (0, wmax - r_.shape[1]), (0, 0)), constant_values=255) for r_ in rows])
    for k, t in enumerate(("foto (verde: silueta)", a.a.name, a.b.name)):
        cv2.putText(lam, t, (10 + k * 428, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(a.out / "lamina_mallas.jpg"), cv2.cvtColor(lam, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("RESUMEN " + json.dumps({k: v for k, v in res.items() if k != "tomas"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
