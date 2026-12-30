#!/usr/bin/env python3
"""Compara los expertos intento por intento (mismas posiciones y ambientes). Uso: python3 resumen.py exterior.csv mesa_real.csv [...]"""
import csv
import math
import sys

import numpy as np

COLS = (("duracion_s", "duración (s)"), ("a_la_vista", "a la vista"), ("sacudida_m_s3", "sacudida (m/s³)"), ("quieto", "quieto"), ("error_xy_mm", "error xy (mm)"), ("empuje_mm", "empuje (mm)"))


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


for f in sys.argv[1:]:
    R = list(csv.DictReader(open(f)))
    names = list(dict.fromkeys(r["experto"] for r in R))
    print(f"\n{f}: {len(R)} intentos")
    for n in names:
        x = [r for r in R if r["experto"] == n]
        k = sum(int(r["exito"]) for r in x)
        lo, hi = wilson(k, len(x))
        q = lambda c: np.array([float(r[c]) for r in x if r.get(c)])
        print(f"  {n:6s} sujeta {k}/{len(x)} (IC 95 % {100 * lo:.0f}–{100 * hi:.0f} %) | " + " | ".join(f"{t} {np.percentile(q(c), 50):.2f} [{np.percentile(q(c), 10):.2f}, {np.percentile(q(c), 90):.2f}]" for c, t in COLS))
        bad = [(r["intento"], r["motivo"]) for r in x if r["exito"] != "1"]
        if bad:
            print("         fallas:", bad)
    if len(names) == 2:
        A, B = ({r["intento"]: r for r in R if r["experto"] == n} for n in names)
        both = [i for i in A if i in B]
        for c, t in COLS[:4]:
            d = np.array([float(A[i][c]) - float(B[i][c]) for i in both if A[i].get(c) and B[i].get(c)])
            print(f"  {names[0]} − {names[1]}, {t}: mediana {np.median(d):+.2f}; menor en {int((d < 0).sum())} de {len(d)}")
