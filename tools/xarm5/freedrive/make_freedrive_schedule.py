#!/usr/bin/env python3
"""Programa de celdas × orientaciones para la recolección con Free-Drive (mismo formato que ``v8_schedule_v3.csv``).

Usa ``make_balanced_schedule`` de ``visuomotor_data_collection/vo_schedule.py`` (rondas balanceadas, cuadrado latino de
orientaciones) y excluye por defecto las 6 combinaciones celda × orientación sin final alcanzable por el xArm5
(4·180, 7·+90, 7·180, 8·180, 9·-90, 9·180; ``--exclude`` las cambia, ``--no-exclude`` no excluye ninguna). Cada combinación
permitida sale ``--reps`` veces. Con ``--platforms-cm 0,3,6`` agrega la columna ``platform_cm`` (altura de la plataforma
bajo la herramienta) repartida de forma balanceada por combinación y en total.

    python3 tools/xarm5/freedrive/make_freedrive_schedule.py [--reps 4] [--seed 0] [--platforms-cm 0,3,6] [--out <csv>]
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path
from typing import List, Sequence, Set, Tuple

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "visuomotor_data_collection"))

from visuomotor_data_collection.vo_schedule import ScheduleEntry, make_balanced_schedule, yaw_words  # noqa: E402

DEFAULT_EXCLUDE = "4:180,7:90,7:180,8:180,9:-90,9:180"
DEFAULT_OUT = "experiments/collection_schedules/freedrive_schedule_v1.csv"


def norm_yaw(y: float) -> int:
    """Orientación normalizada a (-180, 180] en grados enteros (180 y -180 son la misma)."""
    v = int(round(float(y))) % 360
    return v - 360 if v > 180 else v


def parse_exclude(text: str) -> Set[Tuple[int, int]]:
    out = set()
    for tok in text.split(","):
        tok = tok.strip()
        if tok:
            c, y = tok.split(":")
            out.add((int(c), norm_yaw(float(y))))
    return out


def build_schedule(cells: Sequence[int], yaws: Sequence[float], reps: int, seed: int,
                   exclude: Set[Tuple[int, int]], platforms: Sequence[float] = ()) -> List[Tuple[ScheduleEntry, object]]:
    """Entradas ``(ScheduleEntry, platform_cm | None)`` con índices consecutivos desde 0."""
    entries = [e for e in make_balanced_schedule(list(cells), list(yaws), reps, seed)
               if (e.cell, norm_yaw(e.yaw_deg)) not in exclude]
    plats = [None] * len(entries)
    if platforms:
        rng = random.Random(seed + 1)
        per_combo, total = {}, Counter()
        for k, e in enumerate(entries):
            use = per_combo.setdefault((e.cell, norm_yaw(e.yaw_deg)), Counter())
            best = min(platforms, key=lambda p: (use[p], total[p], rng.random()))     # el menos usado en la combinación y en total
            use[best] += 1
            total[best] += 1
            plats[k] = best
    out = []
    for i, (e, p) in enumerate(zip(entries, plats)):
        out.append((ScheduleEntry(index=i, cell=e.cell, yaw_deg=e.yaw_deg, rep=e.rep), p))
    return out


def save(entries, path: Path, with_platform: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "cell", "yaw_deg", "rep", "description"] + (["platform_cm"] if with_platform else []))
        for e, p in entries:
            desc = e.describe() + (f", plataforma {p:g} cm" if with_platform else "")
            w.writerow([e.index, e.cell, f"{e.yaw_deg:g}", e.rep, desc] + ([f"{p:g}"] if with_platform else []))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", default="1,2,3,4,5,6,7,8,9")
    ap.add_argument("--yaws", default="", help="grados; vacío = tool_yaws_deg de --cells-config")
    ap.add_argument("--cells-config", default=str(REPO / "visuomotor_bringup/config/realsense/v8_cells.yaml"))
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="celda:yaw separados por comas")
    ap.add_argument("--no-exclude", action="store_true")
    ap.add_argument("--platforms-cm", default="", help="alturas de plataforma, p. ej. 0,3,6 (agrega la columna platform_cm)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    cells = [int(c) for c in a.cells.split(",") if c.strip()]
    if a.yaws.strip():
        yaws = [float(y) for y in a.yaws.split(",") if y.strip()]
    else:
        import yaml
        yaws = [float(y) for y in yaml.safe_load(open(a.cells_config))["v8_cells"]["tool_yaws_deg"]]
    exclude = set() if a.no_exclude else parse_exclude(a.exclude)
    platforms = [float(p) for p in a.platforms_cm.split(",") if p.strip()]
    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    if out.exists():
        print(f"ERROR: {out} ya existe (no se sobrescribe un programa en uso). Usar otro --out.")
        return 1
    entries = build_schedule(cells, yaws, a.reps, a.seed, exclude, platforms)
    save(entries, out, bool(platforms))
    print(f"{len(entries)} demos ({len(cells)} celdas × {len(yaws)} orientaciones - {len(exclude)} excluidas, × {a.reps}) -> {out}")
    print("Primeras 8:")
    for e, p in entries[:8]:
        print("  " + e.describe() + (f", plataforma {p:g} cm" if platforms else ""))
    print("Por celda: " + ", ".join(f"{c}:{n}" for c, n in sorted(Counter(e.cell for e, _ in entries).items())))
    print("Por orientación: " + ", ".join(f"{yaw_words(y)}: {n}" for y, n in
                                          sorted(Counter(e.yaw_deg for e, _ in entries).items())))
    if platforms:
        print("Por plataforma: " + ", ".join(f"{p:g} cm: {n}" for p, n in sorted(Counter(p for _, p in entries).items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
