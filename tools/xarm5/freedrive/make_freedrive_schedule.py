#!/usr/bin/env python3
"""Programa de celdas × orientaciones para la recolección con Free-Drive (mismo formato que ``v8_schedule_v3.csv``).

**Programa v1** (sin ``--kinds``): usa ``make_balanced_schedule`` de ``visuomotor_data_collection/vo_schedule.py``
(rondas balanceadas, cuadrado latino de orientaciones) y excluye por defecto las 6 combinaciones celda × orientación sin
final alcanzable por el xArm5 (4·180, 7·+90, 7·180, 8·180, 9·-90, 9·180; ``--exclude`` las cambia, ``--no-exclude`` no
excluye ninguna). Cada combinación permitida sale ``--reps`` veces. Con ``--platforms-cm 0,3,6`` agrega la columna
``platform_cm`` (altura de la plataforma bajo la herramienta) repartida de forma balanceada por combinación y en total.

    python3 tools/xarm5/freedrive/make_freedrive_schedule.py [--reps 4] [--seed 0] [--platforms-cm 0,3,6] [--out <csv>]

**Programa v2** (con ``--kinds``, plan de generalización de altura §5): demos con la herramienta a distintas alturas.
Tipos: A (herramienta sobre la mesa), B (sobre una plataforma de ``--platforms-cm``), C (en la mano, por clase de
``--hand-classes``, en cm), D1 (reaproximación: parte de la pose FINAL del episodio anterior; el operador mueve la
herramienta ANTES de empezar) y D2 (corrección: la herramienta se mueve a mitad de camino). Columnas nuevas: ``kind``,
``height_class`` (mesa/plataforma/baja/media/alta), ``tool_height_cm``, ``platform_cm`` (B y los D de un bloque B),
``start`` (``home3_near`` o ``previous_end``), ``tool_motion`` (``none``/``before_start``/``mid_approach``) y ``block``.
La factibilidad se CALCULA con ``ReachModel`` de ``tools/hardware/make_v8_cells.py`` (la comprobación de las celdas v8):
el robot debe llegar a la vista final a ``check_heights_m`` sobre la herramienta, cuyo plano está en
``table_z + altura`` (en C, el borde superior de la clase); se descartan las combinaciones celda × orientación × altura
que no se alcanzan y se informa cuántas quedan. Orden para el operador: bloques por montaje (A; B por altura de
plataforma; C por clase); cada D1 va justo después de un A/B/C del mismo bloque y apunta a otra celda u orientación;
D2 va repartido.

    python3 tools/xarm5/freedrive/make_freedrive_schedule.py --kinds "A:40,B:50,C:60,D1:35,D2:15" \\
        --platforms-cm "5 10 15 20 25" --hand-classes "baja:5-12,media:12-20,alta:20-30" [--out <csv>]
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "visuomotor_data_collection"))

from visuomotor_data_collection.vo_schedule import ScheduleEntry, make_balanced_schedule, yaw_words  # noqa: E402

DEFAULT_EXCLUDE = "4:180,7:90,7:180,8:180,9:-90,9:180"
DEFAULT_OUT = "experiments/collection_schedules/freedrive_schedule_v1.csv"
DEFAULT_OUT_V2 = "experiments/collection_schedules/freedrive_schedule_v2.csv"
DEFAULT_PLATFORMS_V2 = "5,10,15,20,25"
DEFAULT_HAND_CLASSES = "baja:5-12,media:12-20,alta:20-30"
V2_COLUMNS = ["index", "cell", "yaw_deg", "rep", "description", "kind", "height_class", "tool_height_cm", "platform_cm",
              "start", "tool_motion", "block", "tool_shift"]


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


# ---------------------------------------------------------------------------------------------------------------------
# Programa v2: tipos A/B/C/D1/D2 con factibilidad calculada
# ---------------------------------------------------------------------------------------------------------------------
def parse_kinds(text: str) -> Dict[str, int]:
    """``"A:40,B:50,C:60,D1:35,D2:15"`` -> ``{"A": 40, ...}`` (los tipos que no aparecen valen 0)."""
    out = {k: 0 for k in ("A", "B", "C", "D1", "D2")}
    for tok in re.split(r"[,\s]+", text.strip()):
        if not tok:
            continue
        k, n = tok.split(":")
        k = k.strip().upper()
        if k not in out:
            raise ValueError("tipo desconocido %r (se esperaba A, B, C, D1 o D2)" % k)
        out[k] = int(n)
        if out[k] < 0:
            raise ValueError("cantidad negativa en %r" % tok)
    return out


def parse_hand_classes(text: str) -> Dict[str, Tuple[float, float]]:
    """``"baja:5-12,media:12-20"`` -> ``{"baja": (5.0, 12.0), ...}`` (cm, en el orden dado)."""
    out = {}
    for tok in re.split(r"[,\s]+", text.strip()):
        if not tok:
            continue
        name, rng = tok.split(":")
        lo, hi = rng.split("-")
        out[name.strip()] = (float(lo), float(hi))
        if not out[name.strip()][0] < out[name.strip()][1]:
            raise ValueError("clase %r con rango vacío" % tok)
    return out


def parse_floats(text: str) -> List[float]:
    """Números separados por comas o espacios."""
    return [float(t) for t in re.split(r"[,\s]+", text.strip()) if t]


def apportion(total: int, weights: Sequence[float], caps: Optional[Sequence[int]] = None) -> List[int]:
    """Reparte ``total`` en partes enteras proporcionales a ``weights`` (mayor resto), sin pasar de ``caps``; lo que no
    cabe en un tope va a los demás bloques con lugar. Lanza ValueError si no cabe todo."""
    n = len(weights)
    caps = [int(c) for c in caps] if caps is not None else [int(total)] * n
    if sum(caps) < total:
        raise ValueError("no caben %d entradas (capacidad %d)" % (total, sum(caps)))
    wsum = float(sum(weights)) or 1.0
    raw = [total * float(w) / wsum for w in weights]
    out = [min(int(r), c) for r, c in zip(raw, caps)]
    order = sorted(range(n), key=lambda i: (-(raw[i] - int(raw[i])), i))
    while sum(out) < total:
        moved = False
        for i in order:
            if sum(out) >= total:
                break
            if out[i] < caps[i]:
                out[i] += 1
                moved = True
        if not moved:
            break
    return out


class Block:
    """Un montaje de la herramienta: una altura de plataforma, una clase de mano o la mesa."""

    def __init__(self, name, kind, height_class, tool_height_cm, feas_height_cm, platform_cm, n_base):
        self.name, self.kind, self.height_class = name, kind, height_class
        self.tool_height_cm, self.feas_height_cm, self.platform_cm = tool_height_cm, feas_height_cm, platform_cm
        self.n_base, self.n_d1, self.n_d2 = int(n_base), 0, 0


def build_blocks(kinds: Dict[str, int], platforms: Sequence[float], classes: Dict[str, Tuple[float, float]]) -> List[Block]:
    """Bloques en el orden del operador: A; B por altura de plataforma; C por clase de mano. Cada tipo reparte su
    cantidad por igual entre sus bloques."""
    blocks: List[Block] = []
    if kinds["A"] > 0:
        blocks.append(Block("A", "A", "mesa", 0.0, 0.0, None, kinds["A"]))
    if kinds["B"] > 0:
        if not platforms:
            raise ValueError("el tipo B necesita --platforms-cm")
        for p, n in zip(platforms, apportion(kinds["B"], [1.0] * len(platforms))):
            if n:
                blocks.append(Block("B%g" % p, "B", "plataforma", float(p), float(p), float(p), n))
    if kinds["C"] > 0:
        if not classes:
            raise ValueError("el tipo C necesita --hand-classes")
        for (name, (lo, hi)), n in zip(classes.items(), apportion(kinds["C"], [1.0] * len(classes))):
            if n:
                blocks.append(Block("C-%s" % name, "C", name, (lo + hi) / 2.0, hi, None, n))
    if not blocks:
        raise ValueError("el programa v2 necesita al menos un episodio A, B o C")
    return blocks


def kind_sequence(n_base: int, n_d1: int, n_d2: int, base_kind: str) -> List[str]:
    """Orden de tipos dentro de un bloque: D2 repartidos entre los episodios principales y cada D1 justo después de un
    episodio base (no D2), a intervalos parejos."""
    total_main = n_base + n_d2
    d2_pos = {int((j + 0.5) * total_main / n_d2) for j in range(n_d2)} if n_d2 else set()
    main = ["D2" if i in d2_pos else base_kind for i in range(total_main)]
    base_idx = [i for i, k in enumerate(main) if k != "D2"]
    if n_d1 > len(base_idx):
        raise ValueError("hay más D1 (%d) que episodios base (%d) en el bloque" % (n_d1, len(base_idx)))
    d1_after = {base_idx[int((j + 0.5) * len(base_idx) / n_d1)] for j in range(n_d1)} if n_d1 else set()
    out: List[str] = []
    for i, k in enumerate(main):
        out.append(k)
        if i in d1_after:
            out.append("D1")
    return out


def adjacent_x_cells(cell: int, n_cols: int = 3) -> List[int]:
    """Celdas contiguas en x (misma columna de la rejilla, fila vecina): 1↔4↔7, 2↔5↔8, 3↔6↔9. Nunca adyacentes
    solo en y ni a dos filas de distancia: la cámara (~28 cm sobre la herramienta, ve ~38 × 21 cm) debe seguir viendo
    la herramienta tras moverla."""
    out = [cell - n_cols, cell + n_cols]
    return [c for c in out if 1 <= c <= 9]


def pick_d1_target(prev_cell: int, prev_yaw: float, yaws: Sequence[float], ok: Set[Tuple[int, float]],
                   rng: random.Random, prefer: str) -> Optional[Tuple[int, float, str]]:
    """Destino de una D1 (reaproximación) desde la pose final del episodio anterior: ``rotate`` = MISMA celda con otra
    orientación, ``shift_x`` = celda ADYACENTE en x con la misma orientación. Primero ``prefer``; si no hay candidatos
    factibles, el otro. ``None`` si ninguno."""
    pyaw = norm_yaw(prev_yaw)
    cand = {"rotate": [(prev_cell, float(y), "rotate") for y in yaws if norm_yaw(y) != pyaw and (prev_cell, float(y)) in ok],
            "shift_x": [(c, float(prev_yaw), "shift_x") for c in adjacent_x_cells(prev_cell) if (c, float(prev_yaw)) in ok]}
    for mode in (prefer, "shift_x" if prefer == "rotate" else "rotate"):
        if cand[mode]:
            return rng.choice(cand[mode])
    return None


def describe_v2(e: dict) -> str:
    """Texto legible del episodio para el operador y el CSV."""
    where = "c%d %s" % (e["cell"], _yaw_str(e["yaw_deg"]))
    ctx = {"mesa": "mesa", "plataforma": "plataforma %g cm" % (e["platform_cm"] or 0)}.get(
        e["height_class"], "mano %s (%g cm)" % (e["height_class"], e["tool_height_cm"]))
    if e["kind"] == "A":
        return "A mesa · %s" % where
    if e["kind"] == "B":
        return "B %g cm · %s" % (e["platform_cm"], where)
    if e["kind"] == "C":
        return "C mano %s (%g cm) · %s" % (e["height_class"], e["tool_height_cm"], where)
    if e["kind"] == "D1":
        return "D1 desde el final anterior (%s) → %s (%s)" % (e.get("tool_shift", ""), where, ctx)
    return "D2 corrección a mitad de camino · %s (%s)" % (where, ctx)


def _yaw_str(y: float) -> str:
    v = norm_yaw(y)
    return "0" if v == 0 else ("180" if abs(v) == 180 else "%+d" % v)


def build_schedule_v2(cells: Sequence[int], yaws: Sequence[float], kinds: Dict[str, int], platforms: Sequence[float],
                      classes: Dict[str, Tuple[float, float]], seed: int,
                      feasible: Callable[[int, float, float], bool], exclude: Set[Tuple[int, int]] = frozenset()
                      ) -> Tuple[List[dict], dict]:
    """Programa v2: ``(filas, informe)``. ``feasible(cell, yaw, altura_cm)`` dice si el robot llega a la vista final
    (la altura es la del plano de la herramienta sobre la mesa; en C, el borde superior de la clase)."""
    blocks = build_blocks(kinds, platforms, classes)
    base_n = [b.n_base for b in blocks]
    for b, n in zip(blocks, apportion(kinds["D1"], base_n, base_n)):
        b.n_d1 = n
    for b, n in zip(blocks, apportion(kinds["D2"], base_n)):
        b.n_d2 = n
    report = {"heights": {}, "blocks": []}
    rows: List[dict] = []
    for bi, b in enumerate(blocks):
        allowed = [(c, float(y)) for c in cells for y in yaws if (c, norm_yaw(y)) not in exclude]
        ok = {cy for cy in allowed if feasible(cy[0], cy[1], b.feas_height_cm)}
        report["heights"][b.feas_height_cm] = {
            "feasible": len(ok), "total": len(allowed),
            "discarded": sorted((c, norm_yaw(y)) for c, y in set(allowed) - ok)}
        if not ok:
            raise ValueError("bloque %s: ninguna combinación celda × orientación alcanzable a %g cm" % (b.name, b.feas_height_cm))
        n_total = b.n_base + b.n_d2                      # las D1 no salen del bloque balanceado: derivan del episodio anterior
        pool: List = []
        reps = 1
        while len(pool) < n_total:
            pool = [e for e in make_balanced_schedule(list(cells), list(yaws), reps, seed + 17 * bi)
                    if (e.cell, float(e.yaw_deg)) in ok]
            reps += 1
            if reps > 200:
                raise ValueError("no se pudo armar el bloque %s" % b.name)
        dq = deque(pool[:n_total])
        prev = None
        rng_d1 = random.Random(seed + 101 * bi)
        n_d1_seen = 0
        for kind in kind_sequence(b.n_base, b.n_d1, b.n_d2, b.kind):
            tool_shift = ""
            if kind == "D1":
                # misma celda con otra orientación o celda adyacente en x, alternando; sale del final del episodio anterior
                tgt = pick_d1_target(rows[-1]["cell"], rows[-1]["yaw_deg"], yaws, ok, rng_d1,
                                     "rotate" if n_d1_seen % 2 == 0 else "shift_x")
                if tgt is None:
                    raise ValueError("bloque %s: sin destino D1 factible desde c%d" % (b.name, rows[-1]["cell"]))
                n_d1_seen += 1
                pick = ScheduleEntry(index=0, cell=tgt[0], yaw_deg=tgt[1], rep=rows[-1]["rep"])
                tool_shift = tgt[2]
            else:
                pick = next((e for e in dq if prev is None or (e.cell, norm_yaw(e.yaw_deg)) != prev), dq[0])
                dq.remove(pick)
            prev = (pick.cell, norm_yaw(pick.yaw_deg))
            row = {"index": len(rows), "cell": pick.cell, "yaw_deg": float(pick.yaw_deg), "rep": pick.rep, "kind": kind,
                   "tool_shift": tool_shift,
                   "height_class": b.height_class, "tool_height_cm": b.tool_height_cm, "platform_cm": b.platform_cm,
                   "start": "previous_end" if kind == "D1" else "home3_near",
                   "tool_motion": {"D1": "before_start", "D2": "mid_approach"}.get(kind, "none"), "block": b.name}
            row["description"] = describe_v2(row)
            rows.append(row)
        report["blocks"].append({"block": b.name, "base": b.n_base, "D1": b.n_d1, "D2": b.n_d2, "feas_height_cm": b.feas_height_cm})
    return rows, report


def save_v2(rows: Sequence[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(V2_COLUMNS)
        for r in rows:
            w.writerow([r["index"], r["cell"], "%g" % r["yaw_deg"], r["rep"], r["description"], r["kind"], r["height_class"],
                        "%g" % r["tool_height_cm"], "" if r["platform_cm"] is None else "%g" % r["platform_cm"],
                        r["start"], r["tool_motion"], r["block"], r.get("tool_shift", "")])


def make_reach_feasibility(cells_config: str, max_tilt_deg: Optional[float] = None, min_fraction: float = 1.0
                           ) -> Callable[[int, float, float], bool]:
    """Factibilidad con ``ReachModel`` de ``tools/hardware/make_v8_cells.py`` (la misma caja, alcance y proyección de 5
    GDL que el puente). Con la celda, la orientación y la altura del plano de la herramienta, exige que el peor punto de
    la celda (centro y esquinas) llegue a la vista final a todas las ``check_heights_m``."""
    import yaml
    sys.path.insert(0, str(REPO / "tools" / "hardware"))
    import make_v8_cells as mv                                            # noqa: E402
    from visuomotor_data_collection.vo_schedule import cells_from_edges   # noqa: E402
    P = mv.default_paths()
    cfg = yaml.safe_load(open(cells_config))["v8_cells"]
    cells_m = cells_from_edges(cfg["x_edges_m"], cfg["y_edges_m"])
    tilt = float(cfg.get("check_max_tilt_deg", 0.0) if max_tilt_deg is None else max_tilt_deg)
    models: Dict[tuple, object] = {}
    memo: Dict[tuple, bool] = {}

    def feasible(cell: int, yaw: float, height_cm: float) -> bool:
        key = (int(cell), norm_yaw(yaw), round(float(height_cm), 3))
        if key not in memo:
            mk = (key[1], key[2])
            if mk not in models:
                models[mk] = mv.ReachModel(P["bridge"], P["alignment"], P["calib"], float(cfg["table_z_m"]) + height_cm / 100.0,
                                           cfg["check_heights_m"], [float(yaw)], tilt, cfg.get("check_tilt_step_deg", 15.0))
            memo[key] = models[mk].cell_detail(*cells_m[cell])["worst"] >= float(min_fraction) - 1e-9
        return memo[key]

    return feasible


def main_v2(a, cells, yaws, out: Path) -> int:
    exclude = parse_exclude(a.exclude) if a.exclude else set()
    platforms = parse_floats(a.platforms_cm if a.platforms_cm is not None else DEFAULT_PLATFORMS_V2)
    classes = parse_hand_classes(a.hand_classes)
    kinds = parse_kinds(a.kinds)
    feasible = make_reach_feasibility(a.cells_config, a.max_tilt_deg, a.min_reach_fraction)
    rows, report = build_schedule_v2(cells, yaws, kinds, platforms, classes, a.seed, feasible, exclude)
    save_v2(rows, out)
    print("%d demos (programa v2) -> %s" % (len(rows), out))
    print("Por tipo: " + ", ".join("%s: %d" % (k, n) for k, n in sorted(Counter(r["kind"] for r in rows).items())))
    print("Por bloque (orden del operador): " + ", ".join(
        "%s: %d" % (b["block"], b["base"] + b["D1"] + b["D2"]) for b in report["blocks"]))
    print("Alcance (combinaciones celda × orientación que el robot alcanza, por altura del plano de la herramienta):")
    for h, d in sorted(report["heights"].items()):
        disc = ", ".join("c%d %s" % (c, _yaw_str(y)) for c, y in d["discarded"])
        print("  %5.1f cm: %d de %d%s" % (h, d["feasible"], d["total"], ("; descartadas: " + disc) if disc else ""))
    print("Primeras 25:")
    for r in rows[:25]:
        print("  %3d  %s" % (r["index"], r["description"]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", default="1,2,3,4,5,6,7,8,9")
    ap.add_argument("--yaws", default="", help="grados; vacío = tool_yaws_deg de --cells-config")
    ap.add_argument("--cells-config", default=str(REPO / "visuomotor_bringup/config/realsense/v8_cells.yaml"))
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default=None,
                    help="celda:yaw separados por comas (v1: por defecto %s; v2: ninguna, el alcance se calcula)" % DEFAULT_EXCLUDE)
    ap.add_argument("--no-exclude", action="store_true")
    ap.add_argument("--platforms-cm", default=None,
                    help="alturas de plataforma, p. ej. 0,3,6 (v1: agrega la columna platform_cm; v2: tipo B, "
                         "defecto %s; admite comas o espacios)" % DEFAULT_PLATFORMS_V2)
    ap.add_argument("--kinds", default="", help='programa v2, p. ej. "A:40,B:50,C:60,D1:35,D2:15" (vacío = programa v1)')
    ap.add_argument("--hand-classes", default=DEFAULT_HAND_CLASSES, help="v2: clases de altura de la mano (cm)")
    ap.add_argument("--max-tilt-deg", type=float, default=None,
                    help="v2: inclinación máxima de la vista final al comprobar el alcance (defecto: check_max_tilt_deg de --cells-config)")
    ap.add_argument("--min-reach-fraction", type=float, default=1.0,
                    help="v2: fracción de alturas de vista final que debe alcanzar el peor punto de la celda")
    ap.add_argument("--out", default=None, help="CSV de salida (v1: %s; v2: %s)" % (DEFAULT_OUT, DEFAULT_OUT_V2))
    a = ap.parse_args(argv)
    cells = [int(c) for c in a.cells.split(",") if c.strip()]
    if a.yaws.strip():
        yaws = [float(y) for y in a.yaws.split(",") if y.strip()]
    else:
        import yaml
        yaws = [float(y) for y in yaml.safe_load(open(a.cells_config))["v8_cells"]["tool_yaws_deg"]]
    v2 = bool(a.kinds.strip())
    out_arg = a.out or (DEFAULT_OUT_V2 if v2 else DEFAULT_OUT)
    out = Path(out_arg) if Path(out_arg).is_absolute() else REPO / out_arg
    if out.exists():
        print(f"ERROR: {out} ya existe (no se sobrescribe un programa en uso). Usar otro --out.")
        return 1
    if v2:
        return main_v2(a, cells, yaws, out)
    exclude = set() if a.no_exclude else parse_exclude(a.exclude if a.exclude is not None else DEFAULT_EXCLUDE)
    platforms = parse_floats(a.platforms_cm) if a.platforms_cm else []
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
