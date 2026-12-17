#!/usr/bin/env python3
"""Une los CSV por instancia de ``eval_policies_sim.py`` en un solo ``eval_episodes.csv``.

Los encabezados pueden diferir: las columnas salen en el orden del primer archivo y las nuevas se agregan al
final (los valores que falten quedan vacíos). La clave de una fila es (model_id, pose_set, pose_id, seed): una clave
repetida con contenido idéntico se descarta (reintentos); si el contenido difiere, falla y no escribe nada.
Sin ROS ni torch. Uso: ``python3 tools/sim/merge_eval_csv.py --out DIR/eval_episodes.csv DIR/eval_d42.csv ...``
"""
import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

KEY_COLUMNS = ("model_id", "pose_set", "pose_id", "seed")


def _key(row: Dict[str, str]) -> Tuple[str, str, str, int]:
    return (row["model_id"], row["pose_set"], row["pose_id"], int(float(row["seed"])))


def merge_eval_csvs(paths: Sequence[Path], out: Path) -> Tuple[int, int]:
    """Devuelve (filas escritas, duplicados idénticos descartados). Lanza ValueError si hay conflicto."""
    header: List[str] = []
    rows: Dict[Tuple, Dict[str, str]] = {}
    dups = 0
    for p in paths:
        p = Path(p)
        if not p.exists() or p.stat().st_size == 0:
            continue
        with open(p, newline="") as fh:
            rd = csv.DictReader(fh)
            fields = list(rd.fieldnames or [])
            missing = [c for c in KEY_COLUMNS if c not in fields]
            if missing:
                raise ValueError(f"{p}: faltan columnas clave {missing}")
            header += [c for c in fields if c not in header]
            for r in rd:
                r = {c: (r.get(c) or "") for c in fields}
                k = _key(r)
                if k in rows:
                    if any(rows[k].get(c, "") != r.get(c, "") for c in set(rows[k]) | set(r) if c in fields):
                        raise ValueError(f"{p}: la clave {k} ya existe con contenido distinto")
                    dups += 1
                else:
                    rows[k] = r
    if not header:
        raise ValueError("ningún CSV de entrada tiene datos")
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in header} for r in rows.values())
    os.replace(tmp, out)
    return len(rows), dups


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("inputs", nargs="+")
    a = ap.parse_args(argv)
    try:
        n, d = merge_eval_csvs([Path(p) for p in a.inputs], Path(a.out))
    except ValueError as e:
        print(f"[merge_eval_csv] ERROR: {e}", file=sys.stderr)
        return 1
    print(f"[merge_eval_csv] {n} filas -> {a.out} ({d} duplicados idénticos descartados)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
