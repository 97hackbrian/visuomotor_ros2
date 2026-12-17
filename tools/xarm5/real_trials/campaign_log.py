#!/usr/bin/env python3
"""Registro de avance de un programa CSV de ensayos (campaña xArm5 real). Sin ROS; no toca la Jetson.

El registro vive junto al programa: <dir>/<nombre sin .csv>_log.csv, con las columnas
row, trial_dir, trial_n, model, label, status (valid|invalid|exploratory), cause, operator (agent|user), timestamp.

Reglas (plan de evaluación §4.7):
  - una fila está hecha si tiene un registro valid;
  - un intento inválido se repite una sola vez, al final de su bloque (block_id);
  - con dos inválidos la fila queda como dato faltante;
  - los registros exploratory no cuentan en el avance.

Uso:
  campaign_log.py next   --schedule CSV [--json]
  campaign_log.py show   --schedule CSV [--json]
  campaign_log.py last   --schedule CSV [--json]
  campaign_log.py match  --schedule CSV --model M --label L [--json]   (fila pendiente que coincide)
  campaign_log.py record --schedule CSV --row N --trial-dir D --status S [--cause C] [--operator O]
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import OrderedDict
from datetime import datetime

COLUMNS = ["row", "trial_dir", "trial_n", "model", "label", "status", "cause", "operator", "timestamp"]
STATUSES = ("valid", "invalid", "exploratory")
OPERATORS = ("agent", "user")


def log_path(schedule):
    base, _ = os.path.splitext(schedule)
    return base + "_log.csv"


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(schedule):
    rows = read_csv(schedule)
    if not rows:
        sys.exit(f"ERROR: programa vacío o inexistente: {schedule}")
    return rows, read_csv(log_path(schedule))


def per_row_state(log):
    """Por fila: número de registros valid e invalid."""
    st = {}
    # Un registro posterior del mismo trial_dir (p. ej. marcar inválido uno ya válido) reemplaza al anterior
    last = OrderedDict()
    for i, r in enumerate(log):
        last[r.get("trial_dir") or f"#{i}"] = r
    for r in last.values():
        if not str(r.get("row", "")).strip().isdigit() or int(r["row"]) == 0:
            continue
        k = int(r["row"])
        s = st.setdefault(k, {"valid": 0, "invalid": 0})
        if r["status"] in s:
            s[r["status"]] += 1
    return st


def row_status(k, st):
    s = st.get(k, {"valid": 0, "invalid": 0})
    if s["valid"]:
        return "hecha"
    if s["invalid"] >= 2:
        return "faltante"
    if s["invalid"] == 1:
        return "reintento"
    return "pendiente"


def config_key(r):
    return "|".join(str(r.get(c, "")) for c in ("table", "condition", "cell", "orientation", "support_nominal_m"))


def blocks(rows):
    b = OrderedDict()
    for r in rows:
        b.setdefault(r["block_id"], []).append(r)
    return b


def find_next(rows, log):
    st = per_row_state(log)
    for bid, brs in blocks(rows).items():
        for want in ("pendiente", "reintento"):
            for r in sorted(brs, key=lambda x: int(x["row"])):
                if row_status(int(r["row"]), st) == want:
                    return r, want
    return None, None


def last_record(rows, log):
    """Último registro con fila de programa (para saber la configuración colocada)."""
    byrow = {int(r["row"]): r for r in rows}
    for rec in reversed(log):
        if str(rec.get("row", "")).strip().isdigit() and int(rec["row"]) in byrow:
            return rec, byrow[int(rec["row"])]
    return None, None


def out(args, data, text):
    print(json.dumps(data, ensure_ascii=False, indent=1) if args.json else text)


def cmd_next(a):
    rows, log = load(a.schedule)
    r, why = find_next(rows, log)
    if r is None:
        out(a, {"row": None}, "Programa completo: no quedan filas pendientes.")
        return
    _, lastrow = last_record(rows, log)
    changed = lastrow is None or config_key(lastrow) != config_key(r)
    data = {"row": int(r["row"]), "why": why, "wave": r["wave"], "block_id": r["block_id"], "model": r["model"],
            "model_dir": r["model_dir"], "label": r["label"], "cell": r["cell"], "orientation": r["orientation"],
            "z_min": r["z_min_nominal_m"], "support_nominal_m": r["support_nominal_m"], "condition": r["condition"],
            "table": r["table"], "config_changed": changed}
    txt = (f"fila {data['row']} ({why}) | ola {r['wave']} | bloque {r['block_id']}\n"
           f"modelo {r['model']} | etiqueta '{r['label']}' | Z_MIN nominal {r['z_min_nominal_m']} m | "
           f"soporte {r['support_nominal_m']} m\n"
           f"configuración cambia respecto del último intento: {'SI' if changed else 'no'}")
    out(a, data, txt)


def cmd_show(a):
    rows, log = load(a.schedule)
    st = per_row_state(log)
    agg = {"wave": OrderedDict(), "model": OrderedDict()}
    tot = {"hecha": 0, "pendiente": 0, "reintento": 0, "faltante": 0}
    for r in rows:
        s = row_status(int(r["row"]), st)
        tot[s] += 1
        for key in ("wave", "model"):
            d = agg[key].setdefault(r[key], {"total": 0, "hecha": 0, "pendiente": 0, "reintento": 0, "faltante": 0})
            d["total"] += 1
            d[s] += 1
    expl = sum(1 for r in log if r["status"] == "exploratory")
    data = {"total": len(rows), **tot, "exploratory": expl, "por_ola": agg["wave"], "por_modelo": agg["model"]}
    lines = [f"Avance: {tot['hecha']}/{len(rows)} hechas | pendientes {tot['pendiente']} | reintento {tot['reintento']} "
             f"| faltantes {tot['faltante']} | exploratorios {expl}"]
    for title, key in (("Por ola", "wave"), ("Por modelo", "model")):
        lines.append(title + ":")
        for k, d in agg[key].items():
            lines.append(f"  {k:8s} {d['hecha']:3d}/{d['total']:<3d} pend {d['pendiente']:3d} reint {d['reintento']} falt {d['faltante']}")
    out(a, data, "\n".join(lines))


def cmd_last(a):
    rows, log = load(a.schedule)
    if not log:
        out(a, {"last": None}, "Sin registros todavía.")
        return
    rec = log[-1]
    out(a, rec, f"último: fila {rec['row']} | {rec['trial_dir']} | {rec['model']} | '{rec['label']}' | "
                f"{rec['status']}{' (' + rec['cause'] + ')' if rec['cause'] else ''} | {rec['operator']} | {rec['timestamp']}")


def cmd_match(a):
    rows, log = load(a.schedule)
    st = per_row_state(log)
    for r in sorted(rows, key=lambda x: int(x["row"])):
        if (row_status(int(r["row"]), st) in ("pendiente", "reintento") and r["model"] == a.model
                and r["label"].strip().lower() == a.label.strip().lower()):
            out(a, {"row": int(r["row"]), "z_min": r["z_min_nominal_m"]}, f"fila {r['row']}")
            return
    out(a, {"row": None}, "sin coincidencia")


def cmd_record(a):
    rows, log = load(a.schedule)
    byrow = {int(r["row"]): r for r in rows}
    if a.status not in STATUSES:
        sys.exit(f"ERROR: status debe ser {STATUSES}")
    if a.operator not in OPERATORS:
        sys.exit(f"ERROR: operator debe ser {OPERATORS}")
    if a.status == "invalid" and not a.cause:
        sys.exit("ERROR: un intento inválido exige --cause")
    if a.row != 0 and a.row not in byrow:
        sys.exit(f"ERROR: la fila {a.row} no existe en el programa (0 = sin fila)")
    base = os.path.basename(os.path.normpath(a.trial_dir))
    m = re.search(r"trial_(\d+)$", base)
    r = byrow.get(a.row)
    st = per_row_state(log)
    if r is not None and a.status != "exploratory" and not any(x.get("trial_dir") == a.trial_dir for x in log) and row_status(a.row, st) in ("hecha", "faltante"):
        print(f"AVISO: la fila {a.row} ya estaba {row_status(a.row, st)}; se registra igual.", file=sys.stderr)
    rec = {"row": a.row if r else "", "trial_dir": a.trial_dir, "trial_n": int(m.group(1)) if m else "",
           "model": a.model or (r["model"] if r else ""), "label": a.label or (r["label"] if r else ""),
           "status": a.status, "cause": a.cause or "", "operator": a.operator,
           "timestamp": datetime.now().isoformat(timespec="seconds")}
    p = log_path(a.schedule)
    new = not os.path.exists(p)
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(rec)
    print(f"registrado en {p}: fila {rec['row'] or '-'} {rec['status']}" + (f" ({rec['cause']})" if rec["cause"] else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("next", cmd_next), ("show", cmd_show), ("last", cmd_last), ("match", cmd_match), ("record", cmd_record)):
        p = sub.add_parser(name)
        p.add_argument("--schedule", required=True)
        p.add_argument("--json", action="store_true")
        p.set_defaults(fn=fn)
        if name == "match":
            p.add_argument("--model", required=True)
            p.add_argument("--label", required=True)
        if name == "record":
            p.add_argument("--row", type=int, required=True)
            p.add_argument("--trial-dir", required=True)
            p.add_argument("--status", required=True)
            p.add_argument("--cause", default="")
            p.add_argument("--operator", default="agent")
            p.add_argument("--model", default="")
            p.add_argument("--label", default="")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
