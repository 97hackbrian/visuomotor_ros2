#!/usr/bin/env python3
"""Programa de la campaña de evaluación en el xArm5 real (sin ROS; requiere PyYAML).

  python3 tools/xarm5/real_trials/make_eval_schedule.py [--config <yaml>] [--out <csv>]
  python3 tools/xarm5/real_trials/make_eval_schedule.py --check   # verifica el CSV escrito (o el generado) e imprime un resumen

Todo (condiciones, configuraciones, olas, sesiones, semilla) está en eval_campaign_2026-12.yaml.
Dentro de cada bloque (ronda, ola, condición, configuración) los modelos van en una permutación aleatoria reproducible.
"""
import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def model_dir(cfg, model):
    """Ruta del modelo dentro del contenedor."""
    if model in cfg["aliases"]:
        return cfg["aliases"][model]
    return "%s/%s" % (cfg["container_models_dir"].rstrip("/"), model)


def build(cfg):
    """Genera las filas del programa."""
    elev = {t: v["elevation_m"] for t, v in cfg["tables"].items()}
    rows = []
    for rnd in range(1, int(cfg["rounds"]) + 1):
        for ses in cfg["sessions"]:
            wave, table = ses["wave"], ses["table"]
            for cond in ses["conditions"]:
                cdef = cfg["conditions"][cond]
                if cdef["table"] != table:
                    raise SystemExit("condición %s no pertenece a la mesa %s" % (cond, table))
                z_min = round(cfg["base_z_min_m"] + elev[table] + cdef["support_m"], 4)
                models = [m for m in cfg["waves"][wave] if cond in cfg.get("model_only_in", {}).get(m, [cond])]
                for cell, ori in cfg["configs"][cond]:
                    block = "r%d_%s_%s_%s_%s" % (rnd, wave, cond, cell, ori)
                    order = list(models)
                    random.Random("%s:%s" % (cfg["seed"], block)).shuffle(order)
                    for k, m in enumerate(order, 1):
                        rows.append({
                            "round": rnd, "wave": wave, "session": "r%d_%s_%s" % (rnd, wave, table),
                            "table": table, "condition": cond, "block_id": block, "cell": cell,
                            "orientation": ori, "support_nominal_m": cdef["support_m"], "z_min_nominal_m": z_min,
                            "order_in_block": k, "model": m, "model_dir": model_dir(cfg, m),
                            "label": "%s %s %s" % (cond, cell, ori), "status": "pending"})
    for i, r in enumerate(rows, 1):
        r["row"] = i
    return rows


def check(cfg, rows):
    """Verifica las reglas del programa; devuelve la lista de errores."""
    err = []
    forb = {(c, o) for c, o in cfg["forbidden"]}
    seen = Counter()
    for r in rows:
        if (r["cell"], str(r["orientation"])) in forb:
            err.append("combinación prohibida: fila %s %s %s" % (r["row"], r["cell"], r["orientation"]))
        seen[(r["round"], r["wave"], r["model"], r["condition"], r["cell"], str(r["orientation"]))] += 1
    mdir = REPO / cfg["models_dir"]
    for r in rows:
        if r["model"] in cfg["aliases"]:
            ok = r["model_dir"] == cfg["aliases"][r["model"]]
        else:
            ok = (mdir / r["model"]).is_dir() and r["model_dir"] == model_dir(cfg, r["model"])
        if not ok:
            err.append("model_dir inválido en fila %s: %s" % (r["row"], r["model_dir"]))
    for k, n in seen.items():
        if n != 1:
            err.append("aparece %d veces: %s" % (n, k))
    # Cobertura esperada: cada modelo de cada ola en cada (ronda, condición, configuración) donde participa
    exp = set()
    for rnd in range(1, int(cfg["rounds"]) + 1):
        for ses in cfg["sessions"]:
            for cond in ses["conditions"]:
                for m in cfg["waves"][ses["wave"]]:
                    if cond not in cfg.get("model_only_in", {}).get(m, [cond]):
                        continue
                    for cell, ori in cfg["configs"][cond]:
                        exp.add((rnd, ses["wave"], m, cond, cell, str(ori)))
    for k in sorted(exp - set(seen)):
        err.append("falta: %s" % (k,))
    for k in sorted(set(seen) - exp):
        err.append("sobra: %s" % (k,))
    for r in rows:
        for m, conds in cfg.get("model_only_in", {}).items():
            if r["model"] == m and r["condition"] not in conds:
                err.append("%s fuera de %s en fila %s" % (m, conds, r["row"]))
    return err


def summary(rows):
    """Texto con intentos por sesión (en orden), ola, modelo y ronda."""
    out = ["total: %d intentos" % len(rows)]
    ses = []
    for r in rows:
        if r["session"] not in ses:
            ses.append(r["session"])
    for title, key in (("por sesión", "session"), ("por ola", "wave"), ("por modelo", "model"), ("por ronda", "round")):
        c = Counter(r[key] for r in rows)
        keys = ses if key == "session" else sorted(c, key=str)
        out.append("%s: %s" % (title, ", ".join("%s=%d" % (k, c[k]) for k in keys)))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "eval_campaign_2026-12.yaml"))
    ap.add_argument("--out", default=None, help="CSV de salida (defecto: out_csv del YAML)")
    ap.add_argument("--check", action="store_true", help="verifica el programa e imprime el resumen")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    rows = build(cfg)
    out = Path(a.out) if a.out else REPO / cfg["out_csv"]
    if not a.check:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cfg["columns"])
            w.writeheader()
            w.writerows(rows)
        print("escrito: %s (%d filas)" % (out, len(rows)))
    else:
        if out.is_file():  # verifica el CSV escrito, no solo el generado
            with open(out, newline="", encoding="utf-8") as f:
                rows = [dict(r, round=int(r["round"]), row=int(r["row"])) for r in csv.DictReader(f)]
            print("verificando %s" % out)
        else:
            print("CSV inexistente: se verifica el programa generado")
    err = check(cfg, rows)
    for e in err:
        print("ERROR:", e)
    print(summary(rows))
    if a.check:
        print("CHECK OK" if not err else "CHECK FALLA (%d errores)" % len(err))
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
