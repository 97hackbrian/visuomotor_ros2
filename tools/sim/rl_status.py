#!/usr/bin/env python3
"""Resumen compacto del estado de un fine-tuning RL (DPPO) en simulación.

Solo lee los archivos que escribe el nodo RL en ``<run_dir>``
(``rl_iterations.csv``, ``rl_episodes.csv``, ``live_status.json``,
``run_config.json``). Tolera archivos ausentes o a medio escribir. Sin ROS.

Uso:
    python3 tools/sim/rl_status.py --run-dir visuomotor_core/outputs/<run> [--json] [--tz-offset +0100]
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

OUTCOME_LETTER = {
    "success": "S", "time_limit": "T", "dropped": "D",
    "out_of_workspace": "W", "sim_timeout": "X",
}
STALL_FACTOR = 3.0


def _num(v):
    """Convierte a float; devuelve None si no es un número finito."""
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    """Lee un CSV ignorando filas incompletas (p. ej. la última a medio escribir)."""
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return []
            rows = []
            for r in reader:
                if len(r) != len(header):
                    continue
                rows.append(dict(zip(header, r)))
            return rows
    except (OSError, csv.Error):
        return []


def read_json(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def wilson_ci(k: int, n: int, z: float = 1.96):
    """Intervalo de Wilson al 95 % para una proporción; (None, None) si n = 0."""
    if n <= 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    mitad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centro - mitad), min(1.0, centro + mitad))


def parse_tz_offset(text: Optional[str]) -> timezone:
    """'+0100', '-03:00' o '5.5' (horas) -> timezone; None -> zona local del sistema."""
    if not text:
        return datetime.now().astimezone().tzinfo
    t = text.strip()
    try:
        if ":" in t or (len(t) in (5,) and t[0] in "+-"):
            sign = -1 if t[0] == "-" else 1
            t = t.lstrip("+-").replace(":", "")
            return timezone(sign * timedelta(hours=int(t[:2]), minutes=int(t[2:4] or 0)))
        return timezone(timedelta(hours=float(t)))
    except ValueError:
        return datetime.now().astimezone().tzinfo


def parse_ts(s) -> Optional[float]:
    """ISO 8601 (con o sin 'Z') o epoch -> segundos epoch UTC."""
    if s is None or s == "":
        return None
    x = _num(s)
    if x is not None:
        return x
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()
    except ValueError:
        return None


def _mtime(path: str) -> Optional[float]:
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def dir_size_gb(path: str) -> Optional[float]:
    total = 0
    try:
        for root, _, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    except OSError:
        return None
    return total / 1e9


def window_success(episodes: List[Dict[str, str]], n: int) -> dict:
    last = episodes[-n:]
    k = sum(1 for e in last if str(e.get("success", "")).strip().lower() in ("1", "true", "1.0"))
    lo, hi = wilson_ci(k, len(last))
    return {"n": len(last), "successes": k,
            "rate": (k / len(last)) if last else None, "ci_low": lo, "ci_high": hi}


def compute_status(run_dir: str, now: Optional[float] = None) -> dict:
    """Calcula el estado del run como diccionario serializable."""
    now = time.time() if now is None else now
    it_path = os.path.join(run_dir, "rl_iterations.csv")
    ep_path = os.path.join(run_dir, "rl_episodes.csv")
    live_path = os.path.join(run_dir, "live_status.json")
    iters = read_csv_rows(it_path)
    eps = read_csv_rows(ep_path)
    live = read_json(live_path)
    cfg = read_json(os.path.join(run_dir, "run_config.json"))

    total = _num(cfg.get("n_iterations"))
    total = int(total) if total is not None else None
    last_it = iters[-1] if iters else {}
    it_num = _num(last_it.get("iteration"))
    live_it = _num(live.get("iteration"))
    cur_it = int(live_it) if live_it is not None else (int(it_num) if it_num is not None else None)

    # Tiempo medio por iteración: suma de rollout + update; si falta, diferencias de sello.
    durs = []
    for r in iters:
        a, b = _num(r.get("wall_rollout_s")), _num(r.get("wall_update_s"))
        if a is not None and b is not None:
            durs.append(a + b)
    if not durs:
        ts = [parse_ts(r.get("timestamp_utc")) for r in iters]
        ts = [t for t in ts if t is not None]
        durs = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    mean_it_s = (sum(durs) / len(durs)) if durs else None

    last_ts = parse_ts(last_it.get("timestamp_utc"))
    eta = None
    if mean_it_s is not None and total is not None and iters:
        base = last_ts if last_ts is not None else now
        # Restantes = total - iteraciones ya registradas (no depende de si 'iteration' parte de 0 o 1).
        eta = base + max(0.0, total - len(iters)) * mean_it_s
    # Antigüedad del último registro: el más reciente entre CSV y estado vivo.
    mts = [m for m in (_mtime(it_path), _mtime(ep_path)) if m is not None]
    last_write = max(mts) if mts else None
    age_s = (now - last_write) if last_write is not None else None
    live_ts = parse_ts(live.get("timestamp"))
    live_age = (now - live_ts) if live_ts is not None else None
    stalled = bool(age_s is not None and mean_it_s and age_s > STALL_FACTOR * mean_it_s
                   and (live_age is None or live_age > STALL_FACTOR * mean_it_s))

    letters = "".join(OUTCOME_LETTER.get(str(e.get("outcome", "")).strip(), "?") for e in eps[-10:])
    stop_flag = os.path.exists(os.path.join(run_dir, "STOP"))
    disk_gb = dir_size_gb(run_dir) if os.path.isdir(run_dir) else None
    free_gb = None
    try:
        free_gb = shutil.disk_usage(run_dir if os.path.isdir(run_dir) else ".").free / 1e9
    except OSError:
        pass

    def f(key):
        return _num(last_it.get(key))

    return {
        "run_dir": run_dir,
        "exists": os.path.isdir(run_dir),
        "now": now,
        "iteration": cur_it,
        "iterations_logged": len(iters),
        "n_iterations": total,
        "phase": live.get("phase"),
        "episode_id": live.get("episode_id"),
        "env_steps_in_episode": live.get("env_steps_in_episode"),
        "spawn_region": live.get("spawn_region"),
        "spawn_x": live.get("spawn_x"),
        "spawn_y": live.get("spawn_y"),
        "episodes_logged": len(eps),
        "success_last20": window_success(eps, 20),
        "success_last50": window_success(eps, 50),
        "last10_outcomes": letters,
        "approx_kl": f("approx_kl_mean"),
        "clipfrac": f("clipfrac_mean"),
        "policy_loss": f("policy_loss"),
        "critic_loss": f("critic_loss"),
        "bc_loss": f("bc_loss"),
        "mean_iter_s": mean_it_s,
        "eta_epoch": eta,
        "last_record_age_s": age_s,
        "live_age_s": live_age,
        "stalled": stalled,
        "stop_requested": stop_flag,
        "disk_gb": disk_gb,
        "disk_free_gb": free_gb,
    }


def _fmt_hms(sec: Optional[float]) -> str:
    if sec is None:
        return "n/a"
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m{sec % 60:02d}s"


def _fmt_pct(w: dict) -> str:
    if not w["n"]:
        return "n/a"
    return (f"{100 * w['rate']:.0f}% ({w['successes']}/{w['n']}, "
            f"CI95 {100 * w['ci_low']:.0f}-{100 * w['ci_high']:.0f}%)")


def _fmt_val(v, spec=".4g"):
    return "n/a" if v is None else format(v, spec)


def eta_str(st: dict, tz: timezone) -> str:
    if st.get("eta_epoch") is None:
        return "n/a"
    return datetime.fromtimestamp(st["eta_epoch"], tz).strftime("%Y-%m-%d %H:%M %z")


def format_text(st: dict, tz: timezone) -> str:
    if not st["exists"]:
        return f"[rl_status] run directory not found: {st['run_dir']}"
    tot = st["n_iterations"] if st["n_iterations"] is not None else "?"
    it = st["iteration"] if st["iteration"] is not None else "-"
    lines = [
        f"RL run: {os.path.basename(os.path.normpath(st['run_dir']))}",
        f"  iteration {it}/{tot}  phase={st['phase'] or 'n/a'}  "
        f"episode={st['episode_id'] if st['episode_id'] is not None else 'n/a'} "
        f"({st['env_steps_in_episode'] if st['env_steps_in_episode'] is not None else '?'} steps)  "
        f"region={st['spawn_region'] or 'n/a'}",
        f"  episodes logged: {st['episodes_logged']}   iterations logged: {st['iterations_logged']}",
        f"  success last20: {_fmt_pct(st['success_last20'])}",
        f"  success last50: {_fmt_pct(st['success_last50'])}",
        f"  last 10 outcomes: {st['last10_outcomes'] or 'n/a'}  (S ok, T time, D dropped, W out of workspace, X sim timeout)",
        f"  approx_kl={_fmt_val(st['approx_kl'])}  clipfrac={_fmt_val(st['clipfrac'])}  "
        f"policy_loss={_fmt_val(st['policy_loss'])}  critic_loss={_fmt_val(st['critic_loss'])}  "
        f"bc_loss={_fmt_val(st['bc_loss'])}",
        f"  mean iteration time: {_fmt_hms(st['mean_iter_s'])}   ETA: {eta_str(st, tz)}",
        f"  last record age: {_fmt_hms(st['last_record_age_s'])}   "
        f"live_status age: {_fmt_hms(st['live_age_s'])}",
        f"  disk: run {_fmt_val(st['disk_gb'], '.2f')} GB, free {_fmt_val(st['disk_free_gb'], '.1f')} GB",
    ]
    if st["stop_requested"]:
        lines.append("  NOTE: STOP file present (clean stop requested)")
    if st["stalled"]:
        lines.append("  WARNING: no new records for more than 3x the mean iteration time (TRAINING STALLED?)")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--json", action="store_true", help="salida JSON para máquinas")
    ap.add_argument("--tz-offset", default=None, help="p. ej. +0100; por defecto la zona del sistema")
    a = ap.parse_args(argv)
    st = compute_status(a.run_dir)
    tz = parse_tz_offset(a.tz_offset)
    if a.json:
        st = dict(st)
        st["eta_local"] = eta_str(st, tz)
        print(json.dumps(st, indent=2))
    else:
        print(format_text(st, tz))
    return 0


if __name__ == "__main__":
    sys.exit(main())
