#!/usr/bin/env python3
"""Lógica de decisión de ``tools/sim/rl_supervisor.sh``: ¿terminó el trabajo? ¿hay estado para reanudar? ¿está al día?

Solo lee archivos (no escribe nada) y no necesita ROS. Cada subcomando imprime líneas ``clave=valor`` que el
supervisor lee en bash (los valores son números, 0/1 o palabras simples).

    python3 tools/sim/rl_supervisor_logic.py train-state --run-dir DIR --iterations N --stale-s S
    python3 tools/sim/rl_supervisor_logic.py run-started --run-dir DIR      # exit 0 si el run ya empezó, 1 si no
    python3 tools/sim/rl_supervisor_logic.py eval-state  --out-dir DIR --stale-s S --eval-args "<args de eval_sharded.sh>"
"""
import argparse
import csv
import glob
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_common import mtime as _mtime  # noqa: E402


def _read_json(path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _newest_mtime(paths: Sequence[str]) -> Optional[float]:
    ms = [m for m in (_mtime(p) for p in paths) if m is not None]
    return max(ms) if ms else None


def _read_rows(path) -> List[Dict[str, str]]:
    """Filas completas de un CSV (ignora la última a medio escribir); [] si falta o no se puede leer."""
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            rd = csv.reader(f)
            header = next(rd, None)
            if not header:
                return []
            return [dict(zip(header, r)) for r in rd if len(r) == len(header)]
    except (OSError, csv.Error):
        return []


def _to_int(v) -> Optional[int]:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _age(now: float, m: Optional[float]) -> Optional[float]:
    return None if m is None else max(0.0, now - m)


def has_resume_state(run_dir) -> bool:
    """True si ``last/``, ``last.old/`` o algún ``checkpoints/iter_N`` tienen ``rl_state.pt``
    (los mismos candidatos que usa el nodo RL al reanudar; ``visuomotor_ros2.io_utils.resume_candidates``)."""
    run = Path(run_dir)
    if (run / "last" / "rl_state.pt").exists() or (run / "last.old" / "rl_state.pt").exists():
        return True
    ck = run / "checkpoints"
    if ck.is_dir():
        for d in ck.iterdir():
            if d.name.startswith("iter_") and d.name[5:].isdigit() and (d / "rl_state.pt").exists():
                return True
    return False


def run_started(run_dir) -> bool:
    """Definición ÚNICA de "run iniciado" (la usan el supervisor y ``rl_sim_session.sh``): hay artefactos que escribe
    ``rl_train_node.py`` (``run_config.json``, estado ``last/``/``last.old/``, ``checkpoints/`` o un CSV de iteraciones
    o episodios con datos; con datos, el nodo sin ``resume`` se niega a mezclarlos). Ignora lo que ponen los
    lanzadores (``supervisor.log``, ``supervisor_restarts.txt``, ``train.log``, ``camera_resolution.txt``, STOP)."""
    run = Path(run_dir)
    if not run.is_dir():
        return False
    if (run / "run_config.json").exists() or (run / "last").exists() or (run / "last.old").exists() \
            or (run / "checkpoints").exists():
        return True
    for name in ("rl_iterations.csv", "rl_episodes.csv"):
        f = run / name
        if f.exists() and f.stat().st_size > 0:
            return True
    return False


# --------------------------------------------------------------------------- entrenamiento
def train_state(run_dir, iterations: int, stale_s: float, now: Optional[float] = None) -> Dict[str, object]:
    """Estado del entrenamiento RL. ``finished``: la última iteración registrada en ``rl_iterations.csv`` llegó a
    ``iterations``, o el nodo marcó ``phase="finished"`` con su iteración >= ``iterations``."""
    now = time.time() if now is None else now
    run = Path(run_dir)
    live_path = run / "live_status.json"
    live = _read_json(live_path)
    rows = _read_rows(run / "rl_iterations.csv")
    its = [i for i in (_to_int(r.get("iteration")) for r in rows) if i is not None]
    last_it = max(its) if its else 0
    live_it = _to_int(live.get("iteration"))
    phase = str(live.get("phase", "")) if live else ""
    finished = last_it >= iterations or (phase == "finished" and live_it is not None and live_it >= iterations)
    age = _age(now, _mtime(live_path))
    return {
        "finished": int(finished),
        "has_state": int(has_resume_state(run)),
        "started": int(run_started(run)),
        "run_exists": int(run.is_dir()),
        "last_iteration": last_it,
        "phase": phase or "none",
        "status_age_s": "none" if age is None else int(age),
        "stale": int(age is None or age > stale_s),
        "stop_requested": int((run / "STOP").exists()),
    }


# --------------------------------------------------------------------------- evaluación
def _eval_plan(eval_args: str) -> Tuple[int, int]:
    """(poses de este conjunto, modelos) esperados según los argumentos de la evaluación.

    Usa ``select_poses`` y ``parse_models`` de ``eval_policies_sim.py`` para no duplicar la selección."""
    sys.path.insert(0, str(HERE))
    import eval_policies_sim as ev  # noqa: E402  (necesita numpy y visuomotor_ros2; sin torch ni ROS al importar)

    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--models", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tiers", default="")
    ap.add_argument("--seed", type=int, default=0)
    a, _ = ap.parse_known_args(shlex.split(eval_args))
    doc = json.loads(Path(a.poses).read_text())
    poses = ev.select_poses(doc, a.split, [t for t in a.tiers.split(",") if t], 0, 1)
    return len(poses), len(ev.parse_models(a.models))


def eval_state(out_dir, stale_s: float, eval_args: str, now: Optional[float] = None) -> Dict[str, object]:
    """Estado de la evaluación en paralelo.

    ``finished``: cada modelo tiene tantas filas únicas (en los ``eval_d*.csv`` y ``eval_episodes.csv``) como poses
    del conjunto. No se usa ``phase="finished"`` de ``eval_live_status.json``: los fragmentos comparten ese nombre
    de archivo (se pisan) y un fragmento sin trabajo pendiente no lo escribe. ``needs_merge``: terminó y el CSV unido
    falta o tiene menos filas que los fragmentos. ``stale``: ningún status, CSV ni log se tocó en ``stale_s``."""
    now = time.time() if now is None else now
    out = Path(out_dir)
    frag = sorted(glob.glob(str(out / "eval_d*.csv")))
    merged = out / "eval_episodes.csv"
    n_poses, n_models = _eval_plan(eval_args)
    status_files = sorted(glob.glob(str(out / "eval_live_status*.json")))
    phases = sorted({str(_read_json(p).get("phase", "")) for p in status_files} - {""})

    def keys(paths) -> set:
        ks = set()
        for p in paths:
            for r in _read_rows(p):
                ks.add((r.get("model_id", ""), r.get("pose_set", ""), r.get("pose_id", ""), _to_int(r.get("seed"))))
        return ks

    kfrag = keys(frag)
    per_model: Dict[str, int] = {}
    for m, _ps, _pid, _sd in kfrag | keys([merged]):
        per_model[m] = per_model.get(m, 0) + 1
    models_done = sum(1 for c in per_model.values() if c >= n_poses)
    finished = n_poses > 0 and n_models > 0 and models_done >= n_models
    n_merged = len(keys([merged]))
    activity = _newest_mtime(status_files + frag + glob.glob(str(out / "eval_d*.log")))
    age = _age(now, activity)
    return {
        "finished": int(finished),
        "expected_rows": n_poses * n_models,
        "done_rows": len(kfrag | keys([merged])),
        "needs_merge": int(finished and n_merged < len(kfrag)),
        "has_state": int(bool(frag)),
        "phases": ",".join(phases) or "none",
        "status_age_s": "none" if age is None else int(age),
        "stale": int(age is None or age > stale_s),
    }


def _print(d: Dict[str, object]) -> None:
    for k, v in d.items():
        print(f"{k}={v}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-state")
    t.add_argument("--run-dir", required=True)
    t.add_argument("--iterations", type=int, required=True)
    t.add_argument("--stale-s", type=float, required=True)
    r = sub.add_parser("run-started")
    r.add_argument("--run-dir", required=True)
    e = sub.add_parser("eval-state")
    e.add_argument("--out-dir", required=True)
    e.add_argument("--stale-s", type=float, required=True)
    e.add_argument("--eval-args", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "train-state":
            _print(train_state(a.run_dir, a.iterations, a.stale_s))
        elif a.cmd == "run-started":
            return 0 if run_started(a.run_dir) else 1
        else:
            _print(eval_state(a.out_dir, a.stale_s, a.eval_args))
    except Exception as ex:  # el supervisor trata el error como "estado desconocido" y no relanza
        print(f"error: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
