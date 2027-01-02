"""Evaluación offline de una Diffusion Policy por muestreo completo (DDIM) sobre ventanas de episodios.

Mide lo que el robot ejecutaría, no la pérdida de difusión (la pérdida de validación NO predice el éxito de la
política: Mandlekar et al. 2021, §4.5; Chi et al. 2023). Métricas en la representación absoluta del estado
(``base - home``), comparando el horizonte ejecutable predicho (pasos 1..H-1) con la demostración:

* ``ade_mm`` / ``fde_mm``: error medio / final de posición del horizonte completo.
* ``ade_exec_mm``: error medio sobre los ``n_action_steps`` primeros pasos (lo que realmente se ejecuta).
* ``rot_deg``: error geodésico medio de orientación.
* ``done_*``: exactitud, precisión, exhaustividad y F1 del flag de término en el primer paso ejecutado.
* ``hold_ade_mm`` / ``hold_ade_exec_mm`` / ``hold_fde_mm``: línea base trivial "quedarse quieto" (predicción = pose
  actual). Un modelo útil debe batirla con holgura, pero es una vara BAJA.
* ``cv_ade_mm`` / ``cv_ade_exec_mm`` / ``cv_fde_mm``: línea base cinemática "velocidad constante" (extrapola la
  velocidad de los dos últimos estados observados; no usa la imagen). Es la vara EXIGENTE: con trayectorias suaves
  predice muy bien el corto plazo, aunque no es una política (no arranca desde el reposo ni sabe dónde parar). En
  ``train_real_v7x5v2_relative_ee_e300`` (época 200, val) el modelo la batía al final del horizonte (FDE 18.6 vs.
  21.3 mm) pero no en los primeros pasos (3.6 vs. 1.3 mm en 3 pasos): ver ``tools/diagnose_policy_baselines.py``.
* ``progress_ratio``: desplazamiento predicho / demostrado al final del horizonte (1 = avance correcto; << 1 indica
  política "perezosa" que se detendría en el robot).
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader, Subset


def estimate_action_offset(root, episodes: Sequence[str], max_episodes: int = 8) -> int:
    """Desfase temporal entre la acción y el estado del dataset (posición), para alinear la línea base cinemática.

    Devuelve 0 si ``action[t] ~ state[t]`` (datasets reales VIO: la acción es la pose registrada en t) o 1 si
    ``action[t] ~ state[t+1]`` (la acción es el objetivo del paso siguiente, p. ej. el experto PID simulado).
    """
    group = zarr.open_group(root, mode="r") if isinstance(root, str) else root
    err_same = err_next = 0.0
    for name in list(episodes)[:max(1, int(max_episodes))]:
        s = np.asarray(group[name]["state"][:, :3], dtype=np.float64)
        a = np.asarray(group[name]["action"][:, :3], dtype=np.float64)
        if len(s) < 2:
            continue
        err_same += float(np.linalg.norm(a[:-1] - s[:-1], axis=1).mean())
        err_next += float(np.linalg.norm(a[:-1] - s[1:], axis=1).mean())
    return 0 if err_same <= err_next else 1


def constant_velocity_prediction(states: torch.Tensor, horizon: int, action_offset: int = 0) -> torch.Tensor:
    """Línea base "velocidad constante" para los pasos ejecutables ``t+1 .. t+horizon`` de la acción.

    ``states [B, T_obs, >=3]`` (los dos últimos para la velocidad). El paso ``j`` (0-based, acción ``t+1+j``)
    corresponde a la pose ``t+1+j+action_offset`` (ver :func:`estimate_action_offset`).
    """
    cur = states[:, -1, :3].float()
    if states.shape[1] < 2:
        return cur[:, None, :].expand(-1, horizon, -1).clone()
    vel = cur - states[:, -2, :3].float()
    k = torch.arange(horizon, device=states.device, dtype=torch.float32)[None, :, None] + 1.0 + float(action_offset)
    return cur[:, None, :] + k * vel[:, None, :]


def _geodesic_deg(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    q1 = q1 / q1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    q2 = q2 / q2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    d = (q1 * q2).sum(-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(d))


@torch.no_grad()
def evaluate_sampling(policy, dataset, indices: Sequence[int], device: torch.device, n_action_steps: int,
                      batch_size: int = 128, num_workers: int = 2, seed: int = 0,
                      done_threshold: float = 0.5, action_offset: int = 0) -> Dict[str, float]:
    """``dataset`` debe entregar acciones ABSOLUTAS, sin aumentos ni dropout propioceptivo.

    ``action_offset``: desfase acción/estado del dataset (:func:`estimate_action_offset`) para la línea base cinemática.
    """
    if len(indices) == 0:
        return {}
    was_training = policy.training
    policy.eval()
    loader = DataLoader(Subset(dataset, list(indices)), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=False,
                        multiprocessing_context=("spawn" if num_workers > 0 else None))
    sums = {"ade": 0.0, "fde": 0.0, "ade_exec": 0.0, "rot": 0.0, "hold_ade": 0.0, "hold_ade_exec": 0.0,
            "hold_fde": 0.0, "cv_ade": 0.0, "cv_ade_exec": 0.0, "cv_fde": 0.0, "prog_num": 0.0, "prog_den": 0.0}
    has_velocity = True
    tp = fp = fn = tn = 0
    n = 0
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for batch in loader:
            obs = {"observation.image": batch["observation.image"].to(device, non_blocking=True),
                   "observation.state": batch["observation.state"].to(device, non_blocking=True)}
            # nube de entrada (5b) y selector de herramienta, si el dataset los trae
            for key in ("observation.points", "observation.points_valid", "observation.selector"):
                if key in batch:
                    obs[key] = batch[key].to(device, non_blocking=True)
            gt = batch["action"].to(device)[:, 1:]                       # pasos ejecutables t+1 .. t+H-1
            pred = policy.predict_chunk(obs).float()                      # [B, H-1, A]
            h = min(pred.shape[1], gt.shape[1])
            pred, gt = pred[:, :h], gt[:, :h]
            pos_err = (pred[..., :3] - gt[..., :3]).norm(dim=-1) * 1000.0  # mm
            cur = obs["observation.state"][:, -1, :3].float()
            hold_err = (cur[:, None, :] - gt[..., :3]).norm(dim=-1) * 1000.0
            cv = constant_velocity_prediction(obs["observation.state"], h, action_offset)
            cv_err = (cv - gt[..., :3]).norm(dim=-1) * 1000.0
            has_velocity = has_velocity and obs["observation.state"].shape[1] >= 2
            k = max(1, min(int(n_action_steps), h))
            sums["ade"] += pos_err.mean(1).sum().item()
            sums["fde"] += pos_err[:, -1].sum().item()
            sums["ade_exec"] += pos_err[:, :k].mean(1).sum().item()
            sums["hold_ade"] += hold_err.mean(1).sum().item()
            sums["hold_ade_exec"] += hold_err[:, :k].mean(1).sum().item()
            sums["hold_fde"] += hold_err[:, -1].sum().item()
            sums["cv_ade"] += cv_err.mean(1).sum().item()
            sums["cv_ade_exec"] += cv_err[:, :k].mean(1).sum().item()
            sums["cv_fde"] += cv_err[:, -1].sum().item()
            sums["prog_num"] += (pred[:, -1, :3] - cur).norm(dim=-1).sum().item()
            sums["prog_den"] += (gt[:, -1, :3] - cur).norm(dim=-1).sum().item()
            if pred.shape[-1] >= 7:
                sums["rot"] += _geodesic_deg(pred[..., 3:7], gt[..., 3:7]).mean(1).sum().item()
            if pred.shape[-1] >= 9:
                p_done = pred[:, 0, 8] >= done_threshold
                g_done = gt[:, 0, 8] >= 0.5
                tp += int((p_done & g_done).sum()); fp += int((p_done & ~g_done).sum())
                fn += int((~p_done & g_done).sum()); tn += int((~p_done & ~g_done).sum())
            n += pred.shape[0]
    if was_training:
        policy.train()
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        "n_windows": n,
        "ade_mm": sums["ade"] / n,
        "fde_mm": sums["fde"] / n,
        "ade_exec_mm": sums["ade_exec"] / n,
        "rot_deg": sums["rot"] / n,
        "hold_ade_mm": sums["hold_ade"] / n,
        "hold_ade_exec_mm": sums["hold_ade_exec"] / n,
        "hold_fde_mm": sums["hold_fde"] / n,
        "cv_ade_mm": sums["cv_ade"] / n if has_velocity else float("nan"),
        "cv_ade_exec_mm": sums["cv_ade_exec"] / n if has_velocity else float("nan"),
        "cv_fde_mm": sums["cv_fde"] / n if has_velocity else float("nan"),
        "progress_ratio": sums["prog_num"] / max(1e-9, sums["prog_den"]),
        "done_acc": (tp + tn) / max(1, n),
        "done_precision": prec,
        "done_recall": rec,
        "done_f1": 2 * prec * rec / max(1e-9, prec + rec),
    }


def shared_scenes(root, episodes: Sequence[str]) -> list:
    """Pairs of episodes that are the same scene recorded for two tools (same ``seed``, several tools on the table)."""
    group = zarr.open_group(root, mode="r") if isinstance(root, str) else root
    by_seed: Dict[int, list] = {}
    for name in episodes:
        a = group[name].attrs
        if a.get("tools_on_table") == "all":
            by_seed.setdefault(a["seed"], []).append(name)
    return [tuple(v) for v in by_seed.values() if len(v) == 2 and group[v[0]].attrs["tool"] != group[v[1]].attrs["tool"]]


@torch.no_grad()
def evaluate_choice(policy, dataset, device: torch.device, every: int = 5, still: float = 0.01, until: float = 0.45,
                    batch_size: int = 128, seed: int = 0) -> Dict[str, float]:
    """Does the policy go to the tool it is asked for? On the scenes of ``dataset`` recorded for two tools, A and B.

    The images of the demonstration that goes to A are given to the policy asking for A, for B and for nothing, and it is seen towards
    which of the two places where the flange ended (that of A or that of B) the predicted movement points most. Two moments, apart:

    * with the arm still at the start (less than ``still`` of its way done), which is where the decision is taken: ``choice_own`` is the
      share that goes to A when A is asked for, ``choice_other`` the share that goes to B when B is asked for, with the same images, and
      ``choice_empty`` the share that goes to A with nothing asked for (about a half, if the selector is what decides);
    * already on the way to A (until ``until`` of it): ``choice_change`` is the share that turns towards B when B is asked for. No
      demonstration does that. The movement of the arm gives the destination away, and a network that only copies it would not turn:
      here it is seen how much the selector weighs against that.

    ``dataset`` must give ABSOLUTE actions and the selector, without augmentation.
    """
    tools = list(policy.config.selector_tools)
    pairs = shared_scenes(dataset.root, [n for n, _ in dataset.episodes]) if tools else []
    if not pairs:
        return {}
    index = {f: i for i, f in enumerate(dataset.frames)}
    jobs = []                                                     # (sample, tool of the twin, place of A, place of B, is the arm still?)
    for a, b in [p for pair in pairs for p in (pair, pair[::-1])]:
        xyz, end_b = dataset.low_dim[a][0][:, :3], dataset.low_dim[b][0][-1, :3]
        gone = np.linalg.norm(xyz - xyz[0], axis=1)
        gone = gone / max(gone[-1], 1e-9)
        k0, k1, k2 = dataset.n_obs_steps - 1, int(np.argmax(gone > still)), int(np.argmax(gone > until))
        twin = tools.index(dataset.root[b].attrs["tool"])
        jobs += [(index[a, k], twin, xyz[-1], end_b, k < k1) for k in [*range(k0, max(k1, k0 + 1), every), *range(max(k1 + 2, k0 + 1), k2, every)]]
    was_training = policy.training
    policy.eval()
    hits = {"own": [], "other": [], "empty": [], "change": []}
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        for s0 in range(0, len(jobs), batch_size):
            part = jobs[s0:s0 + batch_size]
            items = [dataset[j[0]] for j in part]
            obs = {k: torch.stack([it[k] for it in items]).to(device) for k in items[0] if k.startswith("observation.")}
            own = obs["observation.selector"]
            other = torch.nn.functional.one_hot(torch.tensor([j[1] for j in part]), len(tools)).to(own)
            at_rest = np.array([j[4] for j in part])
            cur = obs["observation.state"][:, -1, :3].float()
            to_a, to_b = (torch.nn.functional.normalize(torch.tensor(np.stack([j[k] for j in part]), dtype=torch.float32,
                                                                     device=device) - cur, dim=-1) for k in (2, 3))

            def goes_to_a(selector):
                torch.manual_seed(seed + s0)
                move = policy.predict_chunk({**obs, "observation.selector": selector}).float()[:, -1, :3] - cur
                return ((move * to_a).sum(-1) > (move * to_b).sum(-1)).cpu().numpy()
            a_own, b_other, a_empty = goes_to_a(own), ~goes_to_a(other), goes_to_a(torch.zeros_like(own))
            for name, x in (("own", a_own[at_rest]), ("other", b_other[at_rest]), ("empty", a_empty[at_rest]), ("change", b_other[~at_rest])):
                hits[name].append(x)
    if was_training:
        policy.train()
    hits = {k: np.concatenate(v) for k, v in hits.items()}
    return {"choice_windows": len(hits["own"]), **{f"choice_{k}": float(v.mean()) if len(v) else float("nan") for k, v in hits.items()}}


@torch.no_grad()
def evaluate_denoising_loss(policy, dataset, indices: Sequence[int], device: torch.device, batch_size: int = 128,
                            num_workers: int = 2, seed: int = 0) -> float:
    """Pérdida de difusión media (ruido y timesteps fijos por semilla) en la representación de entrenamiento."""
    if len(indices) == 0:
        return float("nan")
    was_training = policy.training
    policy.eval()
    loader = DataLoader(Subset(dataset, list(indices)), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=False,
                        multiprocessing_context=("spawn" if num_workers > 0 else None))
    total, n = 0.0, 0
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            loss = policy.forward(batch)["loss"]
            total += float(loss.item()) * batch["action"].shape[0]
            n += batch["action"].shape[0]
    if was_training:
        policy.train()
    return total / max(1, n)


def fixed_subset(n_total: int, n: int, seed: int) -> np.ndarray:
    """Subconjunto reproducible de índices (todos si ``n <= 0`` o ``n >= n_total``)."""
    if n <= 0 or n >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, size=n, replace=False))
