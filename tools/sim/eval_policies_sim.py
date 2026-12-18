#!/usr/bin/env python3
"""Evaluación de políticas (Diffusion Policy base vs. ajustadas con RL) en Isaac Sim sobre poses preregistradas.

Entrada: ``eval_poses.json`` (``tools/sim/make_eval_poses.py``) y uno o más modelos. Para cada pose se corren
TODOS los modelos seguidos (pares en condiciones parecidas del simulador). Política determinista (DDIM eta=0) y
ruido inicial común: en el macro-paso m de la pose p, el ruido sale de un ``torch.Generator`` sembrado con un
hash estable de (seed, pose_id, m), igual para todos los modelos. Reanudable: salta las filas
(model_id, pose_set, pose_id, seed) que ya estén en el CSV. Salida: ``eval_episodes.csv`` (lo lee
``tools/sim/analyze_rl_eval.py``) y ``eval_live_status.json`` (atómico).

Uso (con la simulación y el ROS del contenedor en marcha):
    python3 tools/sim/eval_policies_sim.py --models base=/ros/visuomotor_core/outputs/train_500_dataV7_fixed,rl1=RUTA \
        --poses eval_poses.json --split test --out-csv DIR/eval_episodes.csv
    # recorte ampliado solo para el modelo base: repetir --models con otro --clip-sample-range en otra corrida;
    # el model_id lleva el sufijo _clip<valor> cuando el recorte no es el del modelo.
    ... --dry-run     # sin ROS ni simulación: carga los modelos, muestra el plan y hace un act() sintético

Con varias instancias (``--shard k --num-shards n``) usar un CSV por instancia (varias escriben el mismo
archivo solo de forma segura si cada fila cabe en un único write; no se garantiza).
"""
import argparse
import csv
import hashlib
import json
import logging
import math
import os
import socket
import sys
import threading
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_eval_poses import signed_distance_to_polygon  # noqa: E402
from visuomotor_ros2.io_utils import repair_csv_tail  # noqa: E402

log = logging.getLogger("eval_policies_sim")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 2   # 2: agrega n_sim_instances (al final)
COLUMNS = [
    "schema_version", "model_id", "model_path", "model_sha256", "pose_set", "pose_id", "tier", "split",
    "spawn_x", "spawn_y", "spawn_z", "spawn_yaw", "obj_init_x_lb", "obj_init_y_lb", "obj_init_z_lb", "ood_dist_m",
    "seed", "outcome", "success", "env_steps", "sim_time_s", "time_to_success_s", "grasped", "lifted",
    "min_dist_tcp_obj_m", "max_lift_m", "done_first_step", "done_at_success", "false_done_count", "path_length_m",
    "wall_s", "timestamp_utc", "host", "git_commit", "instance_id", "n_sim_instances",
]
FALLBACK_HZ = 20.0   # solo si no llega /clock: tiempo de simulación = pasos / FALLBACK_HZ


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, default=str)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- números aleatorios comunes
def common_noise_seed(seed: int, pose_id: str, macro_step: int) -> int:
    """Semilla estable (no usa ``hash()``) del ruido inicial de la pose ``pose_id`` en el macro-paso ``macro_step``."""
    return zlib.crc32(f"{int(seed)}|{pose_id}|{int(macro_step)}".encode("utf-8")) & 0xFFFFFFFF


def make_generator(device, seed: int, pose_id: str, macro_step: int):
    """``torch.Generator`` en ``device`` sembrado con ``common_noise_seed``."""
    import torch
    g = torch.Generator(device=device)
    g.manual_seed(common_noise_seed(seed, pose_id, macro_step))
    return g


# --------------------------------------------------------------------------- modelos
def parse_models(text: str) -> List[Tuple[str, str]]:
    """'id=ruta,id2=ruta2' -> [(id, ruta)]."""
    out = []
    for item in [t for t in text.split(",") if t.strip()]:
        mid, sep, path = item.partition("=")
        if not sep or not mid.strip() or not path.strip():
            raise ValueError(f"--models inválido: {item!r} (formato id=ruta)")
        out.append((mid.strip(), path.strip()))
    if len({m for m, _ in out}) != len(out):
        raise ValueError("ids de modelo repetidos en --models")
    return out


def native_clip(model_dir: Path) -> float:
    """``clip_sample_range`` del config.json del modelo (1.0 si no lo trae)."""
    cfg = json.loads((model_dir / "config.json").read_text())
    return float(cfg.get("clip_sample_range", 1.0))


def parse_float_list(text: str) -> List[float]:
    """'1.8,1.8,1,1,1,1,1,1,1' -> [floats] (vacío -> [])."""
    return [float(t) for t in text.split(",") if t.strip()]


def effective_model_id(model_id: str, clip: float, native: float, per_dim: Optional[Sequence[float]] = None) -> str:
    """Sufijo del recorte si no es el del modelo.

    Escalar >0 distinto del nativo: ``_clip<valor>``. Por dimensión: ``_clipxy<valor>`` si solo x e y difieren del
    nativo y valen lo mismo; si no, ``_clipd`` + los rangos unidos por '-' (formato %g); sin sufijo si todos son el nativo.
    """
    if per_dim:
        pd = [float(v) for v in per_dim]
        if all(abs(v - native) <= 1e-9 for v in pd):
            return model_id
        if len(pd) >= 3 and abs(pd[0] - pd[1]) <= 1e-9 and abs(pd[0] - native) > 1e-9 \
                and all(abs(v - native) <= 1e-9 for v in pd[2:]):
            return f"{model_id}_clipxy{pd[0]:g}"
        return f"{model_id}_clipd" + "-".join(f"{v:g}" for v in pd)
    if clip > 0.0 and abs(clip - native) > 1e-9:
        return f"{model_id}_clip{clip:g}"
    return model_id


class LoadedModel:
    def __init__(self, model_id: str, path: Path, sha: str, adapter, clip_effective: float, build_args=None):
        self.model_id, self.path, self.sha256, self.adapter, self.clip_effective = model_id, path, sha, adapter, clip_effective
        self.build_args = build_args or {}
        self.shadow_adapter = None        # solo con --shadow-clip-range-per-dim
        self.shadow_key: Optional[Tuple[float, ...]] = None


def _dppo_config(denoising_steps: int, act_steps: int, clip: float, per_dim: Optional[Sequence[float]],
                 sampling: Optional[Dict[str, Any]] = None):
    """``DPPOConfig`` con el recorte escalar o por dimensión (excluyentes)."""
    import dataclasses
    from visuomotor_core.models.dppo_adapter import DPPOConfig
    if per_dim and clip > 0.0:
        raise ValueError("el recorte escalar y el recorte por dimensión son excluyentes")
    kw = dict(denoising_steps=denoising_steps, ft_denoising_steps=denoising_steps, eta=0.0, act_steps=act_steps)
    if sampling:       # muestreo estocástico como el rollout del RL
        kw.update(eta=float(sampling["eta"]), min_sampling_denoising_std=float(sampling["min_sampling_std"]),
                  min_logprob_denoising_std=float(sampling["min_logprob_std"]),
                  explore_dims=[int(d) for d in sampling["explore_dims"]])
    if per_dim:
        if "clip_sample_range_per_dim" not in {f.name for f in dataclasses.fields(DPPOConfig)}:
            raise RuntimeError("DPPOConfig aún no tiene clip_sample_range_per_dim")
        kw["clip_sample_range_per_dim"] = [float(v) for v in per_dim]
    else:
        kw["clip_sample_range"] = float(clip)
    return DPPOConfig(**kw)


def load_models(specs: Sequence[Tuple[str, str]], clip_sample_range: float, denoising_steps: int, act_steps: int,
                device: str = "cuda", clip_per_dim: Optional[Sequence[float]] = None,
                sampling: Optional[Dict[str, Any]] = None) -> List[LoadedModel]:
    """Carga cada modelo con ``DPPOPolicyAdapter`` (todos los pasos de denoising con el modelo cargado)."""
    import torch
    from visuomotor_core.models.dppo_adapter import DPPOPolicyAdapter
    torch.backends.cudnn.allow_tf32 = False   # FP32 estricto, como rl_train_node
    models = []
    for mid, p in specs:
        d = Path(p)
        st = d / "model.safetensors"
        if not st.exists():
            raise FileNotFoundError(f"{mid}: no existe {st}")
        cfg = _dppo_config(denoising_steps, act_steps, clip_sample_range, clip_per_dim, sampling)
        ad = DPPOPolicyAdapter(pretrained_path=d, dppo_config=cfg, critic_type="vit", device=device)
        ad.eval()
        eid = effective_model_id(mid, clip_sample_range, native_clip(d), clip_per_dim)
        if sampling:
            eid += f"_stoch_eta{float(sampling['eta']):g}_std{float(sampling['min_sampling_std']):g}"
        eff = float(getattr(ad, "clip_sample_range", -1.0))
        log.info("modelo %s -> %s (recorte efectivo %s)", eid, d, clip_per_dim if clip_per_dim else f"{eff:.3g}")
        models.append(LoadedModel(eid, d, sha256_file(st), ad, eff,
                                  {"denoising_steps": denoising_steps, "act_steps": act_steps, "device": device,
                                   "sampling": sampling}))
    return models


def obs_to_tensors(obs: Dict[str, np.ndarray], device) -> Dict[str, Any]:
    import torch
    return {
        "observation.state": torch.from_numpy(np.asarray(obs["observation.state"])).float().unsqueeze(0).to(device),
        "observation.image": torch.from_numpy(np.asarray(obs["observation.image"])).float().unsqueeze(0).to(device),
    }


def act_macro(model: LoadedModel, obs: Dict[str, np.ndarray], seed: int, pose_id: str, macro_step: int) -> np.ndarray:
    """Acciones ejecutadas ``[act_steps, 9]`` con el ruido común.

    Determinista (DDIM eta=0) o, si el modelo se cargó con ``sampling``, estocástica como el rollout del RL; en ambos
    casos el mismo generador re-sembrado por (semilla, pose, macro-paso) fija el ruido inicial y el de exploración."""
    import torch
    dev = model.adapter.device
    with torch.no_grad():
        enc = model.adapter.encode_obs(obs_to_tensors(obs, dev))
        a = model.adapter.sample_actions_with_chain(
            enc, deterministic=not model.build_args.get("sampling"),
            generator=make_generator(dev, seed, pose_id, macro_step))["actions"]
    return a[0].float().cpu().numpy()


SHADOW_COLUMNS = ["model_id", "pose_id", "tier", "macro_step", "max_abs_diff_xyz_m", "max_abs_diff_norm"]


def _set_clip(adapter, r: float) -> None:
    for sch in (adapter.actor.noise_scheduler, adapter.actor_ft.noise_scheduler):
        sch.register_to_config(clip_sample_range=float(r))


def act_macro_shadow(model: LoadedModel, obs: Dict[str, np.ndarray], seed: int, pose_id: str, macro_step: int,
                     shadow_clip: Optional[float] = None, shadow_per_dim: Optional[Sequence[float]] = None
                     ) -> Tuple[np.ndarray, Optional[Dict[str, float]]]:
    """Como ``act_macro`` y, si ``shadow_clip`` > 0, calcula SIN ejecutarla la acción con ese recorte (misma observación
    codificada y mismo generador re-sembrado). Devuelve (acciones ejecutadas, diferencias) con
    ``max_abs_diff_xyz_m`` (acciones ejecutadas desnormalizadas) y ``max_abs_diff_norm`` (todas las dims, normalizado).
    No se calcula la fracción de x0 fuera de ±1: el recorte ocurre dentro del scheduler y no queda expuesto."""
    import torch
    ad = model.adapter
    dev = ad.device
    det = not model.build_args.get("sampling")
    with torch.no_grad():
        enc = ad.encode_obs(obs_to_tensors(obs, dev))
        out = ad.sample_actions_with_chain(enc, deterministic=det, generator=make_generator(dev, seed, pose_id, macro_step))
        acts = out["actions"][0].float().cpu().numpy()
        if shadow_per_dim:
            # el recorte por dimensión no es un único escalar del scheduler: segundo adaptador con ese recorte
            # (mismos pesos y mismo encoder, así que se reutilizan los rasgos ya codificados)
            key = tuple(float(v) for v in shadow_per_dim)
            if model.shadow_adapter is None or model.shadow_key != key:
                from visuomotor_core.models.dppo_adapter import DPPOPolicyAdapter
                ba = model.build_args
                model.shadow_adapter = DPPOPolicyAdapter(
                    pretrained_path=model.path, critic_type="vit", device=str(ba["device"]),
                    dppo_config=_dppo_config(ba["denoising_steps"], ba["act_steps"], -1.0, key, ba.get("sampling")))
                model.shadow_adapter.eval()
                model.shadow_key = key
            sh = model.shadow_adapter.sample_actions_with_chain(
                enc, deterministic=det, generator=make_generator(dev, seed, pose_id, macro_step))
        elif shadow_clip and shadow_clip > 0:
            orig = model.clip_effective
            _set_clip(ad, shadow_clip)
            try:
                sh = ad.sample_actions_with_chain(enc, deterministic=det,
                                                  generator=make_generator(dev, seed, pose_id, macro_step))
            finally:
                _set_clip(ad, orig)
        else:
            return acts, None
    k0 = ad.policy_config.n_obs_steps - 1
    k1 = k0 + ad.cfg.act_steps
    n_a, n_b = out["chains"][0, -1, k0:k1], sh["chains"][0, -1, k0:k1]
    return acts, {
        "max_abs_diff_xyz_m": float((out["actions"][0, :, :3] - sh["actions"][0, :, :3]).abs().max()),
        "max_abs_diff_norm": float((n_a - n_b).abs().max()),
    }


def append_shadow_row(path: Path, row: Dict[str, Any]) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SHADOW_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in SHADOW_COLUMNS})
        fh.flush()
        os.fsync(fh.fileno())


def shadow_csv_path(out_csv: Path) -> Path:
    return out_csv.with_name(out_csv.stem + "_shadow_clip.csv")


def synthetic_obs(n_obs: int = 2, image_size: int = 256, seed: int = 0) -> Dict[str, np.ndarray]:
    """Observación sintética con la forma de las del entorno (para el ``--dry-run`` y las pruebas)."""
    rng = np.random.default_rng(seed)
    state = np.tile(np.array([0.25, 0.0, 0.28, -0.2, 0.0, 0.0, 0.98, 0.0], np.float32), (n_obs, 1))
    return {"observation.state": state,
            "observation.image": rng.random((n_obs, 3, image_size, image_size), dtype=np.float32)}


# --------------------------------------------------------------------------- CSV y reanudación
def row_key(model_id: str, pose_set: str, pose_id: str, seed) -> Tuple[str, str, str, int]:
    return (str(model_id), str(pose_set), str(pose_id), int(seed))


def load_done_keys(csv_path: Path) -> set:
    """Claves ya escritas; valida que el encabezado sea el esperado."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    repair_csv_tail(csv_path, log.warning)  # última línea truncada por un corte: se descarta
    with open(csv_path, newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames != COLUMNS:
            raise ValueError(f"{csv_path}: encabezado distinto del esquema {SCHEMA_VERSION}; no se mezcla. "
                             "Use otro --out-csv y luego tools/sim/merge_eval_csv.py para unirlos")
        return {row_key(r["model_id"], r["pose_set"], r["pose_id"], r["seed"]) for r in rd}


def append_row(csv_path: Path, row: Dict[str, Any]) -> None:
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in COLUMNS})
        fh.flush()
        os.fsync(fh.fileno())


# --------------------------------------------------------------------------- métricas del episodio
class EpisodeTracker:
    """Acumula las métricas de un episodio paso a paso (sin ROS)."""

    LIFT_M = 0.08

    def __init__(self, done_threshold: float, tcp_offset_m: float, sim_t0: float, tcp0: Optional[np.ndarray] = None):
        self.thr, self.tcp_offset = float(done_threshold), float(tcp_offset_m)
        self.sim_t0 = sim_t0
        self.env_steps = 0
        self.min_dist = math.inf
        self.max_lift = 0.0
        self.grasped = False
        self.done_first_step = -1
        self.false_done = 0
        self.done_at_success = False
        self.success = False
        self.sim_t_success: Optional[float] = None
        self.path = 0.0
        self.last_tcp = tcp0

    def tcp_from_state(self, state8: np.ndarray) -> np.ndarray:
        """TCP = brida + 0,079 m sobre su eje z (como GymROS2Env)."""
        qx, qy, qz, qw = [float(v) for v in state8[3:7]]
        n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if n > 1e-6:
            qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
        vz = np.array([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)])
        return np.asarray(state8[:3], float) + vz * self.tcp_offset

    def update(self, info: Dict[str, Any], state8: Optional[np.ndarray], sim_t: float) -> None:
        self.env_steps += 1
        if "dist_tcp_obj" in info:
            self.min_dist = min(self.min_dist, float(info["dist_tcp_obj"]))
        self.max_lift = max(self.max_lift, float(info.get("delta_z_obj", 0.0) or 0.0))
        self.grasped = self.grasped or bool(info.get("is_clamped", False))
        if state8 is not None:
            tcp = self.tcp_from_state(state8)
            if self.last_tcp is not None:
                self.path += float(np.linalg.norm(tcp - self.last_tcp))
            self.last_tcp = tcp
        done_hit = float(info.get("done_flag", 0.0) or 0.0) >= self.thr
        succ = bool(info.get("task_success", False)) or info.get("outcome") == "success"
        if done_hit and self.done_first_step < 0:
            self.done_first_step = self.env_steps
        if succ:
            self.success = True
            self.sim_t_success = sim_t
            self.done_at_success = done_hit
        elif done_hit:
            self.false_done += 1

    def row_fields(self, sim_t_end: float) -> Dict[str, Any]:
        return {
            "env_steps": self.env_steps, "sim_time_s": round(sim_t_end - self.sim_t0, 3),
            "time_to_success_s": round(self.sim_t_success - self.sim_t0, 3) if self.success else "",
            "success": int(self.success), "grasped": int(self.grasped), "lifted": int(self.max_lift >= self.LIFT_M),
            "min_dist_tcp_obj_m": "" if self.min_dist == math.inf else round(self.min_dist, 5),
            "max_lift_m": round(self.max_lift, 5), "done_first_step": self.done_first_step,
            "done_at_success": int(self.success and self.done_at_success), "false_done_count": self.false_done,
            "path_length_m": round(self.path, 4),
        }


# --------------------------------------------------------------------------- plan
def visibility_status(doc: Dict) -> Tuple[str, Optional[int]]:
    """Estado del filtro de visibilidad de un conjunto de poses.

    ``visibility_unknown`` describe la etapa de candidatos (sin ``visibility.csv``). En la etapa final, la validación en
    simulación descarta las poses no visibles y deja el conteo en ``validation.discards.*.not_visible``.
    Devuelve ("validated_in_sim", descartes no visibles), ("prefiltered", None) o ("unknown", None).
    """
    disc = (doc.get("validation") or {}).get("discards") or {}
    if doc.get("stage") == "final" and disc and all("not_visible" in d for d in disc.values()):
        return "validated_in_sim", int(sum(int(d["not_visible"]) for d in disc.values()))
    if doc.get("visibility_unknown"):
        return "unknown", None
    return "prefiltered", None


def select_poses(doc: Dict, split: str, tiers: Optional[Sequence[str]], shard: int, num_shards: int) -> List[Dict]:
    ps = [p for p in doc["poses"] if split == "all" or p["split"] == split]
    if tiers:
        ps = [p for p in ps if p["tier"] in tiers]
    if num_shards < 1 or not (0 <= shard < num_shards):
        raise ValueError(f"shard {shard} fuera de [0, {num_shards})")
    return [p for i, p in enumerate(ps) if i % num_shards == shard]


def pending_work(poses: Sequence[Dict], model_ids: Sequence[str], pose_set: str, seed: int, done: set) -> List[Tuple[Dict, str]]:
    """Pares (pose, model_id) por correr, en el orden: pose por pose y, dentro de cada una, todos los modelos."""
    return [(p, m) for p in poses for m in model_ids if row_key(m, pose_set, p["pose_id"], seed) not in done]


# --------------------------------------------------------------------------- ejecución con ROS
class SimDown(RuntimeError):
    pass


def sampling_from_args(a) -> Optional[Dict[str, Any]]:
    """None si es determinista; si no, eta, std mínimas y dimensiones de exploración (YAML de RL por defecto)."""
    if a.sampling != "stochastic":
        return None
    import yaml
    y = yaml.safe_load(Path(a.params_yaml).read_text())["rl_train_node"]["ros__parameters"]
    return {"eta": a.eta if a.eta is not None else float(y["eta"]),
            "min_sampling_std": a.min_sampling_std if a.min_sampling_std is not None else float(y["min_sampling_denoising_std"]),
            "min_logprob_std": a.min_logprob_std if a.min_logprob_std is not None else float(y["min_logprob_denoising_std"]),
            "explore_dims": [int(d) for d in a.explore_dims.split(",") if d.strip()] if a.explore_dims
            else [int(d) for d in y["explore_dims"]]}


def load_env_config(params_yaml: Path, max_episode_steps: int) -> Dict[str, Any]:
    import yaml
    cfg = dict(yaml.safe_load(params_yaml.read_text())["rl_train_node"]["ros__parameters"])
    cfg["obs_dim"], cfg["act_dim"] = 8, 9
    cfg["max_episode_steps"] = int(max_episode_steps)
    cfg["spawn_regions_file"] = ""          # las poses se fijan con options["spawn_pose"]
    return cfg


ENV_ATTRS = ["control_period_s", "step_timeout_s", "image_resize_interpolation", "image_size", "n_obs_steps",
             "state_quaternion_hemisphere", "controller_node", "reset_home_tol_m", "reset_home_tol_deg",
             "reset_home_settle_s", "reset_home_timeout_s", "reset_stabilize_s", "object_pose_retry_s",
             "joint_unwind_mode", "home_joint_positions_deg", "joint_unwind_trigger_deg", "arm_joint_names", "joint_unwind_duration_s", "joint_unwind_tol_deg",
             "joint_unwind_timeout_s", "max_episode_steps", "spawn_check_enabled", "spawn_rest_z_m",
             "spawn_tolerance_z", "spawn_check_max_tilt_deg", "spawn_check_max_retries"]


def write_env_config(csv_path: Path, cfg: Dict[str, Any], env, n_sim_instances: Optional[int] = None) -> Path:
    """``<stem del csv>_env_config.json``: config del entorno que se usó y parámetros del controlador leídos de vuelta."""
    out = csv_path.with_name(csv_path.stem + "_env_config.json")
    try:
        readback = env.read_controller_params()
    except Exception as e:           # el entorno ya falló antes si no pudo aplicarlos; aquí solo se registra
        readback = {"error": repr(e)}
    try:
        import torch
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        gpu_name = None
    doc = {"written_utc": utc_now(), "n_sim_instances": n_sim_instances, "gpu_name": gpu_name,
           "yaml_env_config": cfg,
           "effective_env_attributes": {k: getattr(env, k, None) for k in ENV_ATTRS},
           "target_frame_topic": cfg.get("target_frame_topic"),
           "controller_params_configured": {n: v for n, v in getattr(env, "controller_params", [])},
           "controller_params_readback": readback}
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, doc)
    return out


def run_evaluation(a, doc: Dict, models: List[LoadedModel], work: List[Tuple[Dict, str]], poses: List[Dict]) -> int:
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rosgraph_msgs.msg import Clock
    from visuomotor_ros2.gym_ros2_env import GymROS2Env, SpawnInvalidError

    rclpy.init()
    node = rclpy.create_node("eval_policies_sim")
    cfg = load_env_config(Path(a.params_yaml), a.max_episode_steps)
    env = GymROS2Env(node=node, config=cfg)
    clock = {"t": None}
    node.create_subscription(Clock, "/clock", lambda m: clock.__setitem__("t", m.clock.sec + m.clock.nanosec * 1e-9), 10)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    spin_thread = threading.Thread(target=ex.spin, daemon=False)   # no daemon: evita abortar al salir
    spin_thread.start()

    csv_path = Path(a.out_csv)
    write_env_config(csv_path, cfg, env, a.n_sim_instances)
    by_id = {m.model_id: m for m in models}
    hull = np.array(doc["hull_xy_link_base"], float)
    live_path = csv_path.parent / "eval_live_status.json"
    t_start, n_total, n_done, consec_to = time.time(), len(work), 0, 0
    warned_clock = False
    host = socket.gethostname()
    status = {"phase": "starting", "n_total": n_total, "n_done": 0}

    def write_status(**kw):
        status.update(kw, updated_utc=utc_now(), instance_id=a.instance_id, pose_set=doc["pose_set"])
        atomic_write_json(live_path, status)

    def sim_now(steps: int, t0: float) -> float:
        nonlocal warned_clock
        if clock["t"] is not None:
            return float(clock["t"])
        if not warned_clock:
            log.warning("no llega /clock: el tiempo de simulación se toma como pasos/%g Hz", FALLBACK_HZ)
            warned_clock = True
        return t0 + steps / FALLBACK_HZ

    rc = 0
    try:
        for p, mid in work:
            m = by_id[mid]
            pose_id = p["pose_id"]
            write_status(phase="running", model=mid, pose_id=pose_id, tier=p["tier"], n_done=n_done,
                         eta_s=None if n_done == 0 else round((time.time() - t_start) / n_done * (n_total - n_done)))
            t_wall = time.time()
            row = {
                "schema_version": SCHEMA_VERSION, "model_id": mid, "model_path": str(m.path), "model_sha256": m.sha256,
                "pose_set": doc["pose_set"], "pose_id": pose_id, "tier": p["tier"], "split": p["split"],
                "spawn_x": p["x_w"], "spawn_y": p["y_w"], "spawn_z": p["z_w"], "spawn_yaw": p["yaw"],
                "seed": a.seed, "host": host, "git_commit": a.git_commit, "instance_id": a.instance_id,
                "n_sim_instances": a.n_sim_instances,
            }
            try:
                try:
                    obs, info = env.reset(options={"spawn_pose": (p["x_w"], p["y_w"], p["z_w"], p["yaw"]),
                                                   "spawn_region": p["tier"]})
                except SpawnInvalidError:
                    raise                      # pose imposible (objeto caído/inclinado): no es un fallo del simulador
                except Exception as e:
                    log.error("env.reset() falló (%r); reintento en 10 s", e)
                    time.sleep(10.0)
                    obs, info = env.reset(options={"spawn_pose": (p["x_w"], p["y_w"], p["z_w"], p["yaw"]),
                                                   "spawn_region": p["tier"]})
            except SpawnInvalidError as e_sp:
                log.warning("pose %s inválida tras reintento: %s", pose_id, e_sp)
                row.update(outcome="spawn_invalid", success=0, env_steps=0)
                outcome = "spawn_invalid"
            except Exception as e2:
                log.error("env.reset() falló dos veces: %r", e2)
                row.update(outcome="sim_timeout", success=0, env_steps=0)
                outcome = "sim_timeout"
            else:
                obj = np.asarray(info["initial_obj_pos"], float).reshape(-1)
                row.update(obj_init_x_lb=round(float(obj[0]), 5), obj_init_y_lb=round(float(obj[1]), 5),
                           obj_init_z_lb=round(float(obj[2]), 5),
                           ood_dist_m=round(signed_distance_to_polygon(obj[:2], hull), 5))
                t0 = sim_now(0, 0.0)
                trk = EpisodeTracker(a.done_threshold, float(cfg.get("tcp_offset_z", 0.079)), t0)
                trk.last_tcp = trk.tcp_from_state(np.asarray(obs["observation.state"])[-1])
                outcome, steps, macro = "time_limit", 0, 0
                while True:
                    actions, sh = act_macro_shadow(m, obs, a.seed, pose_id, macro,
                                                   a.shadow_clip_range if a.shadow_clip_range > 0 else None,
                                                   a.shadow_clip_per_dim or None)
                    if sh is not None:
                        append_shadow_row(shadow_csv_path(csv_path), {"model_id": mid, "pose_id": pose_id,
                                                                      "tier": p["tier"], "macro_step": macro, **sh})
                    macro += 1
                    end = False
                    for a_sub in actions:
                        obs, _r, term, trunc, sinfo = env.step(a_sub)
                        steps += 1
                        state_last = None if sinfo.get("timeout") else np.asarray(obs["observation.state"])[-1]
                        trk.update(sinfo, state_last, sim_now(steps, t0))
                        if term or trunc:
                            outcome = str(sinfo.get("outcome") or ("terminated" if term else "time_limit"))
                            end = True
                            break
                    if end:
                        break
                row["outcome"] = outcome
                row.update(trk.row_fields(sim_now(steps, t0)))
            row["wall_s"] = round(time.time() - t_wall, 1)
            row["timestamp_utc"] = utc_now()
            append_row(csv_path, row)
            n_done += 1
            log.info("[%d/%d] %s | %s | %s | %s | %s | sim %ss | wall %ss", n_done, n_total, mid, pose_id, p["tier"],
                     outcome, "ok" if row.get("success") else "fail", row.get("sim_time_s", ""), row["wall_s"])
            consec_to = consec_to + 1 if outcome == "sim_timeout" else 0
            if consec_to >= a.max_consecutive_sim_timeouts:
                log.error("%d episodios seguidos con sim_timeout: el simulador no responde; se guarda y se sale.", consec_to)
                write_status(phase="sim_down", n_done=n_done)
                rc = 1
                break
        else:
            write_status(phase="finished", n_done=n_done, eta_s=0)
    finally:
        try:
            env.close()
        except Exception:
            pass
        ex.shutdown()
        spin_thread.join(timeout=5.0)
        if spin_thread.is_alive():
            log.warning("el hilo del executor no terminó en 5 s")
        node.destroy_node()
        rclpy.try_shutdown()
    return rc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="id=ruta,id2=ruta2 (directorios con config.json y model.safetensors)")
    ap.add_argument("--poses", required=True, help="eval_poses.json")
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--tiers", default="", help="niveles separados por coma (vacío = todos)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip-sample-range", type=float, default=-1.0, help="-1 = el de cada modelo")
    ap.add_argument("--n-action-steps", type=int, default=3)
    ap.add_argument("--denoising-steps", type=int, default=10)
    ap.add_argument("--shadow-clip-range", type=float, default=-1.0,
                    help="R > 0: en cada macro-paso calcula, sin ejecutarla, la acción con recorte R y escribe las "
                         "diferencias en <out-csv sin .csv>_shadow_clip.csv (apagado por defecto)")
    ap.add_argument("--clip-sample-range-per-dim", default="",
                    help="recorte por dimensión (9 valores separados por coma, p. ej. 1.8,1.8,1,1,1,1,1,1,1); "
                         "excluyente con --clip-sample-range > 0")
    ap.add_argument("--shadow-clip-range-per-dim", default="",
                    help="como --shadow-clip-range pero por dimensión; excluyente con él")
    ap.add_argument("--sampling", choices=["deterministic", "stochastic"], default="deterministic",
                    help="stochastic: muestreo del rollout del RL (ruido de exploración) con el generador común")
    ap.add_argument("--eta", type=float, default=None, help="solo stochastic; por defecto el de --params-yaml")
    ap.add_argument("--min-sampling-std", type=float, default=None, help="solo stochastic; por defecto el de --params-yaml")
    ap.add_argument("--min-logprob-std", type=float, default=None, help="solo stochastic; por defecto el de --params-yaml")
    ap.add_argument("--explore-dims", default="", help="solo stochastic, p. ej. 0,1,2,7; por defecto el de --params-yaml")
    ap.add_argument("--max-episode-steps", type=int, default=2400)
    ap.add_argument("--done-threshold", type=float, default=0.5)
    ap.add_argument("--params-yaml", default=str(REPO_ROOT / "visuomotor_ros2/config/rl_training_params.yaml"),
                    help="de aquí salen los parámetros del entorno (reset_stabilize_s, tópicos, ...)")
    ap.add_argument("--out-csv", default="eval_episodes.csv")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--instance-id", default="0")
    ap.add_argument("--n-sim-instances", type=int, default=None,
                    help="instancias de Isaac Sim que corren a la vez en esta máquina (obligatorio salvo --dry-run; "
                         "debe ser igual al del entrenamiento RL; eval_sharded.sh lo pone solo)")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--max-consecutive-sim-timeouts", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="sin ROS ni simulación: plan + act() sintético por modelo")
    return ap


def dry_run(models: List[LoadedModel], work: List[Tuple[Dict, str]], poses: List[Dict], seed: int,
            shadow_clip: float = -1.0, shadow_per_dim: Optional[Sequence[float]] = None) -> None:
    log.info("DRY-RUN: %d poses, %d episodios por correr (%d modelos)", len(poses), len(work), len(models))
    tiers: Dict[str, int] = {}
    for p in poses:
        tiers[p["tier"]] = tiers.get(p["tier"], 0) + 1
    log.info("poses por nivel: %s", tiers)
    obs = synthetic_obs(models[0].adapter.policy_config.n_obs_steps if models else 2)
    pid = poses[0]["pose_id"] if poses else "dry"
    for m in models:
        a1 = act_macro(m, obs, seed, pid, 0)
        a2 = act_macro(m, obs, seed, pid, 0)
        a3 = act_macro(m, obs, seed, pid, 1)
        log.info("%s: act() -> %s | repetible=%s | m distinto difiere=%s | xyz min=%s max=%s", m.model_id, a1.shape,
                 bool(np.array_equal(a1, a2)), bool(not np.array_equal(a1, a3)),
                 np.round(a1[:, :3].min(0), 3).tolist(), np.round(a1[:, :3].max(0), 3).tolist())
        if shadow_clip > 0 or shadow_per_dim:
            _, sh = act_macro_shadow(m, obs, seed, pid, 0, shadow_clip, shadow_per_dim)
            log.info("%s: sombra con recorte %s -> %s", m.model_id, shadow_per_dim or shadow_clip, sh)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = build_parser().parse_args(argv)
    a.clip_per_dim = parse_float_list(a.clip_sample_range_per_dim)
    a.shadow_clip_per_dim = parse_float_list(a.shadow_clip_range_per_dim)
    if a.clip_per_dim and a.clip_sample_range > 0:
        raise SystemExit("--clip-sample-range y --clip-sample-range-per-dim son excluyentes")
    if a.shadow_clip_per_dim and a.shadow_clip_range > 0:
        raise SystemExit("--shadow-clip-range y --shadow-clip-range-per-dim son excluyentes")
    for lst in (a.clip_per_dim, a.shadow_clip_per_dim):
        if lst and len(lst) != 9:
            raise SystemExit("el recorte por dimensión necesita 9 valores")
    if a.n_sim_instances is None:
        if not a.dry_run:
            raise SystemExit("indique --n-sim-instances: cuántas instancias de Isaac Sim corren a la vez en esta "
                             "máquina (eval_sharded.sh lo pone solo)")
        a.n_sim_instances = 1
    if a.n_sim_instances < 1:
        raise SystemExit("--n-sim-instances debe ser un entero >= 1")
    doc = json.loads(Path(a.poses).read_text())
    vis_state, vis_drop = visibility_status(doc)
    if vis_state == "unknown":
        log.warning("*** el conjunto de poses no pasó ningún filtro de visibilidad (visibility_unknown) ***")
    elif vis_state == "validated_in_sim":
        log.info("visibilidad comprobada en la validación en simulación (%d poses no visibles descartadas)", vis_drop)
    tiers = [t for t in a.tiers.split(",") if t]
    poses = select_poses(doc, a.split, tiers, a.shard, a.num_shards)
    import torch
    models = load_models(parse_models(a.models), a.clip_sample_range, a.denoising_steps, a.n_action_steps,
                         "cuda" if torch.cuda.is_available() else "cpu", a.clip_per_dim or None,
                         sampling_from_args(a))
    try:
        done = load_done_keys(Path(a.out_csv))
    except ValueError as e:
        raise SystemExit(str(e))
    work = pending_work(poses, [m.model_id for m in models], doc["pose_set"], a.seed, done)
    log.info("poses %d | por correr %d de %d (ya hechos: %d)", len(poses), len(work), len(poses) * len(models),
             len(poses) * len(models) - len(work))
    if a.dry_run:
        dry_run(models, work, poses, a.seed, a.shadow_clip_range, a.shadow_clip_per_dim or None)
        return 0
    if not work:
        log.info("nada por correr")
        return 0
    return run_evaluation(a, doc, models, work, poses)


if __name__ == "__main__":
    sys.exit(main())
