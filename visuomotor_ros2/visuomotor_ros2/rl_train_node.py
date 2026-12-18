"""
RLTrainNode — Nodo de ROS 2 para Entrenamiento y Fine-Tuning de Diffusion Policy con DPPO.

Ciclo de aprendizaje (rollout estándar de PPO):
1. Cada iteración junta ``n_steps_per_iteration`` macro-pasos en Isaac Sim mediante GymROS2Env; los episodios
   CONTINÚAN entre iteraciones (reset solo al terminar o truncar).
2. La observación se codifica una vez (``encode_obs``) y se guarda en PPODiffusionBuffer junto con la cadena de
   difusión y los log-prob; GAE(gamma_macro, lambda) con bootstrap de V en las truncaciones.
3. Warmup del crítico las primeras iteraciones (sin tocar la U-Net).
4. Pérdida conjunta actor-crítico con corte por KL ANTES de aplicar cada minilote.
5. Guardado atómico de ``last/`` en cada iteración (export compatible con inference + ``rl_state.pt`` para
   reanudar), ``checkpoints/iter_N/`` periódicos, CSV con esquema fijo, ``live_status.json`` y figuras.
"""

import csv
import hashlib
import json
import os
import platform
import random
import shutil
import socket
import subprocess
import threading
import time
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use('Agg')  # Backend headless obligatorio para Docker sin servidor X11
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float32
import torch

from visuomotor_core.models.dppo_adapter import DPPOConfig, DPPOPolicyAdapter
from visuomotor_core.models.dppo_buffer import PPODiffusionBuffer
from visuomotor_ros2.gym_ros2_env import GymROS2Env
from visuomotor_ros2.io_utils import fsync_file_handle, fsync_path, fsync_tree, pick_resume_dir, repair_csv_tail
from visuomotor_ros2.multi_domain_envs import (
    DomainEnvPool, EnvPool, SimDownError, VectorRollout, new_episode_dict, pack_sampler_states,
    unpack_sampler_states,
)

SCHEMA_VERSION = 3          # 3: rl_episodes.csv agrega spawn_rejections al final

ITER_COLUMNS = [
    "schema_version", "iteration", "timestamp_utc", "wall_rollout_s", "wall_update_s", "env_steps_total",
    "macro_steps_total", "episodes_total", "episodes_finished_iter", "successes_iter", "success_rate_last50",
    "mean_ep_env_steps_iter", "policy_loss", "critic_loss", "bc_loss", "approx_kl_mean", "approx_kl_max",
    "clipfrac_mean", "ratio_mean", "n_minibatches_applied", "n_minibatches_planned", "kl_early_stop",
    "explained_variance", "value_mean", "return_mean", "adv_raw_mean", "adv_raw_std", "is_warmup", "actor_lr",
    "critic_lr", "gpu_mem_peak_mb",
]
EPISODE_COLUMNS = [
    "schema_version", "episode_id", "env_id", "iteration_start", "iteration_end", "timestamp_utc", "spawn_region",
    "spawn_x", "spawn_y", "spawn_z", "spawn_yaw", "obj_init_x", "obj_init_y", "obj_init_z", "outcome", "success",
    "env_steps", "macro_steps", "wall_s", "sparse_return", "dense_return", "min_dist_tcp_obj_m", "max_lift_m",
    "ever_clamped", "done_flag_max", "spawn_rejections",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, path)


def wilson_interval(k: int, n: int, z: float = 1.96):
    """Intervalo de Wilson para una proporción k/n (95 % por defecto)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


class RLTrainNode(Node):
    def __init__(self):
        super().__init__("rl_train_node")
        self.env_pool = None
        try:
            self._init_impl()
        except BaseException:
            # Los executors del pool corren en hilos no daemon: si la construcción falla, hay que cerrarlos
            if self.env_pool is not None:
                self.env_pool.close()
            raise

    def _init_impl(self):
        self.get_logger().info("Iniciando nodo de entrenamiento DPPO RL...")
        self._param_names: List[str] = []

        # ── 1. Declaración de Parámetros desde YAML ────────────────────────
        self._decl("checkpoint_path", "")
        self._decl("output_dir", "/ros/visuomotor_core/outputs/dppo_finetuned")
        self._decl("save_every_iterations", 10)
        self._decl("save_state_every_iterations", 10)
        self._decl("plot_every_iterations", 5)
        self._decl("critic_type", "vit")
        self._decl("seed", 0)
        self._decl("resume", False)
        self._decl("git_commit", "")
        self._decl("n_envs", 1)
        # Dominios DDS de las instancias de Isaac Sim (un entorno por dominio, todos en este proceso). Centinela
        # [-1] = un solo entorno en el contexto de este nodo (ROS 2 no infiere el tipo de una lista vacía).
        self._decl("env_domain_ids", [-1])
        self._decl("stop_file_name", "STOP")

        # DPPO e Hiperparámetros de Difusión
        self._decl("denoising_steps", 10)
        self._decl("ft_denoising_steps", 10)
        self._decl("gamma_denoising", 0.99)
        self._decl("eta", 0.5)
        self._decl("explore_dims", [0, 1, 2, 7])
        self._decl("log_ratio_clamp", 20.0)
        self._decl("clip_sample_range", -1.0)   # -1: el del modelo
        # Recorte de x0 por dimensión (centinela: [0.0] = apagado; ROS 2 no infiere el tipo de una lista vacía)
        self._decl("clip_sample_range_per_dim", [0.0])
        self._decl("adv_clip_lower_quantile", 0.0)
        self._decl("adv_clip_upper_quantile", 1.0)
        self._decl("max_consecutive_sim_timeouts", 3)
        self._decl("actor_lr", 1.0e-5)
        self._decl("critic_lr", 5.0e-4)
        self._decl("actor_weight_decay", 1.0e-6)
        self._decl("critic_weight_decay", 1.0e-4)
        self._decl("max_grad_norm", 1.0)
        self._decl("n_iterations", 300)
        self._decl("n_steps_per_iteration", 400)
        self._decl("update_epochs", 8)
        self._decl("batch_size", 256)
        self._decl("target_kl", 0.05)
        self._decl("n_critic_warmup_itr", 5)
        self._decl("clip_ploss_coef", 0.01)
        self._decl("clip_ploss_coef_base", 0.001)
        self._decl("clip_ploss_coef_rate", 3.0)
        self._decl("clip_vloss_coef", 0.5)
        self._decl("vf_coef", 0.5)
        self._decl("use_bc_loss", True)
        self._decl("bc_loss_coef", 0.02)
        self._decl("min_sampling_denoising_std", 0.04)
        self._decl("min_logprob_denoising_std", 0.04)
        self._decl("gamma", 0.99)
        self._decl("gamma_macro", -1.0)   # -1: gamma ** n_action_steps
        self._decl("gae_lambda", 0.95)

        # Entorno de Simulación
        self._decl("max_episode_steps", 2400)
        self._decl("step_timeout_s", 1.5)
        self._decl("state_quaternion_hemisphere", "none")    # none | qw_positive (como v7 y policy_node)
        self._decl("controller_node", "/cartesian_motion_controller")
        # Listas ROS 2: no pueden quedar vacías sin tipo -> centinelas [""] y [0.0] = no tocar el controlador
        self._decl("controller_param_names", [""])
        self._decl("controller_param_values", [0.0])
        self._decl("controller_service_timeout_s", 10.0)
        self._decl("reset_home_tol_m", 0.005)
        self._decl("reset_home_tol_deg", 2.0)
        self._decl("reset_home_settle_s", 0.3)
        self._decl("reset_home_timeout_s", 20.0)
        self._decl("joint_unwind_mode", "none")
        self._decl("home_joint_positions_deg", [0.0])
        self._decl("joint_unwind_trigger_deg", 2.0)
        self._decl("arm_joint_names", [f"joint{i}" for i in range(1, 7)])
        self._decl("joint_trajectory_controller_name", "joint_trajectory_controller")
        self._decl("cartesian_controller_name", "cartesian_motion_controller")
        self._decl("switch_controller_service", "/controller_manager/switch_controller")
        self._decl("joint_trajectory_topic", "/joint_trajectory_controller/joint_trajectory")
        self._decl("joint_unwind_duration_s", 6.0)
        self._decl("joint_unwind_tol_deg", 1.0)
        self._decl("joint_unwind_timeout_s", 30.0)
        self._decl("image_resize_interpolation", "linear")   # linear | area (v7 se redujo con INTER_AREA)
        self._decl("control_period_s", 0.0)       # período de control en tiempo de simulación (0 = con cada imagen)
        self._decl("object_pose_retry_s", 2.0)    # reintento de la pose TF del objeto tras el respawn
        self._decl("reset_stabilize_s", 2.0)
        self._decl("reset_duration_s", 4.0)
        self._decl("n_obs_steps", 2)
        self._decl("n_action_steps", 3)

        # Geometría y Objetos (Heredados de data_collection_params.yaml)
        self._decl("object_frame", "pick_target")
        self._decl("ee_frame", "gripper_base_link")
        self._decl("base_frame", "link_base")
        self._decl("tcp_offset_z", 0.079)
        self._decl("hover_z_offset", 0.15)
        self._decl("lift_required_z", 0.08)
        self._decl("target_x", 0.25)
        self._decl("target_y", 0.0)
        self._decl("target_z", 0.40)

        # Pseudo-Sensor de Fuerza
        self._decl("pseudo_force_clamped_threshold", 0.0007)
        self._decl("gripper_binary_closed_threshold", -0.001)

        # Recompensa
        self._decl("reward_mode", "sparse")
        self._decl("reward_success", 1.0)
        self._decl("object_drop_z_threshold_m", 0.10)
        self._decl("workspace_max_radius_m", 0.0)
        self._decl("reward_approach_weight", 1.0)
        self._decl("reward_dist_sigma", 0.05)
        self._decl("reward_orient_weight", 0.2)
        self._decl("reward_grasp_clamped_bonus", 1.0)
        self._decl("reward_grasp_lifted_bonus", 5.0)
        self._decl("reward_empty_grasp_penalty", -0.5)
        self._decl("reward_transport_weight", 2.0)
        self._decl("reward_transport_sigma", 0.20)
        self._decl("reward_done_success_bonus", 15.0)
        self._decl("reward_early_stop_bonus", 0.05)
        self._decl("reward_false_done_penalty", -5.0)
        # Llamada literal: tests/test_done_threshold_param.py comprueba por AST que se declara
        self.declare_parameter("neural_auto_stop_threshold", 0.50)
        self._param_names.append("neural_auto_stop_threshold")
        self._decl("reward_accel_penalty", 0.005)

        # Topics y Hardware
        self._decl("camera_topic", "/rgb")
        self._decl("joint_states_topic", "/joint_states")
        self._decl("target_frame_topic", "target_frame_raw")
        self._decl("gripper_command_topic", "/position_controller/commands")
        self._decl("respawn_topic", "/respawn")
        self._decl("image_size", 256)
        self._decl("gripper_open_pos", 0.0)
        self._decl("gripper_closed_pos", -0.01)
        self._decl("gripper_joint_name_pattern", "gripper")
        self._decl("home_x", 0.25)
        self._decl("home_y", 0.0)
        self._decl("home_z", 0.40)
        self._decl("home_roll", 3.14159)
        self._decl("home_pitch", 0.0)
        self._decl("home_yaw", 0.0)

        # Respawn del objeto (Halton QMC / regiones)
        self._decl("random_spawn", True)
        self._decl("respawn_mode", "always")
        self._decl("spawn_seed", 0)
        self._decl("spawn_regions_file", "")
        self._decl("spawn_tolerance_xy", 0.035)
        self._decl("spawn_tolerance_z", 0.05)
        self._decl("spawn_check_enabled", False)
        self._decl("spawn_rest_z_m", 0.013667)
        self._decl("spawn_rest_quat_xyzw", [0.99998, 0.000991, 0.001676, 0.006080])
        self._decl("spawn_check_max_tilt_deg", 5.0)
        self._decl("spawn_check_max_retries", 5)
        self._decl("spawn_x_min", -0.35)
        self._decl("spawn_x_max", -0.52)
        self._decl("spawn_y_min", -0.56)
        self._decl("spawn_y_max", -1.08)
        self._decl("spawn_z", 0.44)
        self._decl("spawn_yaw_min", -3.1415)
        self._decl("spawn_yaw_max", 3.1415)
        self._decl("spawn_safe_margin_x", 0.02)
        self._decl("spawn_safe_margin_y", 0.02)

        # ── 2. Semillas y comprobaciones ──────────────────────────────────
        self.seed = int(self._p("seed"))
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        # FP32 estricto en cuDNN: con TF32 el recálculo del log-prob difiere ~1e-3 del muestreo (ver DPPOPolicyAdapter)
        torch.backends.cudnn.allow_tf32 = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.env_domain_ids = [int(d) for d in self._p("env_domain_ids") if int(d) >= 0]
        if self.env_domain_ids:
            self.n_envs = len(self.env_domain_ids)
            if int(self._p("n_envs")) not in (1, self.n_envs):
                self.get_logger().warning(
                    f"n_envs={self._p('n_envs')} se ignora: env_domain_ids={self.env_domain_ids} fija n_envs={self.n_envs}.")
        else:
            assert int(self._p("n_envs")) == 1, "Sin env_domain_ids, n_envs debe ser 1."
            self.n_envs = 1
        self.act_steps = int(self._p("n_action_steps"))
        gm = float(self._p("gamma_macro"))
        self.gamma_macro = gm if gm >= 0.0 else float(self._p("gamma")) ** self.act_steps

        self.output_dir = Path(self._p("output_dir"))
        self.run_name = self.output_dir.name or "rl_run"
        self.resume = bool(self._p("resume"))
        self.stop_file = self.output_dir / str(self._p("stop_file_name"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.iter_csv = self.output_dir / "rl_iterations.csv"
        self.episode_csv = self.output_dir / "rl_episodes.csv"
        self._prepare_csv(self.iter_csv, ITER_COLUMNS)
        self._prepare_csv(self.episode_csv, EPISODE_COLUMNS)

        # ── 3. Cargar Diccionario de Configuración para el Entorno ─────────
        env_param_names = [
            "image_size", "n_obs_steps", "max_episode_steps",
            "step_timeout_s", "state_quaternion_hemisphere", "controller_node", "controller_param_names",
            "controller_param_values", "controller_service_timeout_s", "reset_home_tol_m", "reset_home_tol_deg",
            "reset_home_settle_s", "reset_home_timeout_s", "joint_unwind_mode", "home_joint_positions_deg", "joint_unwind_trigger_deg", "arm_joint_names",
            "joint_trajectory_controller_name", "cartesian_controller_name", "switch_controller_service",
            "joint_trajectory_topic", "joint_unwind_duration_s", "joint_unwind_tol_deg", "joint_unwind_timeout_s",
            "image_resize_interpolation", "control_period_s", "object_pose_retry_s", "reset_stabilize_s", "reset_duration_s", "base_frame", "ee_frame",
            "object_frame", "tcp_offset_z", "hover_z_offset", "lift_required_z",
            "target_x", "target_y", "target_z", "gripper_open_pos", "gripper_closed_pos",
            "pseudo_force_clamped_threshold", "gripper_binary_closed_threshold",
            "gripper_joint_name_pattern", "camera_topic", "joint_states_topic",
            "target_frame_topic", "gripper_command_topic", "respawn_topic",
            "home_x", "home_y", "home_z", "home_roll", "home_pitch", "home_yaw",
            "random_spawn", "respawn_mode", "spawn_x_min", "spawn_x_max",
            "spawn_y_min", "spawn_y_max", "spawn_z", "spawn_yaw_min", "spawn_yaw_max",
            "spawn_safe_margin_x", "spawn_safe_margin_y", "spawn_seed", "spawn_regions_file",
            "spawn_tolerance_xy", "spawn_tolerance_z", "spawn_check_enabled", "spawn_rest_z_m",
            "spawn_rest_quat_xyzw", "spawn_check_max_tilt_deg", "spawn_check_max_retries",
            "reward_mode", "reward_success", "object_drop_z_threshold_m", "workspace_max_radius_m",
            "reward_approach_weight", "reward_dist_sigma", "reward_orient_weight",
            "reward_grasp_clamped_bonus", "reward_grasp_lifted_bonus",
            "reward_empty_grasp_penalty", "reward_transport_weight", "reward_transport_sigma",
            "reward_done_success_bonus", "reward_early_stop_bonus",
            "reward_false_done_penalty", "reward_accel_penalty",
            "neural_auto_stop_threshold",
        ]
        env_config = {name: self._p(name) for name in env_param_names}
        env_config["obs_dim"] = 8
        env_config["act_dim"] = 9

        # ── 4. Inicializar Entorno Gymnasium ──────────────────────────────
        if self.env_domain_ids:
            self.get_logger().info(f"Entornos en paralelo: dominios DDS {self.env_domain_ids}.")
            self.env_pool = DomainEnvPool(self.env_domain_ids, env_config, node_name_prefix="rl_env",
                                          spawn_seed=int(self._p("spawn_seed")))
            self.env = None
        else:
            self.env = GymROS2Env(node=self, config=env_config)
            self.env_pool = EnvPool([self.env], labels=["env0"])
        self._env_domains = self.env_domain_ids or [int(os.environ.get("ROS_DOMAIN_ID", 0) or 0)]

        # ── Telemetría y Métricas en Tiempo Real (para rqt_plot) ──────────
        self.declare_parameter("enable_metrics_publish", True)
        self.declare_parameter("metrics_prefix", "/rl/metrics")
        self.enable_metrics = self.get_parameter("enable_metrics_publish").value
        prefix = self.get_parameter("metrics_prefix").value
        names = ["instant_reward", "episode_reward", "critic_value", "done_flag", "pseudo_force", "dist_hover",
                 "dist_target", "r_approach", "r_orient", "r_grasp", "r_transport", "iter_mean_reward",
                 "iter_policy_loss", "iter_critic_loss", "iter_approx_kl"]
        self._pubs = {n: self.create_publisher(Float32, f"{prefix}/{n}", 10) for n in names}

        # ── 5. Inicializar DPPO Adapter y Modelo de Difusión ──────────────
        ckpt_path = self._p("checkpoint_path")
        self.ckpt_path = ckpt_path
        assert ckpt_path and Path(ckpt_path).exists(), f"checkpoint_path inválido o inexistente: {ckpt_path}"

        self.dppo_cfg = DPPOConfig(
            denoising_steps=self._p("denoising_steps"),
            ft_denoising_steps=self._p("ft_denoising_steps"),
            gamma_denoising=self._p("gamma_denoising"),
            clip_ploss_coef=self._p("clip_ploss_coef"),
            clip_ploss_coef_base=self._p("clip_ploss_coef_base"),
            clip_ploss_coef_rate=self._p("clip_ploss_coef_rate"),
            clip_vloss_coef=self._p("clip_vloss_coef"),
            vf_coef=self._p("vf_coef"),
            use_bc_loss=self._p("use_bc_loss"),
            bc_loss_coef=self._p("bc_loss_coef"),
            eta=self._p("eta"),
            min_sampling_denoising_std=self._p("min_sampling_denoising_std"),
            min_logprob_denoising_std=self._p("min_logprob_denoising_std"),
            explore_dims=[int(d) for d in self._p("explore_dims")],
            log_ratio_clamp=self._p("log_ratio_clamp"),
            clip_sample_range=float(self._p("clip_sample_range")),
            clip_sample_range_per_dim=(None if all(float(r) <= 0.0 for r in self._p("clip_sample_range_per_dim"))
                                       else [float(r) for r in self._p("clip_sample_range_per_dim")]),
            act_steps=self.act_steps,
            gamma=self._p("gamma"),
            gae_lambda=self._p("gae_lambda"),
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dppo = DPPOPolicyAdapter(
            pretrained_path=ckpt_path,
            dppo_config=self.dppo_cfg,
            critic_type=self._p("critic_type"),
            device=str(self.device),
        )
        self.get_logger().info(f"Modelo cargado exitosamente en dispositivo: {self.device}")

        # ── 6. Optimizadores ──────────────────────────────────────────────
        self.actor_optimizer = torch.optim.AdamW(
            [p for p in self.dppo.actor_ft.parameters() if p.requires_grad],
            lr=self._p("actor_lr"), weight_decay=self._p("actor_weight_decay"))
        self.critic_optimizer = torch.optim.AdamW(
            [p for p in self.dppo.critic.parameters() if p.requires_grad],
            lr=self._p("critic_lr"), weight_decay=self._p("critic_weight_decay"))

        # ── 7. Buffer ─────────────────────────────────────────────────────
        pc = self.dppo.policy_config
        self.buffer = PPODiffusionBuffer(
            n_steps=int(self._p("n_steps_per_iteration")),
            n_envs=self.n_envs,
            n_obs_steps=pc.n_obs_steps,
            state_dim=pc.input_shapes["observation.state"][0],
            feature_dim=self.dppo.actor.rgb_encoder.feature_dim,
            horizon=self.dppo.horizon,
            action_dim=self.dppo.action_dim,
            ft_denoising_steps=self.dppo_cfg.ft_denoising_steps,
            gamma_macro=self.gamma_macro,
            gae_lambda=self.dppo_cfg.gae_lambda,
            device=self.device,
            adv_clip_quantiles=(float(self._p("adv_clip_lower_quantile")), float(self._p("adv_clip_upper_quantile"))),
        )

        # ── 8. Contadores, reanudación y run_config ───────────────────────
        self.start_iteration = 1
        self.env_steps_total = 0
        self.macro_steps_total = 0
        self.episodes_total = 0
        self.recent_success = deque(maxlen=50)
        self._sampler_state_to_restore = None
        self._last_live = 0.0
        # Un bloque por entorno; los campos de nivel superior (compatibles con rl_status/rl_monitor) son los del 0
        self._env_live: List[Dict[str, Any]] = [
            {"env_id": i, "domain": d, "episode_id": 0, "env_steps_in_episode": 0, "spawn_region": "",
             "spawn_x": None, "spawn_y": None} for i, d in enumerate(self._env_domains)]
        self._live_ctx: Dict[str, Any] = {"iteration": 0, "phase": "reset", "episode_id": 0, "env_steps_in_episode": 0,
                                          "spawn_region": "", "spawn_x": None, "spawn_y": None,
                                          "n_envs": self.n_envs, "envs": self._env_live}
        self._ep_counter = 0
        self._csv_lock = threading.Lock()
        self.failed = False
        self._cur_itr = 0
        self._consec_timeouts = 0
        if self.resume:
            self._load_state()
        # Contadores confirmados al final de cada iteración (lo que se guarda en rl_state.pt)
        self._committed = (self.env_steps_total, self.macro_steps_total, self.episodes_total)
        self.rollout = VectorRollout(
            self.dppo, self.env_pool, self.buffer, self.gamma_macro, self.device,
            make_episode=self._make_episode, close_episode=self._close_episode,
            max_consecutive_sim_timeouts=int(self._p("max_consecutive_sim_timeouts")),
            on_substep=self._on_substep, on_macro=self._on_macro)
        self._consume_stop_file("al arrancar")
        self._write_run_config()

        # ── 9. Hilo de entrenamiento ──────────────────────────────────────
        self._training_thread = threading.Thread(target=self._run_training_loop, daemon=True)
        self._training_thread.start()

    # ------------------------------------------------------------------
    # Utilidades de parámetros y archivos
    # ------------------------------------------------------------------
    def _decl(self, name: str, default: Any) -> None:
        self.declare_parameter(name, default)
        self._param_names.append(name)

    def _p(self, name: str) -> Any:
        v = self.get_parameter(name).value
        return list(v) if isinstance(v, (list, tuple)) else v

    def _prepare_csv(self, path: Path, columns: List[str]) -> None:
        """Verifica el esquema del CSV; sin reanudación, aborta si ya hay datos para no mezclar corridas."""
        if path.exists() and path.stat().st_size > 0:
            with open(path, newline="") as f:
                header = next(csv.reader(f), [])
            if not self.resume:
                msg = (f"{path} ya existe: usar resume:=true para continuar la corrida o un output_dir nuevo. "
                       "No se mezclan corridas en un mismo CSV.")
                self.get_logger().error(msg)
                raise RuntimeError(msg)
            if header != columns:
                msg = (f"El esquema de {path} no coincide con el del nodo (schema_version {SCHEMA_VERSION}): "
                       f"CSV {header} vs esperado {columns}. Se aborta la reanudación.")
                self.get_logger().error(msg)
                raise RuntimeError(msg)
        else:
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=columns).writeheader()

    def _append_csv(self, path: Path, columns: List[str], row: Dict[str, Any]) -> None:
        with self._csv_lock:
            with open(path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=columns).writerow({c: row.get(c, "") for c in columns})
                fsync_file_handle(f)  # una fila cada varios segundos: el costo es despreciable

    @staticmethod
    def _read_csv(path: Path) -> List[Dict[str, str]]:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def _consume_stop_file(self, when: str) -> None:
        """Renombra STOP a STOP.consumed_<UTC> para que una reanudación no se detenga al instante."""
        if self.stop_file.exists():
            new = self.stop_file.with_name(f"{self.stop_file.name}.consumed_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
            os.rename(self.stop_file, new)
            self.get_logger().warning(f"Archivo de parada {when}: renombrado a {new.name}.")

    def _trim_csv_for_resume(self, path: Path, key: str, saved_iter: int) -> List[Dict[str, str]]:
        """Respalda el CSV y deja solo las filas con ``key`` <= saved_iter (el CSV de una iteración se escribe
        antes de guardar last/; si el proceso murió entre ambos, esas filas se rehacen al reanudar)."""
        repair_csv_tail(path, self.get_logger().warning)
        rows = self._read_csv(path)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy(path, path.with_name(f"{path.stem}.pre_resume_{stamp}.csv"))
        kept = [r for r in rows if int(float(r[key])) <= saved_iter]
        if len(kept) != len(rows):
            self.get_logger().warning(f"{path.name}: se descartan {len(rows) - len(kept)} filas con {key} > {saved_iter}.")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else (ITER_COLUMNS if key == "iteration" else EPISODE_COLUMNS))
            w.writeheader()
            w.writerows(kept)
            fsync_file_handle(f)
        return kept

    def _write_live(self, force: bool = False, **updates) -> None:
        self._live_ctx.update(updates)
        now = time.time()
        if not force and now - self._last_live < 2.0:
            return
        self._last_live = now
        try:
            data = dict(self._live_ctx)
            data["timestamp"] = _utc_now()
            _atomic_write_json(self.output_dir / "live_status.json", data)
        except Exception as e:
            self.get_logger().debug(f"live_status.json no escrito: {e}")

    def _write_run_config(self) -> None:
        path = self.output_dir / "run_config.json"
        info = {
            "time_utc": _utc_now(), "host": socket.gethostname(), "platform": platform.platform(),
            "git_commit": self._p("git_commit"), "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "n_sim_instances": self.n_envs,
        }
        if self.resume and path.exists():
            with open(path) as f:
                cfg = json.load(f)
            cfg.setdefault("resumes", []).append({**info, "from_iteration": self.start_iteration})
        else:
            base = Path(self.ckpt_path)
            cfg = {
                "params": {n: self._p(n) for n in self._param_names},
                "gamma_macro_effective": self.gamma_macro,
                "clip_sample_range_effective": self.dppo.clip_sample_range,
                "clip_sample_range_per_dim_effective": self.dppo.clip_sample_range_per_dim,
                "base_model": {f: {"path": str(base / f), "sha256": _sha256(base / f)}
                               for f in ("model.safetensors", "config.json") if (base / f).exists()},
                **info,
                "resumes": [],
            }
        _atomic_write_json(path, cfg)

    # ------------------------------------------------------------------
    # Guardado y reanudación
    # ------------------------------------------------------------------
    def _rl_state(self, iteration: int) -> Dict[str, Any]:
        # Un entorno: el dict de siempre; varios: lista (un estado por entorno)
        sampler = pack_sampler_states(self.env_pool.get_sampler_states())
        return {
            "iteration": iteration,
            "env_steps_total": self._committed[0],
            "macro_steps_total": self._committed[1],
            "episodes_total": self._committed[2],
            "critic": self.dppo.critic.state_dict(),
            "actor_ft": self.dppo.actor_ft.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "rng": {
                "python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "sampler_state": sampler,
        }

    def _save_last(self, iteration: int) -> None:
        """Escribe last/ (export + rl_state.pt) en una carpeta temporal y la intercambia por rename."""
        tmp = self.output_dir / "last.tmp"
        final = self.output_dir / "last"
        old = self.output_dir / "last.old"
        for d in (tmp, old):
            if d.exists():
                shutil.rmtree(d)
        self.dppo.export_pretrained(tmp)
        torch.save(self._rl_state(iteration), tmp / "rl_state.pt")
        fsync_tree(tmp)  # datos a disco antes de renombrar (ext4 puede dejar vacío un archivo renombrado sin fsync)
        if final.exists():
            os.rename(final, old)
        os.rename(tmp, final)
        fsync_path(self.output_dir)
        if old.exists():
            shutil.rmtree(old)
            fsync_path(self.output_dir)

    def _load_state(self) -> None:
        # last -> last.old -> checkpoints/iter_N más alto con rl_state.pt (avisa cuál usó)
        last, source, st = pick_resume_dir(
            self.output_dir, lambda p: torch.load(p, map_location=self.device, weights_only=False),
            self.get_logger().warning)
        path = last / "rl_state.pt"
        self.dppo.actor_ft.load_state_dict(st["actor_ft"])
        self.dppo.critic.load_state_dict(st["critic"])
        self.actor_optimizer.load_state_dict(st["actor_optimizer"])
        self.critic_optimizer.load_state_dict(st["critic_optimizer"])
        self.start_iteration = int(st["iteration"]) + 1
        self.env_steps_total = int(st["env_steps_total"])
        self.macro_steps_total = int(st["macro_steps_total"])
        self.episodes_total = int(st["episodes_total"])
        rng = st["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        self._sampler_state_to_restore = st.get("sampler_state")
        if isinstance(self._sampler_state_to_restore, (list, tuple)) and len(self._sampler_state_to_restore) != self.n_envs:
            self.get_logger().warning(
                f"rl_state.pt guarda {len(self._sampler_state_to_restore)} muestreadores y esta corrida usa "
                f"{self.n_envs} entornos: los sobrantes se descartan y los que faltan arrancan de la semilla.")
        elif not isinstance(self._sampler_state_to_restore, (list, tuple)) and self.n_envs > 1:
            self.get_logger().warning("rl_state.pt trae un solo muestreador: se aplica al entorno 0.")
        saved = int(st["iteration"])
        self._trim_csv_for_resume(self.iter_csv, "iteration", saved)
        kept_eps = self._trim_csv_for_resume(self.episode_csv, "iteration_end", saved)
        if len(kept_eps) != self.episodes_total:
            self.get_logger().warning(
                f"rl_episodes.csv tiene {len(kept_eps)} episodios y el estado guardado {self.episodes_total}: "
                "revisar antes de confiar en los ids.")
        # Los ids son únicos aunque haya varios episodios abiertos a la vez: continúan del mayor id cerrado
        self._ep_counter = max([int(r["episode_id"]) for r in kept_eps], default=0)
        self._ep_counter = max(self._ep_counter, self.episodes_total)
        self.recent_success.clear()
        for r in kept_eps[-50:]:
            self.recent_success.append(int(r["success"]))
        self.get_logger().info(f"Reanudando desde la iteración {self.start_iteration} ({path})")

    def _save_periodic(self, itr: int) -> None:
        save_every = int(self._p("save_every_iterations"))
        state_every = int(self._p("save_state_every_iterations"))
        do_export = save_every > 0 and itr % save_every == 0
        do_state = state_every > 0 and itr % state_every == 0
        if not (do_export or do_state):
            return
        d = self.output_dir / f"checkpoints/iter_{itr}"
        self.dppo.export_pretrained(d)
        if do_state:
            torch.save(self._rl_state(itr), d / "rl_state.pt")
        fsync_tree(d)
        fsync_path(d.parent)
        self.get_logger().info(f"Checkpoint periódico guardado en: {d}")

    # ------------------------------------------------------------------
    # Rollout
    # ------------------------------------------------------------------
    def _make_episode(self, env_id: int, itr: int, info: Dict[str, Any]) -> Dict[str, Any]:
        self._ep_counter += 1
        ep = new_episode_dict(self._ep_counter, itr, info)
        ep["env_id"] = env_id
        sp = ep["spawn"]
        live = self._env_live[env_id]
        live.update(episode_id=ep["episode_id"], env_steps_in_episode=0, spawn_region=ep["spawn_region"],
                    spawn_x=sp[0], spawn_y=sp[1])
        top = {} if env_id else dict(episode_id=ep["episode_id"], env_steps_in_episode=0,
                                     spawn_region=ep["spawn_region"], spawn_x=sp[0], spawn_y=sp[1])
        self._write_live(force=True, **top)
        return ep

    def _on_substep(self, env_id: int, ep: Dict[str, Any], r: float, value: float, a_sub: np.ndarray,
                    info: Dict[str, Any]) -> None:
        """Métricas rqt_plot por sub-paso (solo del entorno 0: varios entornos mezclarían las series)."""
        self.env_steps_total += 1
        if env_id == 0:
            self._publish_rl_step_metrics(r, ep["sparse_return"], value, a_sub, info)

    def _on_macro(self, env_id: int, ep: Dict[str, Any], n_substeps: int) -> None:
        self.macro_steps_total += 1
        self._env_live[env_id]["env_steps_in_episode"] = ep["env_steps"]
        top = dict(env_steps_in_episode=ep["env_steps"]) if env_id == 0 else {}
        self._write_live(iteration=self._cur_itr, phase="rollout", **top)

    def _close_episode(self, env_id: int, ep: Dict[str, Any], itr: int, outcome: str) -> Dict[str, Any]:
        """Callback ``close_episode(env_id, ep, itr, outcome)`` de ``VectorRollout`` (multi_domain_envs.py)."""
        success = int(outcome == "success")
        self.episodes_total += 1
        self.recent_success.append(success)
        sp, obj = ep["spawn"], ep["obj_init"]
        row = {
            "schema_version": SCHEMA_VERSION, "episode_id": ep["episode_id"], "env_id": env_id,
            "iteration_start": ep["iteration_start"], "iteration_end": itr, "timestamp_utc": _utc_now(),
            "spawn_region": ep["spawn_region"], "spawn_x": sp[0], "spawn_y": sp[1], "spawn_z": sp[2],
            "spawn_yaw": sp[3], "obj_init_x": obj[0], "obj_init_y": obj[1], "obj_init_z": obj[2],
            "outcome": outcome, "success": success, "env_steps": ep["env_steps"], "macro_steps": ep["macro_steps"],
            "wall_s": round(time.time() - ep["t0"], 1), "sparse_return": round(ep["sparse_return"], 5),
            "dense_return": round(ep["dense_return"], 4),
            "min_dist_tcp_obj_m": "" if ep["min_dist"] == float("inf") else round(ep["min_dist"], 5),
            "max_lift_m": round(ep["max_lift"], 5), "ever_clamped": ep["ever_clamped"],
            "done_flag_max": round(ep["done_flag_max"], 4),
            "spawn_rejections": ep.get("spawn_rejections", 0),
        }
        self._append_csv(self.episode_csv, EPISODE_COLUMNS, row)
        self.get_logger().info(
            f"[Episodio {ep['episode_id']}] env {env_id} (dominio {self._env_domains[env_id]}) {outcome} | pasos de entorno {ep['env_steps']} | "
            f"retorno {ep['sparse_return']:.2f} | región {ep['spawn_region']} | "
            f"éxito últimos {len(self.recent_success)}: {np.mean(self.recent_success):.2f}")
        return row

    # ------------------------------------------------------------------
    # Bucle principal
    # ------------------------------------------------------------------
    def _run_training_loop(self):
        try:
            self._training_loop()
        except SimDownError as e:
            self.failed = True
            self.get_logger().error(f"Simulación caída: {e} Se guarda last/ (iteración {self._cur_itr - 1}) y se termina.")
            try:
                self._save_last(self._cur_itr - 1)
            except Exception:
                self.get_logger().error("No se pudo guardar last/:\n" + traceback.format_exc())
        except Exception:
            self.failed = True
            self.get_logger().error("Fallo en el bucle de entrenamiento:\n" + traceback.format_exc())
        finally:
            try:
                self.env_pool.close()
            except Exception:
                self.get_logger().error("Cierre de los entornos:\n" + traceback.format_exc())
            rclpy.try_shutdown()

    def _training_loop(self):
        time.sleep(2.0)  # Breve pausa para asegurar suscripciones de ROS 2
        n_iterations = int(self._p("n_iterations"))
        n_warmup = int(self._p("n_critic_warmup_itr"))
        update_epochs = int(self._p("update_epochs"))
        batch_size = int(self._p("batch_size"))
        target_kl = float(self._p("target_kl"))
        max_grad_norm = float(self._p("max_grad_norm"))
        plot_every = int(self._p("plot_every_iterations"))
        self.get_logger().info("Arrancando bucle principal de entrenamiento DPPO.")

        if self._sampler_state_to_restore is not None:
            self.env_pool.set_sampler_states(unpack_sampler_states(self._sampler_state_to_restore, self.n_envs))
        self._cur_itr = self.start_iteration
        self._write_live(force=True, phase="reset")
        self.rollout.start(self.start_iteration)

        for itr in range(self.start_iteration, n_iterations + 1):
            self._cur_itr = itr
            if self.stop_file.exists():
                self.get_logger().info(f"Archivo de parada detectado ({self.stop_file}): guardando last/ y saliendo.")
                if itr > self.start_iteration:
                    self._save_last(itr - 1)
                self._consume_stop_file("cumplido")
                return
            self._write_live(force=True, iteration=itr, phase="rollout")
            self.get_logger().info(f"==================== ITERACIÓN RL {itr}/{n_iterations} ====================")
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            # ── FASE 1: RECOLECCIÓN ───────────────────────────────────────
            t0 = time.time()
            finished = self.rollout.collect(itr, int(self._p("n_steps_per_iteration")))
            wall_rollout = time.time() - t0

            # ── FASE 2: GAE ───────────────────────────────────────────────
            self.buffer.compute_gae(self.rollout.current_values())
            ev = self.buffer.explained_variance()

            # ── FASE 3: OPTIMIZACIÓN ──────────────────────────────────────
            self._write_live(force=True, phase="update")
            t1 = time.time()
            is_warmup = itr <= n_warmup
            if is_warmup:
                self.get_logger().info(f"[Warmup Crítico {itr}/{n_warmup}] U-Net congelada; entrenando solo V(s).")
            planned = self.buffer.n_minibatches(batch_size, update_epochs)
            applied = 0
            kl_early_stop = 0
            tracker: List[Dict[str, float]] = []
            self.dppo.train()  # sigue en eval a propósito (ver DPPOPolicyAdapter.train)
            for batch in self.buffer.get_sampler(batch_size=batch_size, update_epochs=update_epochs):
                losses = self.dppo.compute_dppo_loss(**batch, critic_only=is_warmup)
                kl = float(losses["approx_kl"].item())
                tracker.append({k: float(v.item()) for k, v in losses.items()})
                if not is_warmup and kl > target_kl:
                    # Corte por KL ANTES de aplicar el paso de este minilote
                    self.get_logger().warning(f"approx_kl {kl:.4f} > target_kl {target_kl}: se corta la actualización.")
                    kl_early_stop = 1
                    break
                if is_warmup:
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    losses["critic_loss"].backward()
                    torch.nn.utils.clip_grad_norm_(self.dppo.critic.parameters(), max_grad_norm)
                    self.critic_optimizer.step()
                else:
                    self.actor_optimizer.zero_grad(set_to_none=True)
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    losses["total_loss"].backward()
                    torch.nn.utils.clip_grad_norm_(self.dppo.actor_ft.parameters(), max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(self.dppo.critic.parameters(), max_grad_norm)
                    self.actor_optimizer.step()
                    self.critic_optimizer.step()
                applied += 1
            wall_update = time.time() - t1

            # ── FASE 4: MÉTRICAS Y GUARDADO ───────────────────────────────
            def mean_of(key: str) -> float:
                return float(np.mean([t[key] for t in tracker])) if tracker else float("nan")

            n_fin = len(finished)
            succ = sum(int(r["success"]) for r in finished)
            row = {
                "schema_version": SCHEMA_VERSION, "iteration": itr, "timestamp_utc": _utc_now(),
                "wall_rollout_s": round(wall_rollout, 2), "wall_update_s": round(wall_update, 2),
                "env_steps_total": self.env_steps_total, "macro_steps_total": self.macro_steps_total,
                "episodes_total": self.episodes_total,
                "episodes_finished_iter": n_fin, "successes_iter": succ,
                "success_rate_last50": round(float(np.mean(self.recent_success)), 4) if self.recent_success else "",
                "mean_ep_env_steps_iter": round(float(np.mean([r["env_steps"] for r in finished])), 1) if finished else "",
                "policy_loss": mean_of("policy_loss"), "critic_loss": mean_of("critic_loss"), "bc_loss": mean_of("bc_loss"),
                "approx_kl_mean": mean_of("approx_kl"),
                "approx_kl_max": max((t["approx_kl"] for t in tracker), default=float("nan")),
                "clipfrac_mean": mean_of("clipfrac"), "ratio_mean": mean_of("ratio_mean"),
                "n_minibatches_applied": applied, "n_minibatches_planned": planned, "kl_early_stop": kl_early_stop,
                "explained_variance": ev, "value_mean": float(self.buffer.values[:self.buffer.ptr].mean()),
                "return_mean": float(self.buffer.returns[:self.buffer.ptr].mean()),
                "adv_raw_mean": self.buffer.adv_raw_mean, "adv_raw_std": self.buffer.adv_raw_std,
                "is_warmup": int(is_warmup), "actor_lr": self.actor_optimizer.param_groups[0]["lr"],
                "critic_lr": self.critic_optimizer.param_groups[0]["lr"],
                "gpu_mem_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else 0.0,
            }
            self._append_csv(self.iter_csv, ITER_COLUMNS, row)
            self.get_logger().info(
                f"Iteración {itr}: rollout {wall_rollout:.0f}s, update {wall_update:.1f}s | episodios {n_fin} "
                f"(éxitos {succ}) | KL {row['approx_kl_mean']:.4f} | minilotes {applied}/{planned} | EV {ev:.3f}")
            self._publish_rl_iter_metrics(float(row["return_mean"]), row["policy_loss"], row["critic_loss"], row["approx_kl_mean"])
            self._record_db(itr, row, wall_rollout + wall_update)

            self._committed = (self.env_steps_total, self.macro_steps_total, self.episodes_total)
            self._save_last(itr)
            self._save_periodic(itr)
            if plot_every > 0 and itr % plot_every == 0:
                self._plot_curves()

        self._plot_curves()
        # Marca explícita de fin para el supervisor (tools/sim/rl_supervisor.sh)
        self._write_live(force=True, phase="finished")
        self.get_logger().info("Entrenamiento DPPO completado.")

    # ------------------------------------------------------------------
    # Publicación y registro
    # ------------------------------------------------------------------
    def _publish_rl_step_metrics(self, r: float, cur_ep_reward: float, critic_val: float, action_sub: np.ndarray, info: Dict[str, Any]):
        """Publica métricas escalares paso a paso durante los rollouts de RL para monitoreo en rqt_plot."""
        if not self.enable_metrics:
            return

        def pub(name: str, v: float):
            self._pubs[name].publish(Float32(data=float(v)))

        pub("instant_reward", r)
        pub("episode_reward", cur_ep_reward)
        pub("critic_value", critic_val)
        pub("done_flag", float(action_sub[8]) if len(action_sub) >= 9 else 0.0)
        for key in ("pseudo_force", "dist_hover", "dist_target", "r_approach", "r_orient", "r_grasp", "r_transport"):
            if info and key in info:
                pub(key, info[key])

    def _publish_rl_iter_metrics(self, mean_ret: float, mean_p_loss: float, mean_c_loss: float, mean_kl: float):
        """Publica el resumen de optimización por iteración a tópicos ROS 2 para rqt_plot."""
        if not self.enable_metrics:
            return
        for name, v in (("iter_mean_reward", mean_ret), ("iter_policy_loss", mean_p_loss),
                        ("iter_critic_loss", mean_c_loss), ("iter_approx_kl", mean_kl)):
            self._pubs[name].publish(Float32(data=float(v)))

    def _record_db(self, itr: int, row: Dict[str, Any], elapsed: float) -> None:
        """Hook SQLite fail-safe (nunca detiene el entrenamiento)."""
        try:
            from visuomotor_core.utils.tracker import record_rl_run
            sr = row["success_rate_last50"]
            record_rl_run(
                run_id=f"rl_{self.output_dir.name}", base_checkpoint=str(self.ckpt_path), iterations_completed=itr,
                mean_reward=float(row["return_mean"]), policy_loss=float(row["policy_loss"]),
                critic_loss=float(row["critic_loss"]), approx_kl=float(row["approx_kl_mean"]),
                task_success_rate=round(100.0 * float(sr), 2) if sr != "" else 0.0, duration_s=round(elapsed, 2),
                checkpoint_dir=str(self.output_dir),
                metadata={"respawn_mode": str(self._p("respawn_mode")), "target_kl": float(self._p("target_kl")),
                          "ft_denoising_steps": int(self._p("ft_denoising_steps")),
                          "reward_mode": str(self._p("reward_mode")), "is_warmup": bool(row["is_warmup"])},
            )
        except Exception as e:
            self.get_logger().debug(f"[DB Tracker Fail-Safe] Error no crítico: {e}")

    # ------------------------------------------------------------------
    # Figuras
    # ------------------------------------------------------------------
    def _plot_curves(self) -> None:
        """Curvas de entrenamiento (PNG 300 dpi y PDF), leyendo los CSV. Eje inferior iteraciones, superior pasos de entorno."""
        try:
            its = self._read_csv(self.iter_csv)
            eps = self._read_csv(self.episode_csv)
            if not its:
                return

            def col(rows, key):
                return np.array([float(r[key]) if r[key] not in ("", "nan") else np.nan for r in rows])

            x = col(its, "iteration")
            steps = col(its, "env_steps_total")
            fwd = lambda v: np.interp(v, x, steps)
            inv = lambda s: np.interp(s, steps, x)
            fig, axs = plt.subplots(2, 3, figsize=(17, 9))
            fig.suptitle(f"DPPO online fine-tuning: {self.run_name}", fontsize=14, fontweight="bold")

            # 1. Tasa de éxito por episodio (media móvil e IC de Wilson 95 %)
            ax = axs[0, 0]
            if eps:
                s = np.array([int(r["success"]) for r in eps])
                ex = np.array([float(r["iteration_end"]) for r in eps])
                w = 50
                rate, lo, hi = [], [], []
                for i in range(len(s)):
                    win = s[max(0, i + 1 - w): i + 1]
                    l, h = wilson_interval(int(win.sum()), len(win))
                    rate.append(win.mean()); lo.append(l); hi.append(h)
                ax.plot(ex, rate, color="#1f77b4", label=f"Moving average ({w} episodes)")
                ax.fill_between(ex, lo, hi, color="#1f77b4", alpha=0.2, label="Wilson 95% CI")
            ax.set_ylim(-0.02, 1.02)
            ax.set_ylabel("Success rate")
            ax.set_title("Episode success rate")
            ax.legend(loc="best", fontsize=8)

            # 2. Largo de episodio
            ax = axs[0, 1]
            if eps:
                ax.scatter([float(r["iteration_end"]) for r in eps], [float(r["env_steps"]) for r in eps], s=6, alpha=0.4,
                           color="#7f7f7f", label="Per episode")
            ax.plot(x, col(its, "mean_ep_env_steps_iter"), color="#d62728", label="Mean per iteration")
            ax.set_ylabel("Environment steps per episode")
            ax.set_title("Episode length")
            ax.legend(loc="best", fontsize=8)

            # 3. approx_kl
            ax = axs[0, 2]
            ax.plot(x, col(its, "approx_kl_mean"), color="#9467bd", label="approx_kl mean")
            ax.plot(x, col(its, "approx_kl_max"), color="#c5b0d5", label="approx_kl max")
            ax.axhline(float(self._p("target_kl")), color="r", linestyle="--", label="target_kl")
            ax.set_yscale("log")
            ax.set_ylabel("approx KL (k3)")
            ax.set_title("Policy shift per iteration")
            ax.legend(loc="best", fontsize=8)

            # 4. clipfrac
            ax = axs[1, 0]
            ax.plot(x, col(its, "clipfrac_mean"), color="#2ca02c")
            ax.set_ylabel("Clip fraction")
            ax.set_title("PPO clip fraction")

            # 5. Pérdidas
            ax = axs[1, 1]
            ax.plot(x, col(its, "policy_loss"), color="#2ca02c", label="Policy loss")
            ax.plot(x, col(its, "bc_loss"), color="#17becf", label="BC loss")
            ax2 = ax.twinx()
            ax2.plot(x, col(its, "critic_loss"), color="#ff7f0e", label="Critic loss")
            ax2.set_ylabel("Critic loss")
            ax.set_ylabel("Policy / BC loss")
            ax.set_title("Losses")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)

            # 6. Varianza explicada
            ax = axs[1, 2]
            ax.plot(x, col(its, "explained_variance"), color="#8c564b")
            ax.axhline(0.0, color="k", linewidth=0.6)
            ax.set_ylabel("Explained variance")
            ax.set_title("Critic explained variance")

            for ax in axs.ravel():
                ax.set_xlabel("Iteration")
                ax.grid(True, linestyle="--", alpha=0.5)
                if len(x) > 1:
                    top = ax.secondary_xaxis("top", functions=(fwd, inv))
                    top.set_xlabel("Environment steps")
            plt.tight_layout()
            fig.savefig(self.output_dir / "rl_training_curves.png", dpi=300, bbox_inches="tight")
            fig.savefig(self.output_dir / "rl_training_curves.pdf", bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            self.get_logger().warning(f"Error generando gráficas de RL con matplotlib: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = RLTrainNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if getattr(node, "failed", False):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
