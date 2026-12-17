"""
DPPOPolicyAdapter — Bridge entre DiffusionPolicy (Chi) y DPPO (ReinFlow / Ren et al.).

Este módulo adapta la arquitectura DiffusionPolicy (1D U-Net + ResNet-18 GroupNorm + SpatialSoftmax)
para su optimización mediante Proximal Policy Optimization sobre el MDP de denoising,
manteniendo CERO dependencias de ROS (Off-ROS / Python Puro).

Principios Matemáticos:
- Inner MDP sobre las transiciones de denoising reversas x_k -> x_{k-1}.
- Ruido y log-prob solo en las dimensiones exploradas (xyz y garra); cuaternión y done son la media.
- Suelo de varianza de exploración: min_sampling_denoising_std y min_logprob_denoising_std.
- Clipping PPO dinámico exponencial a lo largo del proceso de difusión.
- Descuento temporal interno gamma_denoising.
- Canonicidad estricta de cuaterniones (q_w >= 0).
- Regularización elástica de Behavior Cloning (BC) contra el modelo maestro congelado.
"""

import copy
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from visuomotor_core.models.config import DiffusionConfig
from visuomotor_core.models.diffusion_policy import DiffusionPolicy, DiffusionModel, DDIMSchedulerPerDimClip

log = logging.getLogger(__name__)


@dataclass
class DPPOConfig:
    """Hiperparámetros matemáticos para el entrenamiento DPPO."""
    # --- Denoising MDP ---
    denoising_steps: int = 10              # Pasos totales DDIM en inferencia
    ft_denoising_steps: int = 10           # Pasos finales a optimizar con gradiente PPO (= denoising_steps por defecto)
    gamma_denoising: float = 0.99          # Descuento a través de los pasos de difusión
    
    # --- PPO Clipping Schedule ---
    clip_ploss_coef: float = 0.01          # epsilon final en k = ft_denoising_steps
    clip_ploss_coef_base: float = 0.001    # epsilon base en k = 0
    clip_ploss_coef_rate: float = 3.0      # Tasa exponencial de crecimiento
    clip_vloss_coef: Optional[float] = 0.5 # Clipping de la función de valor
    vf_coef: float = 0.5                   # Peso del loss del crítico
    
    # --- Regularización Anti-Catastrophic Forgetting ---
    use_bc_loss: bool = True               # Activa regularización hacia la política supervisada
    bc_loss_coef: float = 0.02             # Coeficiente lambda_BC
    
    # --- Exploración y Suelos de Varianza ---
    eta: float = 0.5                       # Estocasticidad DDIM (0 = determinista, 1 = DDPM)
    min_sampling_denoising_std: float = 0.08  # Suelo de desviación estándar en rollout
    min_logprob_denoising_std: float = 0.08   # Suelo de desviación en evaluación de log-probabilidad
    # Dimensiones de la acción con ruido de exploración y log-prob (xyz y garra); el resto (cuaternión, done)
    # se mantiene en la media determinista.
    explore_dims: List[int] = field(default_factory=lambda: [0, 1, 2, 7])
    # Rango del recorte de x0 del scheduler DDIM (clip_sample). -1 = el del modelo (hoy 1.0). Si es > 0 se aplica a
    # los schedulers de actor y actor_ft y se escribe en el config.json exportado.
    clip_sample_range: float = -1.0
    # Rango de recorte de x0 POR DIMENSIÓN de la acción (lista de largo action_dim, > 0). Excluyente con
    # ``clip_sample_range`` > 0. Reemplaza el scheduler de actor y actor_ft por ``DDIMSchedulerPerDimClip``.
    clip_sample_range_per_dim: Optional[List[float]] = None
    # Recorte de |log ratio| solo por estabilidad numérica de exp(); no es el recorte de PPO.
    log_ratio_clamp: float = 20.0
    
    # --- Action Horizon Slicing ---
    act_steps: int = 3                     # Cantidad de acciones ejecutadas en el entorno
    
    # --- GAE & Ventajas ---
    gamma: float = 0.99                    # Descuento temporal del entorno
    gae_lambda: float = 0.95              # Factor lambda para GAE
    clip_advantage_lower_quantile: float = 0.05
    clip_advantage_upper_quantile: float = 0.95


class CriticObs(nn.Module):
    """
    Función de valor V(s) basada exclusivamente en el vector propioceptivo.
    Entrada: cond["state"] de dimensión [B, T_o * D_o].
    """
    def __init__(self, obs_dim: int, hidden_dims: List[int] = [256, 256, 256], activation: str = "Mish"):
        super().__init__()
        layers = []
        in_dim = obs_dim
        act_cls = getattr(nn, activation)
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), act_cls()])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)
        
        # Inicialización de sesgo optimista leve para evitar colapso inicial
        nn.init.constant_(self.network[-1].bias, 1.0)

    def forward(self, cond: Dict[str, Tensor]) -> Tensor:
        state = cond["state"]
        if state.dim() == 3:
            state = state.flatten(1)
        return self.network(state).squeeze(-1)


class ViTCriticAdapter(nn.Module):
    """
    Función de valor V(s_rgb, s_state) multimodal.
    Reutiliza el rgb_encoder preentrenado (ResNet-18 GroupNorm + SpatialSoftmax)
    congelado, garantizando que el espacio latente visual sea estacionario.
    """
    def __init__(self, rgb_encoder: nn.Module, state_dim: int, n_obs_steps: int,
                 hidden_dims: List[int] = [256, 256, 256]):
        super().__init__()
        # Clonar el encoder visual y congelar sus parámetros
        self.rgb_encoder = copy.deepcopy(rgb_encoder)
        for p in self.rgb_encoder.parameters():
            p.requires_grad = False
        self.rgb_encoder.eval()

        self.n_obs_steps = n_obs_steps
        visual_dim = self.rgb_encoder.feature_dim * n_obs_steps
        total_in_dim = visual_dim + (state_dim * n_obs_steps)

        layers = []
        in_dim = total_in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.Mish()])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)
        nn.init.constant_(self.mlp[-1].bias, 1.0)

    def forward_features(self, features: Tensor, state: Tensor) -> Tensor:
        """V a partir de rasgos ya codificados: ``features [B, T_o, F]`` y ``state [B, T_o, S]`` (normalizado)."""
        x = torch.cat([features.flatten(1), state.flatten(1)], dim=-1)
        return self.mlp(x).squeeze(-1)

    def forward(self, cond: Dict[str, Tensor]) -> Tensor:
        # rgb shape: [B, T_o, C, H, W]
        rgb = cond["rgb"]
        b, t_o, c, h, w = rgb.shape
        rgb_flat = rgb.reshape(b * t_o, c, h, w)

        with torch.no_grad():
            features = self.rgb_encoder(rgb_flat)  # [B * T_o, feature_dim]
        features = features.view(b, t_o, self.rgb_encoder.feature_dim)
        return self.forward_features(features, cond["state"])


class DPPOPolicyAdapter(nn.Module):
    """
    Adapter que orquesta el Actor Preentrenado (Frozen), el Actor Trainable (Fine-Tuned)
    y el Crítico para el algoritmo DPPO.

    Nota: con ``torch.backends.cudnn.allow_tf32 = True`` (valor por defecto) la salida de la U-Net depende del tamaño
    del lote (~1e-5); dividida por std=0,04 ensucia la razón de PPO (~1e-3). El nodo de entrenamiento lo desactiva.

    Flujo: ``encode_obs`` codifica la imagen UNA vez (los tres encoders tienen pesos idénticos);
    ``sample_actions_with_chain`` / ``logprobs_from_chain`` / ``compute_dppo_loss`` trabajan sobre esos rasgos.
    """
    def __init__(self, pretrained_path: Union[str, Path], dppo_config: DPPOConfig,
                 critic_type: str = "vit", device: str = "cuda"):
        super().__init__()
        self.cfg = dppo_config
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # 1. Cargar política supervisada maestra
        self.base_policy = DiffusionPolicy.from_pretrained(Path(pretrained_path))
        self.base_policy.eval()

        # Extraer configuraciones y módulos de normalización originales
        self.policy_config = self.base_policy.config
        self.normalize_inputs = self.base_policy.normalize_inputs
        self.normalize_targets = self.base_policy.normalize_targets
        self.unnormalize_outputs = self.base_policy.unnormalize_outputs

        # 2. Configurar Actor Maestro (Frozen) y Actor Fine-Tuned (Trainable)
        self.actor = self.base_policy.diffusion
        for p in self.actor.parameters():
            p.requires_grad = False
        self.actor.eval()

        self.actor_ft = copy.deepcopy(self.actor)
        for p in self.actor_ft.parameters():
            p.requires_grad = True

        # Congelar el backbone visual en actor_ft: así los rasgos de imagen son los mismos para el actor base,
        # el ajustado y el crítico, y se codifican una sola vez por observación.
        for p in self.actor_ft.rgb_encoder.parameters():
            p.requires_grad = False
        self.actor_ft.rgb_encoder.eval()

        # 3. Inicializar Crítico
        state_dim = self.policy_config.input_shapes["observation.state"][0]
        n_obs = self.policy_config.n_obs_steps
        if critic_type == "vit":
            self.critic = ViTCriticAdapter(
                rgb_encoder=self.actor.rgb_encoder,
                state_dim=state_dim,
                n_obs_steps=n_obs
            )
        else:
            self.critic = CriticObs(obs_dim=state_dim * n_obs)
        self.critic_type = critic_type

        # 4. Parámetros de Difusión y Schedules
        self.num_train_timesteps = self.policy_config.num_train_timesteps
        self.denoising_steps = self.cfg.denoising_steps
        self.ft_denoising_steps = self.cfg.ft_denoising_steps
        assert 1 <= self.ft_denoising_steps <= self.denoising_steps, "ft_denoising_steps debe estar en [1, denoising_steps]"
        self.horizon = self.policy_config.horizon
        self.action_dim = self.policy_config.output_shapes["action"][0]
        self.explore_dims = list(self.cfg.explore_dims)
        assert self.explore_dims and all(0 <= d < self.action_dim for d in self.explore_dims), "explore_dims inválido"

        # Rango de recorte de x0 (opcional): register_to_config actualiza el config congelado del scheduler
        if self.cfg.clip_sample_range_per_dim is not None:
            if self.cfg.clip_sample_range > 0.0:
                raise ValueError("clip_sample_range y clip_sample_range_per_dim son excluyentes.")
            rng = [float(r) for r in self.cfg.clip_sample_range_per_dim]
            if len(rng) != self.action_dim or any(r <= 0.0 for r in rng):
                raise ValueError(f"clip_sample_range_per_dim debe tener {self.action_dim} valores > 0. Got {rng}.")
            for m in (self.actor, self.actor_ft):
                sch = DDIMSchedulerPerDimClip.from_config(m.noise_scheduler.config)
                sch.set_clip_range_per_dim(rng)
                m.noise_scheduler = sch
            self.policy_config.clip_sample_range_per_dim = rng
        elif self.cfg.clip_sample_range > 0.0:
            for sch in (self.actor.noise_scheduler, self.actor_ft.noise_scheduler):
                sch.register_to_config(clip_sample_range=float(self.cfg.clip_sample_range))
            self.policy_config.clip_sample_range = float(self.cfg.clip_sample_range)
        self.clip_sample_range = float(self.actor.noise_scheduler.config.clip_sample_range)
        self.clip_sample_range_per_dim = (None if self.cfg.clip_sample_range_per_dim is None
                                          else [float(r) for r in self.cfg.clip_sample_range_per_dim])

        # Configurar timesteps del scheduler DDIM
        self.actor.noise_scheduler.set_timesteps(self.denoising_steps)
        self.actor_ft.noise_scheduler.set_timesteps(self.denoising_steps)
        self.timesteps = self.actor.noise_scheduler.timesteps.to(self.device)

        self.to(self.device)

        # Los rasgos de imagen se comparten entre actores y crítico: los pesos del encoder deben ser idénticos.
        self._assert_same_encoders()
        self.train(False)

    def _assert_same_encoders(self) -> None:
        ref = self.actor.rgb_encoder.state_dict()
        names = {"actor_ft": self.actor_ft.rgb_encoder}
        if hasattr(self.critic, "rgb_encoder"):
            names["critic"] = self.critic.rgb_encoder
        for name, enc in names.items():
            other = enc.state_dict()
            assert other.keys() == ref.keys(), f"rgb_encoder de {name} con claves distintas al del actor base"
            for k in ref:
                assert torch.equal(ref[k], other[k]), f"rgb_encoder de {name} difiere del actor base en {k}"

    def train(self, mode: bool = True):
        """Deja SIEMPRE todo en modo eval, sin importar ``mode``.

        ``DiffusionRgbEncoder`` aplica RandomCrop en modo entrenamiento (``crop_is_random``) mientras el rollout usa
        recorte central: los log-prob nuevos y viejos dejarían de ser comparables (en la corrida previa approx_kl
        mediana 0,87 frente a target_kl 0,05). La red no tiene Dropout ni BatchNorm (GroupNorm) y
        ``state_conditioning`` es "full", así que ninguna capa necesita el modo entrenamiento en RL. Los gradientes
        fluyen igual en eval.
        """
        return super().train(False)

    # ------------------------------------------------------------------------------------------
    # Observación y condición
    # ------------------------------------------------------------------------------------------
    def _canonicalize_quaternions(self, action_tensor: Tensor) -> Tensor:
        """Asegura que q_w >= 0 en las dimensiones de rotación de la acción [3:7]."""
        if action_tensor.shape[-1] >= 7:
            qw = action_tensor[..., 6:7]
            sign = torch.where(qw < 0.0, -1.0, 1.0)
            quat = action_tensor[..., 3:7] * sign
            action_tensor = torch.cat([action_tensor[..., :3], quat, action_tensor[..., 7:]], dim=-1)
        return action_tensor

    def _build_global_cond(self, model: DiffusionModel, batch: Dict[str, Tensor]) -> Tensor:
        """Codifica imagen + estado para formar el vector global_cond de la U-Net (misma definición que el modelo)."""
        img = batch["observation.image"]
        state = batch["observation.state"]
        b, t_o = img.shape[:2]
        img_flat = img.reshape(b * t_o, *img.shape[2:])
        features = model.rgb_encoder(img_flat)
        features = features.view(b, t_o, -1)
        return model.build_global_cond(features, state.reshape(b, t_o, -1))

    @torch.no_grad()
    def encode_obs(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Normaliza y codifica la observación UNA vez: ``{"features": [B,T_o,F], "state": [B,T_o,S]}``."""
        nb = self.normalize_inputs(dict(batch))
        img = nb["observation.image"]
        b, t_o = img.shape[:2]
        features = self.actor.rgb_encoder(img.reshape(b * t_o, *img.shape[2:])).view(b, t_o, -1)
        state = nb["observation.state"].reshape(b, t_o, -1)
        return {"features": features, "state": state}

    def _global_cond(self, encoded: Dict[str, Tensor]) -> Tensor:
        return self.actor.build_global_cond(encoded["features"], encoded["state"])

    def critic_value(self, encoded: Dict[str, Tensor]) -> Tensor:
        """V(s) ``[B]`` a partir de la observación codificada (solo el MLP del crítico lleva gradiente)."""
        if self.critic_type == "vit":
            return self.critic.forward_features(encoded["features"], encoded["state"])
        return self.critic({"state": encoded["state"]})

    # ------------------------------------------------------------------------------------------
    # Paso de denoising: media y desviaciones
    # ------------------------------------------------------------------------------------------
    def _ddim_mean(self, model_output: Tensor, t_val: int, sample: Tensor) -> Tensor:
        """Media del paso DDIM con eta=0 (diferenciable)."""
        return self.actor.noise_scheduler.step(
            model_output=model_output, timestep=t_val, sample=sample, eta=0.0).prev_sample

    def _step_stds(self, t_val: int) -> Tuple[float, float]:
        """(std de muestreo, std de log-prob) escalares del paso con timestep ``t_val``."""
        sch = self.actor.noise_scheduler
        step_size = sch.config.num_train_timesteps // sch.num_inference_steps
        var_val = float(sch._get_variance(t_val, t_val - step_size))
        std_val = self.cfg.eta * (var_val ** 0.5)
        std_sample = max(std_val, self.cfg.min_sampling_denoising_std)
        std_lp = max(std_sample, self.cfg.min_logprob_denoising_std)
        return std_sample, std_lp

    def _step_logprob(self, mean: Tensor, nxt: Tensor, std_lp: float) -> Tensor:
        """Log-prob gaussiano por elemento (sin recorte), media sobre explore_dims y los pasos ejecutados -> [B]."""
        start = self.policy_config.n_obs_steps - 1
        end = start + self.cfg.act_steps
        dims = self.explore_dims
        m = mean[:, start:end][..., dims]
        x = nxt[:, start:end][..., dims]
        lp = -0.5 * (((x - m) / std_lp) ** 2 + 2.0 * math.log(std_lp) + math.log(2.0 * math.pi))
        return lp.mean(dim=(-1, -2))

    # ------------------------------------------------------------------------------------------
    # Muestreo
    # ------------------------------------------------------------------------------------------
    @torch.no_grad()
    def sample_actions_with_chain(self, encoded: Dict[str, Tensor], deterministic: bool = False,
                                  generator: Optional[torch.Generator] = None) -> Dict[str, Tensor]:
        """
        Denoising en reversa registrando la cadena de los pasos ajustados y su log-prob.

        Los primeros ``denoising_steps - ft_denoising_steps`` pasos usan la U-Net base (deterministas); los últimos
        la ajustada, con ruido gaussiano (std = max(eta*sqrt(var_DDIM), min_sampling_std)) SOLO en ``explore_dims``.
        Con ``deterministic=True`` no hay ruido en ningún paso (DDIM eta=0); ``generator`` fija el ruido inicial.
        Devuelve ``actions [B,act_steps,D]`` y ``actions_full [B,H,D]`` (desnormalizadas), ``chains [B,K+1,H,D]``
        (normalizadas) y ``logprobs [B,K]`` (media sobre explore_dims y pasos ejecutados, como en DPPO).
        """
        cond = self._global_cond(encoded)
        b = cond.shape[0]
        sample = torch.randn((b, self.horizon, self.action_dim), device=cond.device, generator=generator)
        chains = [sample]
        logprobs_list = []
        split_idx = len(self.timesteps) - self.ft_denoising_steps
        explore = torch.zeros(self.action_dim, device=cond.device)
        explore[self.explore_dims] = 1.0

        for i, t in enumerate(self.timesteps):
            is_ft = i >= split_idx
            unet = self.actor_ft.unet if is_ft else self.actor.unet
            t_val = int(t.item())
            t_tensor = torch.full((b,), t_val, dtype=torch.long, device=cond.device)
            out = unet(sample, t_tensor, global_cond=cond)
            mean = self._ddim_mean(out, t_val, sample)
            if is_ft:
                std_s, std_lp = self._step_stds(t_val)
                if deterministic:
                    nxt = mean
                else:
                    noise = torch.randn(mean.shape, device=mean.device, generator=generator)
                    nxt = mean + std_s * noise * explore
                logprobs_list.append(self._step_logprob(mean, nxt, std_lp))
            else:
                nxt = mean
            sample = nxt
            chains.append(sample)

        actions_full = self.unnormalize_outputs({"action": sample})["action"]
        start = self.policy_config.n_obs_steps - 1
        return {
            "actions": actions_full[:, start: start + self.cfg.act_steps],
            "actions_full": actions_full,
            "chains": torch.stack(chains[split_idx:], dim=1),
            "logprobs": torch.stack(logprobs_list, dim=1),
        }

    @torch.no_grad()
    def act(self, encoded: Dict[str, Tensor], generator: Optional[torch.Generator] = None) -> Tensor:
        """Ruta de evaluación: acciones deterministas ``[B, act_steps, D]`` (DDIM eta=0, sin ruido de exploración).

        Son las mismas acciones ejecutadas (``[n_obs_steps-1 : +act_steps]`` del chunk) que en el rollout de RL.
        ``generator`` fija el ruido inicial y debe estar en el mismo dispositivo que ``encoded``.
        """
        if generator is not None:
            dev = encoded["features"].device
            assert generator.device.type == dev.type, f"generator en {generator.device}, la observación en {dev}"
        return self.sample_actions_with_chain(encoded, deterministic=True, generator=generator)["actions"]

    # ------------------------------------------------------------------------------------------
    # Recalculo con gradiente
    # ------------------------------------------------------------------------------------------
    def _ft_forward(self, encoded: Dict[str, Tensor], chains_prev: Tensor, chains_next: Tensor,
                    denoising_inds: Tensor) -> Tuple[Tensor, Tensor]:
        """Salida de la U-Net ajustada y log-prob [B] de la transición (misma fórmula que el muestreo)."""
        cond = self._global_cond(encoded)
        split_idx = len(self.timesteps) - self.ft_denoising_steps
        actual_t = self.timesteps[split_idx + denoising_inds]
        out = self.actor_ft.unet(chains_prev, actual_t, global_cond=cond)
        logprob = torch.zeros(chains_prev.shape[0], device=chains_prev.device, dtype=chains_prev.dtype)
        for d in denoising_inds.unique():
            mask = denoising_inds == d
            t_val = int(self.timesteps[split_idx + int(d)].item())
            mean = self._ddim_mean(out[mask], t_val, chains_prev[mask])
            _, std_lp = self._step_stds(t_val)
            logprob = logprob.masked_scatter(mask, self._step_logprob(mean, chains_next[mask], std_lp))
        return out, logprob

    def logprobs_from_chain(self, encoded: Dict[str, Tensor], chains_prev: Tensor, chains_next: Tensor,
                            denoising_inds: Tensor) -> Tensor:
        """Log-prob [B] de (chains_prev -> chains_next) bajo ``actor_ft``; la fórmula exacta del muestreo."""
        return self._ft_forward(encoded, chains_prev, chains_next, denoising_inds)[1]

    def compute_dppo_loss(self, encoded: Dict[str, Tensor], chains_prev: Tensor, chains_next: Tensor,
                          denoising_inds: Tensor, returns: Tensor, old_values: Tensor,
                          advantages: Tensor, old_logprobs: Tensor, critic_only: bool = False) -> Dict[str, Tensor]:
        """
        PPO recortado por paso de difusión + pérdida del crítico + BC contra la U-Net base. Todo ``[B]``.
        Con critic_only=True solo calcula el crítico (warmup).
        """
        b = returns.shape[0]
        for name, x in (("old_values", old_values), ("advantages", advantages), ("old_logprobs", old_logprobs),
                        ("denoising_inds", denoising_inds)):
            assert x.shape == (b,), f"{name} debe ser [B]={b}, llegó {tuple(x.shape)}"
        assert chains_prev.shape[0] == b and chains_next.shape == chains_prev.shape

        # 1. Pérdida del crítico
        values = self.critic_value(encoded)
        assert values.shape == (b,)
        if self.cfg.clip_vloss_coef is not None:
            v_clipped = old_values + torch.clamp(values - old_values, -self.cfg.clip_vloss_coef, self.cfg.clip_vloss_coef)
            critic_loss = 0.5 * torch.max((values - returns) ** 2, (v_clipped - returns) ** 2).mean()
        else:
            critic_loss = 0.5 * F.mse_loss(values, returns)

        zero_t = torch.zeros((), device=returns.device)
        if critic_only:
            return {"total_loss": self.cfg.vf_coef * critic_loss, "policy_loss": zero_t, "critic_loss": critic_loss,
                    "bc_loss": zero_t, "approx_kl": zero_t, "clipfrac": zero_t,
                    "ratio_mean": zero_t + 1.0, "ratio_max": zero_t + 1.0}

        # 2. Log-prob nuevo bajo actor_ft y razón de PPO
        student_out, new_lp = self._ft_forward(encoded, chains_prev, chains_next, denoising_inds)
        assert new_lp.shape == (b,)
        log_ratio = torch.clamp(new_lp - old_logprobs, -self.cfg.log_ratio_clamp, self.cfg.log_ratio_clamp)
        ratio = torch.exp(log_ratio)

        # 3. Descuento por paso de difusión y clip exponencial epsilon(k), ambos [B]
        steps_from_end = (self.ft_denoising_steps - 1 - denoising_inds).float()
        denoise_discount = self.cfg.gamma_denoising ** steps_from_end
        discounted_adv = advantages * denoise_discount
        t_norm = denoising_inds.float() / max(self.ft_denoising_steps - 1, 1)
        rate = self.cfg.clip_ploss_coef_rate
        exp_factor = (torch.exp(rate * t_norm) - 1.0) / (math.exp(rate) - 1.0)
        clip_coef = self.cfg.clip_ploss_coef_base + (self.cfg.clip_ploss_coef - self.cfg.clip_ploss_coef_base) * exp_factor
        assert denoise_discount.shape == (b,) and clip_coef.shape == (b,)

        surr1 = ratio * discounted_adv
        surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * discounted_adv
        policy_loss = -torch.min(surr1, surr2).mean()

        # 4. BC: la U-Net ajustada contra la base en los mismos timesteps y la misma condición global
        bc_loss = zero_t
        if self.cfg.use_bc_loss:
            cond = self._global_cond(encoded)
            split_idx = len(self.timesteps) - self.ft_denoising_steps
            actual_t = self.timesteps[split_idx + denoising_inds]
            with torch.no_grad():
                teacher_out = self.actor.unet(chains_prev, actual_t, global_cond=cond)
            bc_loss = F.mse_loss(student_out, teacher_out)

        total_loss = policy_loss + self.cfg.vf_coef * critic_loss + self.cfg.bc_loss_coef * bc_loss

        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - log_ratio).mean()          # k3
            clipfrac = ((ratio - 1.0).abs() > clip_coef).float().mean()
        return {"total_loss": total_loss, "policy_loss": policy_loss, "critic_loss": critic_loss,
                "bc_loss": bc_loss, "approx_kl": approx_kl.detach(), "clipfrac": clipfrac.detach(),
                "ratio_mean": ratio.mean().detach(), "ratio_max": ratio.max().detach()}

    def export_pretrained(self, output_path: Union[str, Path]):
        """
        Exporta los pesos de actor_ft en formato completamente compatible con
        DiffusionPolicy.from_pretrained(), permitiendo su uso inmediato en inference.launch.py.

        Advertencia: el DiffusionPolicy exportado usa la U-Net ajustada en TODOS los pasos de denoising. Si
        ft_denoising_steps < denoising_steps, la política entrenada (base en los primeros pasos) no es la exportada.
        """
        if self.ft_denoising_steps < self.denoising_steps:
            log.warning(
                "ft_denoising_steps (%d) < denoising_steps (%d): el modelo exportado usa la U-Net ajustada en los %d "
                "pasos y NO reproduce la política entrenada (los primeros %d pasos usaban la base).",
                self.ft_denoising_steps, self.denoising_steps, self.denoising_steps,
                self.denoising_steps - self.ft_denoising_steps)
        if self.denoising_steps != self.policy_config.num_inference_steps:
            log.warning("denoising_steps (%d) != num_inference_steps del config exportado (%s).",
                        self.denoising_steps, self.policy_config.num_inference_steps)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        # Crear instancia limpia para exportación
        export_policy = DiffusionPolicy(config=self.policy_config, dataset_stats=None)
        export_policy.diffusion.load_state_dict(self.actor_ft.state_dict())

        # Preservar buffers de normalización originales
        export_policy.normalize_inputs.load_state_dict(self.normalize_inputs.state_dict())
        export_policy.normalize_targets.load_state_dict(self.normalize_targets.state_dict())
        export_policy.unnormalize_outputs.load_state_dict(self.unnormalize_outputs.state_dict())

        export_policy.save_pretrained(output_path)
