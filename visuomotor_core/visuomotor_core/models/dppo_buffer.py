"""
PPODiffusionBuffer — Buffer de rollouts para DPPO sobre rasgos de observación ya codificados.

Almacena rollouts de interacción en simulación y organiza los datos para el MDP de denoising:
- Almacena [T pasos, E entornos, ...]: rasgos de imagen y estado (codificados una vez), cadenas de difusión
  y log-probabilidades por paso de denoising.
- Calcula retornos y ventajas mediante GAE(gamma_macro, lambda); terminated o fin de episodio cortan la propagación
  (las truncaciones traen su bootstrap sumado en la recompensa).
- Normaliza ventajas y aplica quantile clipping.
- Genera minibatches combinando pasos de entorno y pasos de difusión mediante índices desenrollados.
- Libre de dependencias de ROS (Python Puro / PyTorch).
"""

from typing import Dict, Generator, Optional, Tuple
import numpy as np
import torch
from torch import Tensor


class RunningRewardScaler:
    """
    Escalador adaptativo de recompensas basado en la desviación estándar
    móvil de los retornos empíricos descontados (similar a ReinFlow).
    """
    def __init__(self, gamma: float = 0.99, eps: float = 1e-4):
        self.gamma = gamma
        self.eps = eps
        self.running_r = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        scaled_rewards = np.zeros_like(rewards)
        for i, (r, d) in enumerate(zip(rewards, dones)):
            self.running_r = self.running_r * self.gamma + r
            self.count += 1
            delta = self.running_r - 0.0
            self.var += (delta ** 2 - self.var) / self.count
            std = np.sqrt(self.var) + self.eps
            scaled_rewards[i] = r / std
            if d:
                self.running_r = 0.0
        return scaled_rewards


class PPODiffusionBuffer:
    """
    Buffer de un rollout PPO: ``n_steps`` macro-pasos x ``n_envs`` entornos, en CPU.
    El espacio de muestreo es el aplanado T*E*K (K = ft_denoising_steps), como en DPPO.
    """
    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        n_obs_steps: int,
        state_dim: int,
        feature_dim: int,
        horizon: int,
        action_dim: int,
        ft_denoising_steps: int,
        gamma_macro: float,
        gae_lambda: float,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        adv_clip_quantiles: Optional[Tuple[float, float]] = (0.05, 0.95),
    ):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.K = ft_denoising_steps
        self.device = device
        self.gamma_macro = gamma_macro
        self.gae_lambda = gae_lambda
        # (lo, hi) con lo <= 0 y hi >= 1 equivale a no recortar
        if adv_clip_quantiles is not None and adv_clip_quantiles[0] <= 0.0 and adv_clip_quantiles[1] >= 1.0:
            adv_clip_quantiles = None
        self.adv_clip_quantiles = adv_clip_quantiles
        T, E, K = n_steps, n_envs, self.K
        self.features = torch.zeros((T, E, n_obs_steps, feature_dim))
        self.state = torch.zeros((T, E, n_obs_steps, state_dim))
        self.chains = torch.zeros((T, E, K + 1, horizon, action_dim))
        self.logprobs = torch.zeros((T, E, K))
        self.rewards = torch.zeros((T, E))
        self.values = torch.zeros((T, E))
        self.terminated = torch.zeros((T, E))
        self.episode_end = torch.zeros((T, E))
        self.advantages = torch.zeros((T, E))
        self.returns = torch.zeros((T, E))
        self.reset()

    def reset(self):
        """Vacía el buffer para una nueva iteración de recolección."""
        self.ptr = 0
        self.adv_raw_mean = 0.0
        self.adv_raw_std = 0.0

    def __len__(self) -> int:
        return self.ptr

    def add(self, features: Tensor, state: Tensor, chains: Tensor, logprobs: Tensor,
            reward: Tensor, value: Tensor, terminated: Tensor, episode_end: Tensor):
        """Agrega un macro-paso de todos los entornos; cada argumento tiene primera dimensión E."""
        assert self.ptr < self.n_steps, "Buffer lleno: llamar a reset() antes de agregar más pasos."
        t = self.ptr
        self.features[t] = features.detach().cpu().reshape(self.features[t].shape)
        self.state[t] = state.detach().cpu().reshape(self.state[t].shape)
        self.chains[t] = chains.detach().cpu().reshape(self.chains[t].shape)
        self.logprobs[t] = logprobs.detach().cpu().reshape(self.logprobs[t].shape)
        self.rewards[t] = torch.as_tensor(reward, dtype=torch.float32).detach().cpu().reshape(self.n_envs)
        self.values[t] = torch.as_tensor(value, dtype=torch.float32).detach().cpu().reshape(self.n_envs)
        self.terminated[t] = torch.as_tensor(terminated, dtype=torch.float32).detach().cpu().reshape(self.n_envs)
        self.episode_end[t] = torch.as_tensor(episode_end, dtype=torch.float32).detach().cpu().reshape(self.n_envs)
        self.ptr += 1

    @property
    def full(self) -> bool:
        return self.ptr >= self.n_steps

    def compute_gae(self, last_values: Tensor):
        """
        GAE(gamma_macro, lambda). ``last_values [E]`` = V(obs) tras el último paso.
        done = terminated OR episode_end corta la propagación; en una truncación el bootstrap ya está sumado en la
        recompensa del macro-paso.
        """
        n = self.ptr
        last_values = torch.as_tensor(last_values, dtype=torch.float32).detach().cpu().reshape(self.n_envs)
        last_gae = torch.zeros(self.n_envs)
        for t in reversed(range(n)):
            done = torch.clamp(self.terminated[t] + self.episode_end[t], max=1.0)
            next_value = last_values if t == n - 1 else self.values[t + 1]
            delta = self.rewards[t] + self.gamma_macro * next_value * (1.0 - done) - self.values[t]
            last_gae = delta + self.gamma_macro * self.gae_lambda * (1.0 - done) * last_gae
            self.advantages[t] = last_gae
        self.returns[:n] = self.advantages[:n] + self.values[:n]
        advs = self.advantages[:n]
        self.adv_raw_mean = float(advs.mean())
        self.adv_raw_std = float(advs.std()) if advs.numel() > 1 else 0.0

    def n_minibatches(self, batch_size: int, update_epochs: int) -> int:
        """Minilotes planeados por actualización."""
        total = self.ptr * self.n_envs * self.K
        return update_epochs * ((total + batch_size - 1) // batch_size)

    def explained_variance(self) -> float:
        """1 - Var(retorno - valor) / Var(retorno) sobre el rollout (nan si la varianza es 0)."""
        n = self.ptr
        ret = self.returns[:n].flatten()
        val = self.values[:n].flatten()
        var_y = float(ret.var()) if ret.numel() > 1 else 0.0
        if var_y < 1e-12:
            return float("nan")
        return 1.0 - float((ret - val).var()) / var_y

    def get_sampler(self, batch_size: int, update_epochs: int) -> Generator[Dict[str, object], None, None]:
        """
        Baraja el espacio aplanado (T*E*K) y entrega minilotes con todo ``[B]`` salvo ``encoded``, ``chains_*``.
        Las ventajas (por paso y entorno) se normalizan y se recortan por cuantiles.
        """
        n, E, K = self.ptr, self.n_envs, self.K
        total = n * E * K
        advs = self.advantages[:n]
        norm_advs = (advs - advs.mean()) / (advs.std() + 1e-8) if advs.numel() > 1 else advs.clone()
        if self.adv_clip_quantiles is not None and norm_advs.numel() > 1:
            low = torch.quantile(norm_advs.flatten(), self.adv_clip_quantiles[0])
            high = torch.quantile(norm_advs.flatten(), self.adv_clip_quantiles[1])
            norm_advs = torch.clamp(norm_advs, low, high)

        for _ in range(update_epochs):
            perm = torch.randperm(total)
            for s in range(0, total, batch_size):
                idx = perm[s: s + batch_size]
                step_i = idx // (E * K)
                env_i = (idx // K) % E
                k_i = idx % K
                dev = self.device
                yield {
                    "encoded": {"features": self.features[step_i, env_i].to(dev, non_blocking=True),
                                "state": self.state[step_i, env_i].to(dev, non_blocking=True)},
                    "chains_prev": self.chains[step_i, env_i, k_i].to(dev, non_blocking=True),
                    "chains_next": self.chains[step_i, env_i, k_i + 1].to(dev, non_blocking=True),
                    "denoising_inds": k_i.to(dev),
                    "returns": self.returns[step_i, env_i].to(dev, non_blocking=True),
                    "old_values": self.values[step_i, env_i].to(dev, non_blocking=True),
                    "advantages": norm_advs[step_i, env_i].to(dev, non_blocking=True),
                    "old_logprobs": self.logprobs[step_i, env_i, k_i].to(dev, non_blocking=True),
                }
