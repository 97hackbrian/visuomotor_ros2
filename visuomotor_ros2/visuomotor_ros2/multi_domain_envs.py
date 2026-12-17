"""
Varios entornos de simulación en un solo proceso (una instancia de Isaac Sim por dominio DDS) para DPPO.

Capas:
1. Lógica pura (sin ROS, probada con entornos falsos en ``tests/test_multi_env_rl.py``):
   ``macro_step`` (A sub-pasos, autoreset y contabilidad), ``EnvPool`` (reset y macro-paso en paralelo, orden de
   resultados estable), ``VectorRollout`` (rollout [T, E] sobre el buffer) y ayudas de reanudación del muestreador.
2. ``DomainEnvPool``: construye por dominio un contexto rclpy, un nodo, un executor (hilo propio, no daemon) y un
   ``GymROS2Env``, y los cierra de forma limpia. Solo esta clase toca rclpy.
"""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from visuomotor_ros2.env_logic import SpawnInvalidError

_LOG = logging.getLogger("multi_domain_envs")


class SimDownError(RuntimeError):
    """El simulador dejó de responder (timeouts seguidos o reset fallido): se guarda last/ y se termina."""


@dataclass
class MacroResult:
    """Resultado de un macro-paso de UN entorno."""
    reward: float = 0.0                       # suma de las recompensas de los sub-pasos
    terminated: bool = False
    truncated: bool = False
    info: Dict[str, Any] = field(default_factory=dict)        # info del último sub-paso
    final_obs: Any = None                     # obs del último sub-paso (para el bootstrap de truncación)
    n_substeps: int = 0
    sub_infos: List[Tuple[float, Dict[str, Any]]] = field(default_factory=list)   # (r, info) por sub-paso
    reset_obs: Any = None                     # obs tras el autoreset (None si el episodio sigue)
    reset_info: Optional[Dict[str, Any]] = None
    down: bool = False                        # el entorno quedó caído (no se debe seguir usando)
    error: str = ""


def reset_with_retry(env, retry_s: float = 10.0, sleep: Callable[[float], None] = time.sleep):
    """``env.reset()`` con un reintento tras ``retry_s``; si vuelve a fallar lanza ``SimDownError``."""
    try:
        return env.reset()
    except SpawnInvalidError as e:
        # los reintentos con pose nueva ya se agotaron dentro de reset(): no es un fallo transitorio del simulador
        raise SimDownError(f"env.reset() sin pose válida tras los reintentos: {e!r}") from e
    except Exception as e:
        _LOG.error("env.reset() falló (%r); se reintenta una vez en %.0f s.", e, retry_s)
        sleep(retry_s)
        try:
            return env.reset()
        except Exception as e2:
            raise SimDownError(f"env.reset() falló dos veces: {e2!r}") from e2


def macro_step(env, actions: np.ndarray, retry_s: float = 10.0, sleep: Callable[[float], None] = time.sleep,
               autoreset: bool = True) -> MacroResult:
    """Ejecuta los A sub-pasos de ``actions [A, D]`` (corta al terminar o truncar) y, si el episodio acabó,
    hace el autoreset dentro del mismo hilo."""
    res = MacroResult()
    try:
        for a_sub in actions:
            obs, r, term, trunc, info = env.step(a_sub)
            res.final_obs = obs
            res.reward += float(r)
            res.n_substeps += 1
            res.sub_infos.append((float(r), info))
            res.info = info
            res.terminated, res.truncated = bool(term), bool(trunc)
            if res.terminated or res.truncated:
                break
    except Exception as e:
        res.down, res.error = True, f"env.step() falló: {e!r}"
        return res
    if autoreset and (res.terminated or res.truncated):
        try:
            res.reset_obs, res.reset_info = reset_with_retry(env, retry_s, sleep)
        except SimDownError as e:
            res.down, res.error = True, str(e)
    return res


class EnvPool:
    """Conjunto de entornos con reset y macro-paso en paralelo. Los resultados salen siempre en el orden de ``envs``."""

    def __init__(self, envs: Sequence[Any], retry_s: float = 10.0, sleep: Callable[[float], None] = time.sleep,
                 labels: Optional[Sequence[str]] = None):
        self.envs = list(envs)
        self.n = len(self.envs)
        self.retry_s = float(retry_s)
        self._sleep = sleep
        self.labels = list(labels) if labels is not None else [f"env{i}" for i in range(self.n)]
        self.down = [False] * self.n
        self._tp = ThreadPoolExecutor(max_workers=self.n) if self.n > 1 else None

    def _map(self, fn: Callable[[int], Any]) -> List[Any]:
        if self._tp is None:
            return [fn(0)]
        return list(self._tp.map(fn, range(self.n)))

    def reset_all(self) -> List[Tuple[Any, Dict[str, Any]]]:
        """Reset de todos en paralelo -> [(obs, info)]. Si alguno no se recupera lanza ``SimDownError``."""
        def one(i):
            try:
                return reset_with_retry(self.envs[i], self.retry_s, self._sleep), None
            except SimDownError as e:
                return None, str(e)
        out = self._map(one)
        bad = [(i, e) for i, (_, e) in enumerate(out) if e is not None]
        for i, _ in bad:
            self.down[i] = True
        if bad:
            raise SimDownError("; ".join(f"{self.labels[i]}: {e}" for i, e in bad))
        return [r for r, _ in out]

    def step_macro(self, actions: np.ndarray) -> List[MacroResult]:
        """``actions [E, A, D]``: cada entorno ejecuta sus A sub-pasos en paralelo, con autoreset si termina."""
        actions = np.asarray(actions)
        assert actions.shape[0] == self.n, f"actions[0]={actions.shape[0]} != n_envs={self.n}"

        def one(i):
            if self.down[i]:
                return MacroResult(down=True, error="entorno ya caído")
            res = macro_step(self.envs[i], actions[i], self.retry_s, self._sleep)
            if res.down:
                self.down[i] = True
            return res
        return self._map(one)

    def get_sampler_states(self) -> List[Optional[Dict[str, Any]]]:
        return [e.get_sampler_state() if hasattr(e, "get_sampler_state") else None for e in self.envs]

    def set_sampler_states(self, states: Sequence[Optional[Dict[str, Any]]]) -> None:
        for e, s in zip(self.envs, states):
            if s is not None and hasattr(e, "set_sampler_state"):
                e.set_sampler_state(s)

    def close(self) -> None:
        for e in self.envs:
            try:
                if hasattr(e, "close"):
                    e.close()
            except Exception:
                pass
        if self._tp is not None:
            self._tp.shutdown(wait=True)
            self._tp = None


class DomainEnvPool(EnvPool):
    """Un ``GymROS2Env`` por dominio DDS, todos en este proceso (contexto, nodo y executor por dominio)."""

    def __init__(self, domain_ids: Sequence[int], env_config: Dict[str, Any], node_name_prefix: str = "rl_env",
                 spawn_seed: int = 0, retry_s: float = 10.0):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from visuomotor_ros2.gym_ros2_env import GymROS2Env

        self.domain_ids = [int(d) for d in domain_ids]
        self._rclpy = rclpy
        self._ctxs: List[Any] = []
        self._nodes: List[Any] = []
        self._execs: List[Any] = []
        self._threads: List[threading.Thread] = []
        envs = []
        try:
            for k, d in enumerate(self.domain_ids):
                ctx = rclpy.Context()
                rclpy.init(context=ctx, domain_id=d)
                self._ctxs.append(ctx)
                node = rclpy.create_node(f"{node_name_prefix}_d{d}", context=ctx)
                self._nodes.append(node)
                ex = SingleThreadedExecutor(context=ctx)
                ex.add_node(node)
                self._execs.append(ex)
                th = threading.Thread(target=ex.spin, name=f"exec_d{d}", daemon=False)
                th.start()
                self._threads.append(th)
                cfg = dict(env_config)
                cfg["spawn_seed"] = int(spawn_seed) + 1000 * k
                envs.append(GymROS2Env(node=node, config=cfg))
        except Exception:
            self._shutdown_ros()
            raise
        super().__init__(envs, retry_s=retry_s, labels=[f"dominio {d}" for d in self.domain_ids])

    def _shutdown_ros(self) -> None:
        for ex in self._execs:
            try:
                ex.shutdown()
            except Exception:
                pass
        for th in self._threads:
            th.join(timeout=10.0)
        for n in self._nodes:
            try:
                n.destroy_node()
            except Exception:
                pass
        for ctx in self._ctxs:
            try:
                self._rclpy.try_shutdown(context=ctx)
            except Exception:
                pass
        self._execs, self._threads, self._nodes, self._ctxs = [], [], [], []

    def close(self) -> None:
        super().close()
        self._shutdown_ros()


# ----------------------------------------------------------------------------------------------
# Contabilidad de episodios y reanudación
# ----------------------------------------------------------------------------------------------
def new_episode_dict(episode_id: int, itr: int, info: Dict[str, Any]) -> Dict[str, Any]:
    """Estado de un episodio nuevo a partir del info del reset."""
    sp = info.get("spawn_pose") or (None, None, None, None)
    obj = info.get("initial_obj_pos")
    obj = [None, None, None] if obj is None else [float(v) for v in np.asarray(obj).reshape(-1)[:3]]
    return {
        "episode_id": episode_id, "iteration_start": itr, "t0": time.time(),
        "spawn_region": str(info.get("spawn_region", "")),
        "spawn": list(sp), "obj_init": obj, "spawn_rejections": int(info.get("spawn_rejections", 0) or 0),
        "env_steps": 0, "macro_steps": 0, "sparse_return": 0.0, "dense_return": 0.0,
        "min_dist": float("inf"), "max_lift": 0.0, "ever_clamped": 0, "done_flag_max": 0.0,
    }


def accumulate_substep(ep: Dict[str, Any], r: float, info: Dict[str, Any]) -> None:
    """Suma un sub-paso a las estadísticas del episodio."""
    ep["env_steps"] += 1
    ep["sparse_return"] += float(r)
    ep["dense_return"] += float(info.get("r_dense", 0.0) or 0.0)
    if "dist_tcp_obj" in info:
        ep["min_dist"] = min(ep["min_dist"], float(info["dist_tcp_obj"]))
    ep["max_lift"] = max(ep["max_lift"], float(info.get("delta_z_obj", 0.0) or 0.0))
    ep["ever_clamped"] = max(ep["ever_clamped"], int(bool(info.get("is_clamped", False))))
    ep["done_flag_max"] = max(ep["done_flag_max"], float(info.get("done_flag", 0.0) or 0.0))


def pack_sampler_states(states: Sequence[Optional[Dict[str, Any]]]):
    """Un entorno -> el dict de siempre (formato antiguo); varios -> lista."""
    return states[0] if len(states) == 1 else list(states)


def unpack_sampler_states(saved: Any, n_envs: int) -> List[Optional[Dict[str, Any]]]:
    """Inversa de ``pack_sampler_states``: lista de longitud ``n_envs`` (None donde no hay estado guardado)."""
    if saved is None:
        return [None] * n_envs
    lst = list(saved) if isinstance(saved, (list, tuple)) else [saved]
    lst = lst[:n_envs] + [None] * (n_envs - len(lst))
    return lst


# ----------------------------------------------------------------------------------------------
# Rollout vectorizado
# ----------------------------------------------------------------------------------------------
class VectorRollout:
    """
    Rollout [T, E]: obs [E,...] -> encode_obs, critic_value y sample_actions_with_chain en lote -> macro-paso en
    paralelo -> ``buffer.add`` con tensores [E]. Los episodios continúan entre iteraciones.

    Callbacks (los pone el nodo): ``make_episode(env_id, itr, reset_info) -> ep``,
    ``close_episode(env_id, ep, itr, outcome) -> fila``, ``on_substep(env_id, ep, r, value, a_sub, info)``,
    ``on_macro(env_id, ep, n_substeps)``.
    """

    def __init__(self, policy, pool: EnvPool, buffer, gamma_macro: float, device,
                 make_episode: Callable, close_episode: Callable, max_consecutive_sim_timeouts: int = 3,
                 on_substep: Optional[Callable] = None, on_macro: Optional[Callable] = None):
        self.policy, self.pool, self.buffer = policy, pool, buffer
        self.gamma_macro, self.device = float(gamma_macro), device
        self.E = pool.n
        self.make_episode, self.close_episode = make_episode, close_episode
        self.max_timeouts = int(max_consecutive_sim_timeouts)
        self.on_substep, self.on_macro = on_substep, on_macro
        self.obs: List[Any] = [None] * self.E
        self.eps: List[Optional[Dict[str, Any]]] = [None] * self.E
        self.consec_timeouts = [0] * self.E
        self.env_steps = 0
        self.macro_steps = 0

    def start(self, itr: int) -> None:
        for i, (o, info) in enumerate(self.pool.reset_all()):
            self.obs[i] = o
            self.eps[i] = self.make_episode(i, itr, info)

    def _tensors(self, obs_list: Sequence[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
        return {
            k: torch.from_numpy(np.stack([np.asarray(o[k]) for o in obs_list])).float().to(self.device)
            for k in ("observation.state", "observation.image")
        }

    @torch.no_grad()
    def values_of(self, obs_list: Sequence[Dict[str, np.ndarray]]) -> torch.Tensor:
        """V(obs) ``[len(obs_list)]`` en lote."""
        return self.policy.critic_value(self.policy.encode_obs(self._tensors(obs_list))).detach().float().cpu().reshape(-1)

    def current_values(self) -> torch.Tensor:
        return self.values_of(self.obs)

    def collect(self, itr: int, n_steps: int) -> List[Dict[str, Any]]:
        """Junta ``n_steps`` macro-pasos por entorno. Devuelve las filas de los episodios terminados."""
        E = self.E
        self.buffer.reset()
        finished: List[Dict[str, Any]] = []
        self.policy.eval()
        for _ in range(n_steps):
            with torch.no_grad():
                encoded = self.policy.encode_obs(self._tensors(self.obs))
                value = self.policy.critic_value(encoded)
                sample = self.policy.sample_actions_with_chain(encoded, deterministic=False)
            actions = sample["actions"].detach().cpu().numpy()             # [E, A, D]
            results = self.pool.step_macro(actions)
            down = [i for i, r in enumerate(results) if r.down]
            if down:
                raise SimDownError("; ".join(f"{self.pool.labels[i]}: {results[i].error}" for i in down))

            rewards = torch.tensor([r.reward for r in results], dtype=torch.float32)
            term = torch.tensor([float(r.terminated) for r in results])
            trunc_only = torch.tensor([float(r.truncated and not r.terminated) for r in results])
            # Bootstrap de truncación por entorno con V(obs final)
            tr_idx = [i for i, r in enumerate(results) if r.truncated and not r.terminated]
            if tr_idx:
                v_fin = self.values_of([results[i].final_obs for i in tr_idx])
                for j, i in enumerate(tr_idx):
                    rewards[i] += self.gamma_macro * float(v_fin[j])

            vals = value.detach().float().cpu().reshape(-1)
            for i, res in enumerate(results):
                ep = self.eps[i]
                for j, (r, info) in enumerate(res.sub_infos):
                    accumulate_substep(ep, r, info)
                    if self.on_substep is not None:
                        self.on_substep(i, ep, r, float(vals[i]), actions[i][j], info)
                ep["macro_steps"] += 1
                self.env_steps += res.n_substeps
                self.macro_steps += 1
                if self.on_macro is not None:
                    self.on_macro(i, ep, res.n_substeps)

            self.buffer.add(
                features=encoded["features"], state=encoded["state"], chains=sample["chains"],
                logprobs=sample["logprobs"], reward=rewards, value=value, terminated=term, episode_end=trunc_only,
            )

            for i, res in enumerate(results):
                if res.terminated or res.truncated:
                    outcome = str(res.info.get("outcome", "terminated" if res.terminated else "time_limit"))
                    finished.append(self.close_episode(i, self.eps[i], itr, outcome))
                    self.consec_timeouts[i] = self.consec_timeouts[i] + 1 if outcome == "sim_timeout" else 0
                    if self.consec_timeouts[i] >= self.max_timeouts:
                        raise SimDownError(f"{self.pool.labels[i]}: {self.consec_timeouts[i]} episodios seguidos "
                                           "con sim_timeout: el simulador no responde.")
                    self.obs[i] = res.reset_obs
                    self.eps[i] = self.make_episode(i, itr, res.reset_info)
                else:
                    self.obs[i] = res.final_obs
        return finished
