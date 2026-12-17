"""Varios entornos DPPO en un proceso (sin ROS ni simulación): entornos falsos, buffer [T, E], autoreset,
bootstrap por entorno, GAE, reanudación del muestreador y unión de CSV de la evaluación en paralelo."""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visuomotor_core"))
sys.path.insert(0, str(ROOT / "visuomotor_ros2"))
sys.path.insert(0, str(ROOT / "tools/sim"))

from visuomotor_core.models.dppo_buffer import PPODiffusionBuffer  # noqa: E402
from visuomotor_ros2.multi_domain_envs import (  # noqa: E402
    EnvPool, SimDownError, VectorRollout, accumulate_substep, macro_step, new_episode_dict, pack_sampler_states,
    reset_with_retry, unpack_sampler_states,
)
from merge_eval_csv import merge_eval_csvs  # noqa: E402

T_OBS, FEAT, SDIM, K, H, D, A = 2, 4, 8, 3, 5, 9, 3


class FakeEnv:
    """Episodio de ``length`` sub-pasos; al final terminated (o truncated si ``truncate``)."""

    def __init__(self, length, truncate=False, delay=0.0, fail_resets=0, tag=0.0):
        self.length, self.truncate, self.delay = length, truncate, delay
        self.fail_resets, self.tag = fail_resets, tag
        self.t, self.n_resets, self.sampler = 0, 0, {"i": 0}

    def _obs(self):
        return {"observation.state": np.full((T_OBS, SDIM), self.tag + self.n_resets, np.float32),
                "observation.image": np.zeros((T_OBS, 3, 4, 4), np.float32)}

    def reset(self):
        if self.fail_resets > 0:
            self.fail_resets -= 1
            raise RuntimeError("reset roto")
        self.t = 0
        self.n_resets += 1
        self.sampler["i"] += 1
        return self._obs(), {"spawn_pose": (0.1 * self.n_resets, 0.0, 0.4, 0.0), "spawn_region": f"r{int(self.tag)}",
                             "initial_obj_pos": np.array([1.0, 2.0, 3.0])}

    def step(self, a):
        time.sleep(self.delay)
        self.t += 1
        end = self.t >= self.length
        info = {"dist_tcp_obj": 1.0 / self.t, "outcome": ("time_limit" if self.truncate else "success") if end else ""}
        r = 1.0 if (end and not self.truncate) else 0.0
        return self._obs(), r, end and not self.truncate, end and self.truncate, info

    def get_sampler_state(self):
        return dict(self.sampler)

    def set_sampler_state(self, s):
        self.sampler = dict(s)


class FakePolicy:
    """Critico constante 0.5; la acción lleva el valor de la obs para comprobar el orden por entorno."""

    def __init__(self, v=0.5):
        self.v = v
        self.calls = 0

    def eval(self):
        pass

    def encode_obs(self, batch):
        s = batch["observation.state"]
        return {"features": s[..., :FEAT].clone(), "state": s.clone()}

    def critic_value(self, enc):
        return torch.full((enc["state"].shape[0],), self.v)

    def sample_actions_with_chain(self, enc, deterministic=False):
        b = enc["state"].shape[0]
        self.calls += 1
        return {"actions": torch.zeros(b, A, D), "chains": torch.zeros(b, K + 1, H, D), "logprobs": torch.zeros(b, K)}


def _build(envs, n_steps, gamma=0.9, retry_s=0.0):
    pool = EnvPool(envs, retry_s=retry_s, sleep=lambda s: None)
    buf = PPODiffusionBuffer(n_steps=n_steps, n_envs=len(envs), n_obs_steps=T_OBS, state_dim=SDIM, feature_dim=FEAT,
                             horizon=H, action_dim=D, ft_denoising_steps=K, gamma_macro=gamma, gae_lambda=1.0,
                             device=torch.device("cpu"), adv_clip_quantiles=None)
    state = {"counter": 0, "rows": [], "macro": [0] * len(envs)}

    def make_ep(i, itr, info):
        state["counter"] += 1
        ep = new_episode_dict(state["counter"], itr, info)
        ep["env_id"] = i
        return ep

    def close_ep(i, ep, itr, outcome):
        row = {"episode_id": ep["episode_id"], "env_id": i, "outcome": outcome, "env_steps": ep["env_steps"],
               "macro_steps": ep["macro_steps"], "region": ep["spawn_region"], "min_dist": ep["min_dist"]}
        state["rows"].append(row)
        return row

    ro = VectorRollout(FakePolicy(), pool, buf, gamma, torch.device("cpu"), make_ep, close_ep,
                       on_macro=lambda i, ep, n: state["macro"].__setitem__(i, state["macro"][i] + 1))
    return ro, pool, buf, state


def test_buffer_shape_autoreset_and_episode_rows():
    # A=3 sub-pasos por macro. env0: episodios de 6 (2 macros exactos); env1: de 4 (corta a mitad del 2.º macro)
    ro, pool, buf, st = _build([FakeEnv(6, tag=10.0), FakeEnv(4, tag=20.0)], n_steps=5)
    ro.start(1)
    fin = ro.collect(1, 5)
    assert buf.ptr == 5 and buf.features.shape[:2] == (5, 2) and buf.rewards.shape == (5, 2)
    # env0 termina en los macros 2 y 4 (episodios de 6 sub-pasos = 2 macros); env1 (4 sub-pasos) en 2, 4 (3+1, 3+1...)
    by_env = {0: [r for r in fin if r["env_id"] == 0], 1: [r for r in fin if r["env_id"] == 1]}
    assert [r["env_steps"] for r in by_env[0]] == [6, 6]
    assert [r["env_steps"] for r in by_env[1]] == [4, 4]
    assert all(r["outcome"] == "success" for r in fin)
    # ids únicos aunque haya episodios abiertos a la vez
    ids = [r["episode_id"] for r in st["rows"]]
    assert len(ids) == len(set(ids))
    # autoreset: la obs siguiente viene de un reset nuevo (n_resets sube) y el episodio nuevo arranca vacío
    assert pool.envs[0].n_resets == 3 and pool.envs[1].n_resets == 3
    assert ro.eps[0]["env_id"] == 0 and ro.eps[1]["env_id"] == 1
    # terminated marcado solo en los macros de fin de cada entorno
    assert buf.terminated[:, 0].tolist() == [0, 1, 0, 1, 0]
    assert buf.terminated[:, 1].tolist() == [0, 1, 0, 1, 0]
    assert st["macro"] == [5, 5]
    # sub-pasos totales: env0 5 macros (3,3,3,3,3 salvo cortes en 6) = 2*6+3 ; env1 = 2*4+1 por los cortes
    assert ro.env_steps == (6 + 6 + 3) + (3 + 1 + 3 + 1 + 3)


def test_truncation_bootstrap_is_per_env():
    ro, pool, buf, st = _build([FakeEnv(3, truncate=True), FakeEnv(100)], n_steps=1, gamma=0.9)
    ro.start(1)
    fin = ro.collect(1, 1)
    # env0 truncó: recompensa = 0 + gamma * V(obs_final) = 0.9 * 0.5 y episode_end=1; env1 sigue
    assert buf.rewards[0, 0].item() == pytest.approx(0.45)
    assert buf.rewards[0, 1].item() == pytest.approx(0.0)
    assert buf.episode_end[0].tolist() == [1.0, 0.0] and buf.terminated[0].tolist() == [0.0, 0.0]
    assert [r["outcome"] for r in fin] == ["time_limit"] and fin[0]["env_id"] == 0


def test_gae_with_different_ends_per_env():
    # env0 termina con éxito (r=1) en su 2.º macro; env1 nunca termina. gamma=0.9, lambda=1, V=0.5
    ro, pool, buf, st = _build([FakeEnv(6), FakeEnv(1000)], n_steps=3, gamma=0.9)
    ro.start(1)
    ro.collect(1, 3)
    buf.compute_gae(ro.current_values())
    # env1 (sin fin, r=0): delta = 0.9*0.5 - 0.5 = -0.05, acumulado con gamma*lambda=0.9
    d = -0.05
    exp = [d + 0.9 * (d + 0.9 * d), d + 0.9 * d, d]
    assert buf.advantages[:, 1].tolist() == pytest.approx(exp, abs=1e-5)
    # env0: macro 1 (t=1) no termina; macro 2 termina con r=1 (corta); macro 3 ya es otro episodio
    a1 = 1.0 - 0.5                      # t=1 (índice 1): r + 0 - V
    a0 = d + 0.9 * a1                   # t=0
    a2 = d                              # t=2: episodio nuevo, solo bootstrap
    assert buf.advantages[:, 0].tolist() == pytest.approx([a0, a1, a2], abs=1e-5)
    assert buf.returns.shape == (3, 2)


def test_results_in_env_order_with_different_latencies_and_parallel():
    envs = [FakeEnv(1000, delay=0.15, tag=1.0), FakeEnv(1000, delay=0.0, tag=2.0), FakeEnv(1000, delay=0.05, tag=3.0)]
    pool = EnvPool(envs, sleep=lambda s: None)
    obs = pool.reset_all()
    assert [float(o["observation.state"][0, 0]) for o, _ in obs] == [2.0, 3.0, 4.0]
    t0 = time.time()
    res = pool.step_macro(np.zeros((3, 2, D)))
    assert time.time() - t0 < 2 * 0.15 + 0.2 + 0.1    # en paralelo: ~0.3 s (2 sub-pasos), no la suma
    assert [r.n_substeps for r in res] == [2, 2, 2]
    assert [float(r.final_obs["observation.state"][0, 0]) for r in res] == [2.0, 3.0, 4.0]
    pool.close()


def test_macro_step_cuts_and_returns_reset():
    env = FakeEnv(2)
    env.reset()
    res = macro_step(env, np.zeros((3, D)), sleep=lambda s: None)
    assert res.n_substeps == 2 and res.terminated and not res.truncated and len(res.sub_infos) == 2
    assert res.reward == 1.0 and res.reset_obs is not None and env.t == 0
    assert res.info["outcome"] == "success"


def test_reset_retry_and_down():
    sleeps = []
    env = FakeEnv(5, fail_resets=1)
    obs, info = reset_with_retry(env, 7.0, sleeps.append)
    assert sleeps == [7.0] and obs is not None
    with pytest.raises(SimDownError):
        reset_with_retry(FakeEnv(5, fail_resets=2), 0.0, lambda s: None)
    # el autoreset caído marca el entorno y step_macro lo devuelve como down sin volver a pisarlo
    bad = FakeEnv(1, fail_resets=2)
    bad.reset = lambda: (_ for _ in ()).throw(RuntimeError("x"))
    pool = EnvPool([FakeEnv(5), bad], sleep=lambda s: None)
    res = pool.step_macro(np.zeros((2, 1, D)))
    assert not res[0].down and res[1].down and pool.down == [False, True]
    assert pool.step_macro(np.zeros((2, 1, D)))[1].error == "entorno ya caído"


def test_collect_raises_sim_down():
    bad = FakeEnv(1)
    ro, pool, buf, st = _build([FakeEnv(50), bad], n_steps=2)
    ro.start(1)
    bad.reset = lambda: (_ for _ in ()).throw(RuntimeError("sim muerta"))
    with pytest.raises(SimDownError):
        ro.collect(1, 2)


def test_consecutive_sim_timeouts_per_env():
    class TimeoutEnv(FakeEnv):
        def step(self, a):
            o, r, te, tr, info = super().step(a)
            info["outcome"] = "sim_timeout" if (te or tr) else ""
            return o, r, te, tr, info
    ro, pool, buf, st = _build([TimeoutEnv(1, truncate=True), FakeEnv(1000)], n_steps=5)
    ro.max_timeouts = 3
    ro.start(1)
    with pytest.raises(SimDownError):
        ro.collect(1, 5)


def test_accumulate_and_new_episode():
    ep = new_episode_dict(7, 3, {"spawn_pose": (1, 2, 3, 4), "spawn_region": "ring", "initial_obj_pos": [0.1, 0.2, 0.3]})
    accumulate_substep(ep, 0.0, {"dist_tcp_obj": 0.2, "delta_z_obj": 0.01})
    accumulate_substep(ep, 1.0, {"dist_tcp_obj": 0.1, "is_clamped": True, "done_flag": 0.7, "r_dense": 2.0})
    assert ep["env_steps"] == 2 and ep["sparse_return"] == 1.0 and ep["dense_return"] == 2.0
    assert ep["min_dist"] == 0.1 and ep["ever_clamped"] == 1 and ep["done_flag_max"] == 0.7
    assert ep["spawn"] == [1, 2, 3, 4] and ep["episode_id"] == 7


def test_sampler_state_roundtrip_and_compat():
    envs = [FakeEnv(5), FakeEnv(5), FakeEnv(5)]
    pool = EnvPool(envs, sleep=lambda s: None)
    for i, e in enumerate(envs):
        e.sampler = {"i": 10 * i}
    saved = pack_sampler_states(pool.get_sampler_states())
    assert isinstance(saved, list) and len(saved) == 3
    pool2 = EnvPool([FakeEnv(5), FakeEnv(5), FakeEnv(5)], sleep=lambda s: None)
    pool2.set_sampler_states(unpack_sampler_states(saved, 3))
    assert [e.sampler["i"] for e in pool2.envs] == [0, 10, 20]
    # formato de 1 entorno: dict; se aplica al entorno 0 de una corrida con más entornos
    one = pack_sampler_states([{"i": 4}])
    assert one == {"i": 4}
    assert unpack_sampler_states(one, 1) == [{"i": 4}]
    assert unpack_sampler_states(one, 3) == [{"i": 4}, None, None]
    # lista más corta o más larga que n_envs
    assert unpack_sampler_states([{"i": 1}, {"i": 2}], 3)[2] is None
    assert unpack_sampler_states([{"i": 1}, {"i": 2}, {"i": 3}], 2) == [{"i": 1}, {"i": 2}]
    assert unpack_sampler_states(None, 2) == [None, None]


def _write_csv(path, rows, header=("model_id", "pose_set", "pose_id", "seed", "success")):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_merge_eval_csvs(tmp_path):
    a, b, out = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "m.csv"
    _write_csv(a, [("base", "test", "p0", 0, 1), ("base", "test", "p1", 0, 0)])
    _write_csv(b, [("base", "test", "p2", 0, 1), ("base", "test", "p1", 0, 0)])    # p1 repetida e idéntica
    n, dups = merge_eval_csvs([a, b], out)
    rows = list(csv.DictReader(open(out)))
    assert (n, dups) == (3, 1) and [r["pose_id"] for r in rows] == ["p0", "p1", "p2"]
    # contenido distinto con la misma clave: falla y no escribe
    c, out2 = tmp_path / "c.csv", tmp_path / "m2.csv"
    _write_csv(c, [("base", "test", "p0", 0, 0)])
    with pytest.raises(ValueError):
        merge_eval_csvs([a, c], out2)
    assert not out2.exists()
    # encabezado distinto: se unen las columnas (las que faltan quedan vacías)
    d = tmp_path / "d.csv"
    _write_csv(d, [("base", "test", "p9", 0)], header=("model_id", "pose_set", "pose_id", "seed"))
    assert merge_eval_csvs([a, d], out2)[0] == 3
    assert [r.get("success") for r in csv.DictReader(open(out2))][-1] == ""
    # seed 0 y 0.0 son la misma clave, pero la fila difiere: conflicto
    e = tmp_path / "e.csv"
    _write_csv(e, [("base", "test", "p0", "0.0", 1)])
    with pytest.raises(ValueError):
        merge_eval_csvs([a, e], tmp_path / "m3.csv")
