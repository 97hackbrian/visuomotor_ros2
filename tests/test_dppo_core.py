"""Pruebas del núcleo DPPO (adapter y buffer) con la base real en solo lectura."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visuomotor_core"))

from visuomotor_core.models.diffusion_policy import DiffusionPolicy  # noqa: E402
from visuomotor_core.models.dppo_adapter import DPPOConfig, DPPOPolicyAdapter  # noqa: E402
from visuomotor_core.models.dppo_buffer import PPODiffusionBuffer  # noqa: E402

BASE = Path("/ros/visuomotor_core/outputs/train_500_dataV7_fixed")
if not BASE.exists():
    BASE = ROOT / "visuomotor_core/outputs/train_500_dataV7_fixed"
pytestmark = pytest.mark.skipif(not (BASE / "model.safetensors").exists(), reason="falta la base DP")


@pytest.fixture(scope="module")
def dppo():
    torch.manual_seed(0)
    prev = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False   # como el nodo: el recálculo del log-prob debe coincidir con el muestreo
    yield DPPOPolicyAdapter(BASE, DPPOConfig(), critic_type="vit", device="cuda")
    torch.backends.cudnn.allow_tf32 = prev


def _batch(dppo, b=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    pc = dppo.policy_config
    return {
        "observation.image": torch.rand((b, pc.n_obs_steps, 3, 256, 256), generator=g).to(dppo.device),
        "observation.state": (torch.randn((b, pc.n_obs_steps, 8), generator=g) * 0.1
                              + torch.tensor([0.25, 0, 0.4, 1, 0, 0, 0, 0.0])).to(dppo.device),
    }


def _chain_batch(out, k_total):
    """Aplana (muestra, paso k) como lo hace el buffer."""
    ch = out["chains"]
    b = ch.shape[0]
    inds = torch.arange(k_total, device=ch.device).repeat(b)
    rep = torch.arange(b, device=ch.device).repeat_interleave(k_total)
    return rep, inds, ch[rep, inds], ch[rep, inds + 1]


def test_train_keeps_everything_eval(dppo):
    dppo.train()
    assert not any(m.training for m in dppo.modules())
    dppo.train(True)
    assert not any(m.training for m in dppo.modules())


def test_encode_obs_deterministic(dppo):
    batch = _batch(dppo)
    a, b = dppo.encode_obs(batch), dppo.encode_obs(batch)
    assert torch.equal(a["features"], b["features"]) and torch.equal(a["state"], b["state"])


def test_logprob_roundtrip(dppo):
    enc = dppo.encode_obs(_batch(dppo, 5))
    out = dppo.sample_actions_with_chain(enc, deterministic=False)
    K = dppo.ft_denoising_steps
    assert out["logprobs"].shape == (5, K) and out["chains"].shape[:2] == (5, K + 1)
    rep, inds, prev, nxt = _chain_batch(out, K)
    enc_rep = {k: v[rep] for k, v in enc.items()}
    with torch.no_grad():
        new = dppo.logprobs_from_chain(enc_rep, prev, nxt, inds)
    old = out["logprobs"][rep, inds]
    assert (new - old).abs().max() < 1e-5


def test_loss_permutation_and_shapes(dppo):
    enc = dppo.encode_obs(_batch(dppo, 6))
    out = dppo.sample_actions_with_chain(enc)
    K = dppo.ft_denoising_steps
    rep, inds, prev, nxt = _chain_batch(out, K)
    n = rep.shape[0]
    g = torch.Generator().manual_seed(1)
    kw = dict(chains_prev=prev, chains_next=nxt, denoising_inds=inds,
              returns=torch.randn(n, generator=g).to(prev.device), old_values=torch.randn(n, generator=g).to(prev.device),
              advantages=torch.randn(n, generator=g).to(prev.device),
              old_logprobs=out["logprobs"][rep, inds] + 0.01 * torch.randn(n, generator=g).to(prev.device))
    enc_rep = {k: v[rep] for k, v in enc.items()}
    with torch.no_grad():
        l1 = dppo.compute_dppo_loss(enc_rep, **kw)
        perm = torch.randperm(n, generator=g).to(prev.device)
        kw2 = {k: v[perm] for k, v in kw.items()}
        l2 = dppo.compute_dppo_loss({k: v[perm] for k, v in enc_rep.items()}, **kw2)
    for k in ("policy_loss", "critic_loss", "approx_kl"):
        assert l1[k].dim() == 0
        assert torch.allclose(l1[k], l2[k], atol=1e-5), k
    assert set(l1) >= {"total_loss", "policy_loss", "critic_loss", "bc_loss", "approx_kl", "clipfrac", "ratio_mean", "ratio_max"}


def test_deterministic_matches_diffusion_policy(dppo):
    batch = _batch(dppo, 3)
    enc = dppo.encode_obs(batch)
    g1 = torch.Generator(device=dppo.device).manual_seed(7)
    g2 = torch.Generator(device=dppo.device).manual_seed(7)
    with torch.no_grad():
        mine = dppo.sample_actions_with_chain(enc, deterministic=True, generator=g1)["actions_full"]
        base = dppo.base_policy
        nb = base.normalize_inputs(dict(batch))
        cond = dppo.actor.build_global_cond(enc["features"], enc["state"])
        ref = dppo.actor.conditional_sample(3, global_cond=cond, generator=g2)
        ref = base.unnormalize_outputs({"action": ref})["action"]
    assert nb is not None
    assert torch.allclose(mine, ref, atol=1e-4, rtol=1e-4), (mine - ref).abs().max()


def test_export_roundtrip(dppo, tmp_path):
    with torch.no_grad():  # perturbar para que la U-Net ajustada difiera de la base
        for p in dppo.actor_ft.unet.parameters():
            p.add_(1e-3 * torch.randn_like(p))
    dppo.export_pretrained(tmp_path / "exp")
    pol = DiffusionPolicy.from_pretrained(tmp_path / "exp")
    sd = pol.diffusion.unet.state_dict()
    for k, v in dppo.actor_ft.unet.state_dict().items():
        assert torch.allclose(sd[k].cpu(), v.cpu(), atol=1e-7), k


def test_optimizer_step_changes_unet_and_kl(dppo):
    enc = dppo.encode_obs(_batch(dppo, 4))
    out = dppo.sample_actions_with_chain(enc)
    K = dppo.ft_denoising_steps
    rep, inds, prev, nxt = _chain_batch(out, K)
    n = rep.shape[0]
    enc_rep = {k: v[rep] for k, v in enc.items()}
    kw = dict(chains_prev=prev, chains_next=nxt, denoising_inds=inds,
              returns=torch.zeros(n, device=prev.device), old_values=torch.zeros(n, device=prev.device),
              advantages=torch.randn(n, device=prev.device), old_logprobs=out["logprobs"][rep, inds])
    params = [p for p in dppo.actor_ft.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=1e-2)
    before = [p.detach().clone() for p in dppo.actor_ft.unet.parameters()]
    loss = dppo.compute_dppo_loss(enc_rep, **kw)
    assert loss["approx_kl"].abs() < 1e-5
    opt.zero_grad()
    loss["total_loss"].backward()
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, dppo.actor_ft.unet.parameters()))
    with torch.no_grad():
        after = dppo.compute_dppo_loss(enc_rep, **kw)
    assert after["approx_kl"] > 0


def test_gae_by_hand():
    # 4 pasos, 1 entorno: paso 1 terminal, paso 3 truncado (bootstrap ya sumado en la recompensa)
    g, lam = 0.9, 0.5
    buf = PPODiffusionBuffer(4, 1, 2, 8, 4, 16, 9, 3, gamma_macro=g, gae_lambda=lam, device=torch.device("cpu"),
                             adv_clip_quantiles=None)
    rewards = [1.0, 2.0, 0.5, 3.0]
    values = [0.5, 1.0, 2.0, 1.5]
    term = [0, 1, 0, 0]
    ends = [0, 0, 0, 1]
    for r, v, t, e in zip(rewards, values, term, ends):
        buf.add(torch.zeros(1, 2, 4), torch.zeros(1, 2, 8), torch.zeros(1, 4, 16, 9), torch.zeros(1, 3),
                torch.tensor([r]), torch.tensor([v]), torch.tensor([float(t)]), torch.tensor([float(e)]))
    buf.compute_gae(torch.tensor([9.9]))   # last_value no debe influir: el último paso es fin de episodio
    d3 = 3.0 - 1.5
    a3 = d3
    d2 = 0.5 + g * 1.5 - 2.0
    a2 = d2 + g * lam * a3
    d1 = 2.0 - 1.0
    a1 = d1
    d0 = 1.0 + g * 1.0 - 0.5
    a0 = d0 + g * lam * a1
    expect = torch.tensor([a0, a1, a2, a3])
    assert torch.allclose(buf.advantages[:, 0], expect, atol=1e-6)
    assert torch.allclose(buf.returns[:, 0], expect + torch.tensor(values), atol=1e-6)
    # fin de rollout sin terminal: usa last_value
    buf2 = PPODiffusionBuffer(1, 1, 2, 8, 4, 16, 9, 3, g, lam, torch.device("cpu"))
    buf2.add(torch.zeros(1, 2, 4), torch.zeros(1, 2, 8), torch.zeros(1, 4, 16, 9), torch.zeros(1, 3),
             torch.tensor([1.0]), torch.tensor([0.5]), torch.tensor([0.0]), torch.tensor([0.0]))
    buf2.compute_gae(torch.tensor([2.0]))
    assert abs(float(buf2.advantages[0, 0]) - (1.0 + g * 2.0 - 0.5)) < 1e-6
    batch = next(iter(buf.get_sampler(batch_size=5, update_epochs=1)))
    assert batch["advantages"].shape == batch["old_logprobs"].shape == batch["denoising_inds"].shape


def test_act_matches_deterministic_and_checks_device(dppo):
    enc = dppo.encode_obs(_batch(dppo, 2))
    g1 = torch.Generator(device=dppo.device).manual_seed(3)
    g2 = torch.Generator(device=dppo.device).manual_seed(3)
    a = dppo.act(enc, g1)
    b = dppo.sample_actions_with_chain(enc, deterministic=True, generator=g2)["actions"]
    assert torch.equal(a, b) and a.shape == (2, dppo.cfg.act_steps, dppo.action_dim)
    with pytest.raises(AssertionError):
        dppo.act(enc, torch.Generator(device="cpu").manual_seed(0))


def _x0_outside_fraction(d, enc, generator):
    """Trayectoria determinista con la U-Net base y fracción de x0 predichos fuera de ±1 por paso (por muestra)."""
    cond = d.actor.build_global_cond(enc["features"], enc["state"])
    b = cond.shape[0]
    x = torch.randn((b, d.horizon, d.action_dim), device=cond.device, generator=generator)
    ac = d.actor.noise_scheduler.alphas_cumprod.to(cond.device)
    per_step, per_sample_max = [], torch.zeros(b, device=cond.device)
    with torch.no_grad():
        for t in d.timesteps:
            t_val = int(t)
            out = d.actor.unet(x, torch.full((b,), t_val, dtype=torch.long, device=cond.device), global_cond=cond)
            a = ac[t_val]
            x0 = (x - (1 - a).sqrt() * out) / a.sqrt()
            per_step.append((x0.abs() > 1.0).float().mean().item())
            per_sample_max = torch.maximum(per_sample_max, x0.abs().flatten(1).max(1).values)
            x = d._ddim_mean(out, t_val, x)
    return per_step, per_sample_max


def test_clip_sample_range(dppo, tmp_path, capsys):
    base = dppo.actor.noise_scheduler.config.clip_sample_range
    assert base == 1.0 and dppo.clip_sample_range == 1.0
    d0 = DPPOPolicyAdapter(BASE, DPPOConfig(), device="cuda")   # sin tocar el rango (fixture ya perturbada)
    d1 = DPPOPolicyAdapter(BASE, DPPOConfig(clip_sample_range=1.0), device="cuda")
    d3 = DPPOPolicyAdapter(BASE, DPPOConfig(clip_sample_range=3.0), device="cuda")
    assert d3.actor.noise_scheduler.config.clip_sample_range == 3.0
    assert d3.actor_ft.noise_scheduler.config.clip_sample_range == 3.0
    batch = _batch(dppo, 8, seed=5)
    enc = dppo.encode_obs(batch)
    gen = lambda: torch.Generator(device=dppo.device).manual_seed(11)
    with torch.no_grad():
        a_def = d0.sample_actions_with_chain(enc, deterministic=True, generator=gen())["actions_full"]
        a_1 = d1.sample_actions_with_chain(enc, deterministic=True, generator=gen())["actions_full"]
        a_3 = d3.sample_actions_with_chain(enc, deterministic=True, generator=gen())["actions_full"]
    assert torch.equal(a_def, a_1)                      # con 1.0 todo queda idéntico
    per_step, smax = _x0_outside_fraction(d3, enc, gen())
    inside = smax <= 1.0                                 # muestras donde el recorte de ±1 nunca estuvo activo
    print(f"x0 fuera de ±1 por paso de denoising: {[round(v, 4) for v in per_step]}; "
          f"muestras sin recorte activo: {int(inside.sum())}/{len(inside)}")
    if inside.any():
        assert torch.allclose(a_3[inside], a_1[inside], atol=1e-5)
    # el rango exportado queda en el config.json
    d3.export_pretrained(tmp_path / "exp3")
    import json
    assert json.load(open(tmp_path / "exp3" / "config.json"))["clip_sample_range"] == 3.0
    assert DiffusionPolicy.from_pretrained(tmp_path / "exp3").diffusion.noise_scheduler.config.clip_sample_range == 3.0
    del d0, d1, d3
