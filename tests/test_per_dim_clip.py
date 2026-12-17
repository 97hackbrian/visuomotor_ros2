"""Pruebas del recorte de x0 por dimensión (DDIMSchedulerPerDimClip y DPPOPolicyAdapter)."""

import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visuomotor_core"))

from visuomotor_core.models.diffusion_policy import DDIMSchedulerPerDimClip, DiffusionPolicy  # noqa: E402
from visuomotor_core.models.dppo_adapter import DPPOConfig, DPPOPolicyAdapter  # noqa: E402

BASE = Path("/ros/visuomotor_core/outputs/train_500_dataV7_fixed")
if not BASE.exists():
    BASE = ROOT / "visuomotor_core/outputs/train_500_dataV7_fixed"
needs_base = pytest.mark.skipif(not (BASE / "model.safetensors").exists(), reason="falta la base DP")

KW = dict(num_train_timesteps=100, beta_start=1e-4, beta_end=0.02, beta_schedule="squaredcos_cap_v2",
          clip_sample=True, prediction_type="epsilon")
D = 9


@pytest.mark.parametrize("eta", [0.0, 0.7])
def test_equivalent_to_scalar_clip(eta):
    r = 1.3
    ref = DDIMScheduler(clip_sample_range=r, **KW)
    sub = DDIMSchedulerPerDimClip(clip_sample_range=1.0, **KW)
    sub.set_clip_range_per_dim([r] * D)
    ref.set_timesteps(10)
    sub.set_timesteps(10)
    g = torch.Generator().manual_seed(1)
    for t in ref.timesteps:
        x = torch.randn(4, 16, D, generator=g) * 2
        out = torch.randn(4, 16, D, generator=g) * 2
        g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
        a = ref.step(out, int(t), x, eta=eta, generator=g1)
        b = sub.step(out, int(t), x, eta=eta, generator=g2)
        assert (a.prev_sample - b.prev_sample).abs().max() <= 1e-6
        assert (a.pred_original_sample - b.pred_original_sample).abs().max() <= 1e-6


def test_none_is_plain_step():
    ref = DDIMScheduler(clip_sample_range=1.0, **KW)
    sub = DDIMSchedulerPerDimClip(clip_sample_range=1.0, **KW)
    sub.set_clip_range_per_dim(None)
    ref.set_timesteps(10)
    sub.set_timesteps(10)
    x, out = torch.randn(2, 16, D) * 3, torch.randn(2, 16, D)
    t = int(ref.timesteps[0])
    assert torch.equal(ref.step(out, t, x).prev_sample, sub.step(out, t, x).prev_sample)


def test_clips_only_selected_dims():
    sch = DDIMSchedulerPerDimClip(**KW)
    sch.set_clip_range_per_dim([1.8, 1.8] + [1.0] * (D - 2))
    sch.set_timesteps(10)
    t = int(sch.timesteps[-1])
    # model_output="sample"-like: con eps=0, x0 = x/sqrt(alpha): se construye x grande en x (dim 0) y z (dim 2)
    x = torch.zeros(1, 2, D)
    x[..., 0] = 5.0
    x[..., 2] = 5.0
    x[..., 1] = 1.5   # entre 1.0 y 1.8 tras dividir por sqrt(alpha) (<1): no debe recortarse a 1.0
    res = sch.step(torch.zeros_like(x), t, x)
    x0 = res.pred_original_sample
    assert torch.allclose(x0[..., 0], torch.tensor(1.8))
    assert torch.allclose(x0[..., 2], torch.tensor(1.0))
    assert (x0[..., 1] > 1.0).all() and (x0[..., 1] <= 1.8).all()


@needs_base
def test_base_policy_keeps_plain_scheduler():
    pol = DiffusionPolicy.from_pretrained(BASE)
    assert type(pol.diffusion.noise_scheduler) is DDIMScheduler
    assert pol.config.clip_sample_range_per_dim is None


@needs_base
def test_adapter_per_dim():
    prev = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(0)
        ad = DPPOPolicyAdapter(BASE, DPPOConfig(clip_sample_range_per_dim=[1.8, 1.8] + [1.0] * 7),
                               critic_type="vit", device="cuda")
        assert ad.clip_sample_range_per_dim == [1.8, 1.8] + [1.0] * 7
        assert isinstance(ad.actor.noise_scheduler, DDIMSchedulerPerDimClip)
        assert isinstance(ad.actor_ft.noise_scheduler, DDIMSchedulerPerDimClip)
        pc = ad.policy_config
        g = torch.Generator().manual_seed(0)
        batch = {
            "observation.image": torch.rand((4, pc.n_obs_steps, 3, 256, 256), generator=g).to(ad.device),
            "observation.state": (torch.randn((4, pc.n_obs_steps, 8), generator=g) * 0.1
                                  + torch.tensor([0.25, 0, 0.4, 1, 0, 0, 0, 0.0])).to(ad.device),
        }
        enc = ad.encode_obs(batch)
        out = ad.sample_actions_with_chain(enc, deterministic=False)
        K = ad.ft_denoising_steps
        ch = out["chains"]
        b = ch.shape[0]
        inds = torch.arange(K, device=ch.device).repeat(b)
        rep = torch.arange(b, device=ch.device).repeat_interleave(K)
        with torch.no_grad():
            new = ad.logprobs_from_chain({k: v[rep] for k, v in enc.items()}, ch[rep, inds], ch[rep, inds + 1], inds)
        assert (new - out["logprobs"][rep, inds]).abs().max() < 1e-5

        # act() con todos los rangos = 1 equivale a act() sin recorte por dimensión
        ad.actor.noise_scheduler.set_clip_range_per_dim([1.0] * D)
        a1 = ad.act(enc, generator=torch.Generator(device=ad.device).manual_seed(3))
        ad.actor.noise_scheduler.set_clip_range_per_dim(None)
        a0 = ad.act(enc, generator=torch.Generator(device=ad.device).manual_seed(3))
        assert torch.equal(a1, a0)
        ad.actor.noise_scheduler.set_clip_range_per_dim([1.8, 1.8] + [1.0] * 7)

        with tempfile.TemporaryDirectory(dir="/tmp") as d:
            ad.export_pretrained(d)
            cfg = json.load(open(Path(d) / "config.json"))
            assert cfg["clip_sample_range_per_dim"] == [1.8, 1.8] + [1.0] * 7
            pol = DiffusionPolicy.from_pretrained(Path(d))
            sch = pol.diffusion.noise_scheduler
            assert isinstance(sch, DDIMSchedulerPerDimClip)
            assert sch.clip_range_per_dim == [1.8, 1.8] + [1.0] * 7
    finally:
        torch.backends.cudnn.allow_tf32 = prev


@needs_base
def test_adapter_exclusive_with_scalar():
    with pytest.raises(ValueError):
        DPPOPolicyAdapter(BASE, DPPOConfig(clip_sample_range=1.5, clip_sample_range_per_dim=[1.0] * D),
                          critic_type="vit", device="cpu")
