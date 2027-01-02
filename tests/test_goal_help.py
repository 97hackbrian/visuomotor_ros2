"""The second help of training: to say, from the picture and the state, where the gripper will close. Only in training, and off unless it is asked for."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
zarr = pytest.importorskip("zarr")
pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visuomotor_core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_recovery import world  # noqa: E402,F401  (two made-up demonstrations)
from visuomotor_core.dataset.zarr_dataset import ZarrDataset  # noqa: E402
from visuomotor_core.models.config import DiffusionConfig  # noqa: E402
from visuomotor_core.models.diffusion_policy import DiffusionPolicy  # noqa: E402
from visuomotor_core.utils.rotations import compose_pose, quat_rotate  # noqa: E402


@pytest.mark.parametrize("recovery", [None, dict(p=1.0, tilt_deg=8, tilt_p=1.0)])
def test_it_points_to_where_the_gripper_closes(world, recovery):  # noqa: F811
    path, _, _ = world
    d = ZarrDataset(str(path), proprio_dropout_prob=0.0, action_representation="relative_ee", recovery=recovery, goal=True)
    st = d.low_dim["episode_0"][0]
    for i in (3, 60, 90, 110):
        x = d[i]
        now, goal = x["observation.state"][-1].numpy().astype(float), x["aux.goal"].numpy().astype(float)
        place = now[:3] + quat_rotate(now[3:7] / np.linalg.norm(now[3:7]), goal[:3])
        assert np.allclose(place, st[95, :3], atol=1e-5)                       # wherever the arm is, the way back to it or not, it is the pose of closing
        for k, e in ((3, [1, 0, 0]), (6, [0, 1, 0])):
            assert np.allclose(quat_rotate(now[3:7] / np.linalg.norm(now[3:7]), goal[k:k + 3]), quat_rotate(st[95, 3:7].astype(float), e), atol=1e-4)
    assert "aux.goal" not in ZarrDataset(str(path), proprio_dropout_prob=0.0)[3]


def small(**kw):
    cfg = DiffusionConfig(input_shapes={"observation.image": [3, 96, 96], "observation.state": [8]}, output_shapes={"action": [9]}, crop_shape=(84, 84), down_dims=(64, 128), **kw)
    stats = {k: {s: torch.full((n, 1, 1) if n == 3 else (n,), v) for s, v in (("mean", 0.0), ("std", 1.0), ("min", -1.0), ("max", 1.0))}
             for k, n in (("observation.image", 3), ("observation.state", 8), ("action", 9))}
    torch.manual_seed(0)
    return DiffusionPolicy(cfg, dataset_stats=stats)


def batch(n=8):
    g = torch.Generator().manual_seed(1)
    b = {"observation.image": torch.rand(n, 2, 3, 96, 96, generator=g), "observation.state": torch.randn(n, 2, 8, generator=g), "action": torch.rand(n, 16, 9, generator=g) * 2 - 1,
         "action_is_pad": torch.zeros(n, 16, dtype=torch.bool)}
    b["aux.goal"] = torch.cat([b["observation.image"][:, -1].mean((2, 3)) * 0.2, torch.tensor([1.0, 0, 0, 0, 1, 0]).expand(n, 6)], 1)
    return b


def test_it_is_learned_reaches_the_vision_and_is_not_used_when_acting():
    p = small(goal_lambda=0.1)
    p.train()
    b, opt = batch(), torch.optim.AdamW(p.parameters(), 1e-3)
    terms = []
    for _ in range(60):
        opt.zero_grad()
        p.forward(dict(b))["loss"].backward()
        terms.append({k: float(v) for k, v in p.diffusion.last_loss_terms.items()})
        opt.step()
    assert terms[-1]["goal"] < 0.3 * terms[0]["goal"] and terms[-1]["goal_mm"] < terms[0]["goal_mm"]
    p.zero_grad()
    z = p.diffusion.rgb_encoder(b["observation.image"][:, -1])
    total, _ = p.diffusion._goal_loss(z, b["observation.state"][:, -1], b["aux.goal"], None)
    total.backward()
    assert sum(float(x.grad.abs().sum()) for x in p.diffusion.rgb_encoder.parameters() if x.grad is not None) > 0
    p.eval()
    obs = {k: b[k] for k in ("observation.image", "observation.state")}
    torch.manual_seed(3)
    a = p.predict_chunk(obs)
    with torch.no_grad():
        for x in p.diffusion.goal_head.parameters():
            x.fill_(float("nan"))
    torch.manual_seed(3)
    assert torch.equal(a, p.predict_chunk(obs))                                # when it acts nobody runs the head


def test_samples_with_nothing_asked_for_do_not_count_and_off_is_as_always():
    p = small(goal_lambda=0.1)
    b = batch()
    z, s = p.diffusion.rgb_encoder(b["observation.image"][:, -1]), b["observation.state"][:, -1]
    some = torch.arange(8) < 4
    other = b["aux.goal"].clone()
    other[4:] += 1.0
    assert torch.allclose(p.diffusion._goal_loss(z, s, b["aux.goal"], some)[0], p.diffusion._goal_loss(z, s, other, some)[0])
    assert float(p.diffusion._goal_loss(z, s, b["aux.goal"], torch.zeros(8, dtype=torch.bool))[0].detach()) == 0.0
    plain = small()
    assert plain.diffusion.goal_head is None and {k for k in p.state_dict() if "goal_head" not in k} == set(plain.state_dict())
    new, left = p.load_state_dict(plain.state_dict(), strict=False)            # what --init_checkpoint does with a model from before
    assert not left and all(k.startswith("diffusion.goal_head.") for k in new)
