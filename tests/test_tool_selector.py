"""The tool selector: an input of its own that says which tool to go to (config.selector_tools). Small made-up networks; the exact regression of the models without it is in test_state_conditioning_aux.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
zarr = pytest.importorskip("zarr")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visuomotor_core"))
from visuomotor_core.dataset.zarr_dataset import ZarrDataset  # noqa: E402
from visuomotor_core.models.config import DiffusionConfig  # noqa: E402
from visuomotor_core.models.diffusion_policy import SELECTOR_KEY, DiffusionPolicy  # noqa: E402
from visuomotor_core.training.evaluation import evaluate_choice, shared_scenes  # noqa: E402

TOOLS = ["blue", "green", "red"]
IMG = 64


def config(**kw):
    return DiffusionConfig(**{**dict(input_shapes={"observation.image": [3, IMG, IMG], "observation.state": [8]}, output_shapes={"action": [9]}, crop_shape=(56, 56), down_dims=(16, 32, 64), n_groups=8,
                                     diffusion_step_embed_dim=16, num_inference_steps=4, horizon=16, n_action_steps=3, selector_tools=list(TOOLS)), **kw})


def stats():
    one = lambda n: {"mean": torch.zeros(n), "std": torch.ones(n), "min": -torch.ones(n), "max": torch.ones(n)}  # noqa: E731
    return {"observation.image": {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.5)}, "observation.state": one(8), "action": one(9)}


def batch(b=4, tool=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = {"observation.image": torch.rand(b, 2, 3, IMG, IMG, generator=g), "observation.state": torch.randn(b, 2, 8, generator=g), "action": torch.rand(b, 16, 9, generator=g) * 2 - 1,
         "action_is_pad": torch.zeros(b, 16, dtype=torch.bool), SELECTOR_KEY: torch.zeros(b, 3)}
    if tool is not None:
        x[SELECTOR_KEY][:, tool] = 1.0
    return x


def loud(p):
    """Weights at random in the selector, which starts at zero."""
    for film in p.diffusion.rgb_encoder.selector_film or []:
        torch.nn.init.normal_(film.weight, std=0.3)
    return p


def test_without_tools_nothing_changes():
    torch.manual_seed(0)
    old = DiffusionPolicy(config(selector_tools=[]), stats())
    assert not [k for k in old.state_dict() if "selector" in k] and old.diffusion.selector_dim == 0
    names = ("b", "d")
    sizes = {n: DiffusionPolicy(config(selector_in_vision=n == "d"), stats()).diffusion.global_cond_dim - old.diffusion.global_cond_dim for n in names}
    assert sizes == {"b": 3, "d": 3}                                            # once, not once per frame


@pytest.mark.parametrize("in_vision", [True, False])
def test_where_it_acts(in_vision):
    p = DiffusionPolicy(config(selector_in_vision=in_vision), stats()).eval()
    enc, x = p.diffusion.rgb_encoder, batch()["observation.image"].flatten(0, 1)
    sel = [p.selector_for(t, len(x)) for t in (None, "green", "red")]
    plain = torch.flatten(enc.pool(enc.backbone(torch.nn.functional.pad(x, (-4,) * 4))), 1)
    plain = enc.relu(enc.out(plain))
    with torch.no_grad():
        assert all(torch.equal(enc(x, selector=s), plain) for s in sel)         # before training it changes nothing in the vision
        loud(p)
        seen = [enc(x, selector=s) for s in sel]
    assert torch.equal(seen[0], plain)                                          # and empty, never
    assert (seen[1] - seen[2]).abs().max() > 1e-3 if in_vision else torch.equal(seen[1], seen[2])
    with torch.no_grad():
        a = []
        for t in (1, 2):
            torch.manual_seed(0)
            a.append(p.predict_chunk({k: v for k, v in batch(tool=t).items() if k.startswith("observation")}))
    assert (a[0] - a[1]).abs().max() > 1e-4                                     # the action network listens to it in both


def test_each_sample_keeps_its_own():
    """A batch with a different tool in each sample gives what each one gives alone: the two frames of a sample share its selector."""
    p = loud(DiffusionPolicy(config(), stats())).eval()
    enc, x = p.diffusion.rgb_encoder, batch(b=3)
    sel = torch.eye(3)
    with torch.no_grad():
        together = enc(x["observation.image"].flatten(0, 1), selector=p.diffusion._per_frame(sel, 2)).reshape(3, 2, -1)
        alone = torch.stack([enc(x["observation.image"][i], selector=sel[[i, i]]) for i in range(3)])
    assert torch.allclose(together, alone, atol=1e-5)


def test_it_is_never_left_out_in_silence():
    p = DiffusionPolicy(config(), stats()).eval()
    x = {k: v for k, v in batch().items() if k.startswith("observation")}
    with pytest.raises(KeyError, match="which tool"):
        p.predict_chunk({k: v for k, v in x.items() if k != SELECTOR_KEY})
    with pytest.raises(ValueError, match=r"\[B, 3\]"):
        p.predict_chunk({**x, SELECTOR_KEY: torch.zeros(4, 5)})
    with pytest.raises(ValueError):
        p.selector_for("hammer")
    with pytest.raises(ValueError, match="repeated"):
        config(selector_tools=["a", "a"])


def test_queue_uses_the_tool_of_the_moment():
    """select_action, which is what the robot runs: a new order counts from the next chunk on."""
    p = loud(DiffusionPolicy(config(), stats())).eval()
    one = {k: v[:1, 0] if k != SELECTOR_KEY else v[:1] for k, v in batch().items() if k.startswith("observation")}

    def first(tool, steps=1):
        p.reset()
        torch.manual_seed(0)
        return [p.select_action({**one, SELECTOR_KEY: p.selector_for(tool)}) for _ in range(steps)][-1]
    assert torch.equal(first("red"), first("red")) and (first("red") - first("blue")).abs().max() > 1e-4


def test_dropout_only_in_training_and_out_of_the_3d_help():
    """In training part of the samples arrive without an order. Those do not count for the 3D help, and the rest of the network sees zeros."""
    p = loud(DiffusionPolicy(config(aux_geometry=True, aux_points=24, aux_fg_points=12, aux_min_valid_points=4, selector_dropout_p=0.5), stats()))
    b, seen = 256, []
    x = batch(b)
    for k, n in (("points", 24), ("fg_points", 12)):
        uv = {"points": "points_uv", "fg_points": "fg_uv"}[k]
        x.update({f"aux.{k}": torch.rand(b, 2, n, 3), f"aux.{uv}": torch.full((b, 2, n, 2), 30), f"aux.{uv.replace('uv', 'valid')}": torch.ones(b, 2, n, dtype=torch.bool)})
    cond = p.diffusion.build_global_cond
    p.diffusion.build_global_cond = lambda *a: seen.append(a[4]) or cond(*a)
    with torch.no_grad():
        p.train()
        terms = p(x)["loss_terms"]
        share = float(seen[-1].sum(1).mean())
        assert 0.35 < share < 0.65 and abs(float(terms["aux_frac_full"]) - share) < 1e-6 and abs(float(terms["aux_frac_fg"]) - share) < 1e-6
        p.eval()
        assert float(p(x)["loss_terms"]["aux_frac_full"]) == 1.0 and torch.equal(seen[-1], x[SELECTOR_KEY])


def test_save_and_load(tmp_path):
    p = loud(DiffusionPolicy(config(), stats())).eval()
    p.save_pretrained(tmp_path)
    q = DiffusionPolicy.from_pretrained(tmp_path).eval()
    x = {k: v for k, v in batch(tool=2).items() if k.startswith("observation")}
    assert q.config.selector_tools == TOOLS and json.loads((tmp_path / "config.json").read_text())["selector_tools"] == TOOLS
    out = []
    for m in (p, q):
        torch.manual_seed(0)
        out.append(m.predict_chunk(x))
    assert torch.equal(*out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("in_vision", [True, False])
def test_captured_graph_is_the_same_and_changes_tool(in_vision):
    """The captured graph of the Jetson: same numbers as the normal run, and the tool changes without capturing again."""
    p = loud(DiffusionPolicy(config(selector_in_vision=in_vision), stats())).cuda().eval()
    def run(tool):
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        return p.predict_chunk({k: v[:1].cuda() for k, v in batch(tool=tool).items() if k.startswith("observation")})
    plain = [run(t) for t in (0, 1, None)]
    assert p.enable_cuda_graph(1)
    graph = p.diffusion._cuda_graph["graph"]
    fast = [run(t) for t in (0, 1, None)]
    assert p.diffusion._cuda_graph["graph"] is graph
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(plain, fast)) and (fast[0] - fast[1]).abs().max() > 1e-4


# ----------------------------------------------------------------------------------------------------------- a made-up world: two squares on a table, and the arm goes to the one that is asked for
COLOR = {"blue": (40, 60, 230), "green": (40, 200, 60), "red": (230, 50, 40)}


def made_up(path, scenes=60, seed=0, size=IMG):
    """Scenes with two coloured squares, each one recorded twice: the hand, which the picture does not show, stays still for a while at the centre and then goes in a straight line to the square of the
    colour that is asked for. As in the real demonstrations, once it moves its own movement gives the destination away: only at rest is the selector really needed."""
    rng, root, k = np.random.default_rng(seed), zarr.open_group(str(path), mode="w"), 0
    root.attrs["tools"] = TOOLS
    for s in range(scenes):
        pair = list(rng.choice(TOOLS, 2, replace=False))
        side = rng.permutation([-1, 1])
        spot = {t: np.array([side[i] * rng.uniform(0.45, 0.75), rng.uniform(-0.7, 0.7)]) for i, t in enumerate(pair)}
        img = np.full((size, size, 3), 220, np.uint8)
        for t, (x, y) in spot.items():
            u, v = int((x + 1) * size / 2), int((y + 1) * size / 2)
            r = size // 12
            img[max(v - r, 0):v + r, max(u - r, 0):u + r] = COLOR[t]
        for t in pair:
            n = 28
            st = np.zeros((n, 8), np.float32)
            st[10:, :2] = np.linspace(0, 1, 18)[:, None] * spot[t]
            st[:, 6] = 1.0
            g = root.create_group(f"episode_{k}")
            g.create_dataset("image", data=np.repeat(img[None], n, 0), chunks=(1, size, size, 3))
            g.create_dataset("state", data=st, chunks=(1, 8))
            g.create_dataset("action", data=np.c_[st, np.zeros(n, np.float32)], chunks=(1, 9))
            g.attrs.update(tool=t, tools_on_table="all", seed=int(s), selector=[float(c == t) for c in TOOLS])
            k += 1
    return path


def test_dataset_gives_the_tool_of_each_episode(tmp_path):
    root = made_up(tmp_path / "w.zarr", scenes=3)
    ds, off = ZarrDataset(str(root), image_size=IMG, proprio_dropout_prob=0.0, selector_tools=TOOLS), ZarrDataset(str(root), image_size=IMG, proprio_dropout_prob=0.0)
    g = zarr.open_group(str(root), mode="r")
    for i in (0, 30, 100, len(ds) - 1):
        ep, t = ds.frames[i]
        assert ds[i][SELECTOR_KEY].tolist() == g[ep].attrs["selector"] and SELECTOR_KEY not in off[i]
        assert np.array_equal(ds[i]["observation.state"].numpy(), g[ep]["state"][t - 1:t + 1]) and torch.equal(ds[i]["action"], off[i]["action"])      # states and actions kept in memory are those of the disk
    assert ZarrDataset(str(root), image_size=IMG, low_dim=ds.low_dim).low_dim["episode_0"][0] is ds.low_dim["episode_0"][0]
    with pytest.raises(ValueError, match="asks for"):
        ZarrDataset(str(root), image_size=IMG, selector_tools=["blue", "green"])
    assert len(shared_scenes(g, [f"episode_{i}" for i in range(6)])) == 3 and shared_scenes(g, ["episode_0", "episode_3"]) == []


def test_moments_of_decision(tmp_path):
    """The windows with the hand still and several tools on the table: the ones that --decision_weight repeats."""
    root = zarr.open_group(str(made_up(tmp_path / "w.zarr", scenes=3)), mode="a")
    root["episode_5"].attrs["tools_on_table"] = "one"                          # alone on the table, the picture is enough
    ds = ZarrDataset(str(tmp_path / "w.zarr"), image_size=IMG, proprio_dropout_prob=0.0, selector_tools=TOOLS)
    at_rest = ds.decision_windows()
    assert [f for f, m in zip(ds.frames, at_rest) if m] == [(f"episode_{e}", k) for e in range(5) for k in range(1, 11)]


class Fake:
    """A policy that goes where it is told, or always to the first tool of the scene, to test the measure itself."""

    def __init__(self, ds, obeys):
        self.config, self.obeys, self.training = config(), obeys, False
        self.ends = {}
        for a, b in shared_scenes(ds.root, [n for n, _ in ds.episodes]):
            img = ds.root[a]["image"][0].tobytes()
            self.ends[img] = {ds.root[e].attrs["tool"]: ds.low_dim[e][0][-1, :3] for e in (a, b)}

    def eval(self):
        return self

    def predict_chunk(self, obs):
        out = []
        for im, st, s in zip(obs["observation.image"], obs["observation.state"], obs[SELECTOR_KEY]):
            ends = self.ends[(im[-1].permute(1, 2, 0) * 255).round().to(torch.uint8).numpy().tobytes()]
            first = sorted(ends)[0]
            to = ends[TOOLS[int(s.argmax())] if self.obeys and s.sum() else first]
            out.append(st[-1, :3] + 0.2 * (torch.tensor(to) - st[-1, :3]))
        return torch.stack(out)[:, None].repeat(1, 15, 1)


def test_the_measure_of_obeying(tmp_path):
    ds = ZarrDataset(str(made_up(tmp_path / "w.zarr", scenes=8)), image_size=IMG, proprio_dropout_prob=0.0, action_representation="absolute", selector_tools=TOOLS)
    good, deaf = (evaluate_choice(Fake(ds, o), ds, torch.device("cpu"), every=3) for o in (True, False))
    assert good["choice_own"] == good["choice_other"] == good["choice_change"] == 1.0 and abs(good["choice_empty"] - 0.5) < 1e-6
    assert abs(deaf["choice_own"] - 0.5) < 1e-6 and abs(deaf["choice_other"] - 0.5) < 1e-6 and deaf["choice_windows"] == good["choice_windows"] > 30


def learn(train, cfg, items, steps, lr, dev):
    """A short training. It predicts the movement and not the noise: a small network learns what depends on what in far fewer steps."""
    data = {k: torch.stack([x[k] for x in items]).to(dev) for k in items[0]}
    torch.manual_seed(0)
    p = DiffusionPolicy(config(action_representation="relative_ee", down_dims=(32, 64, 128), prediction_type="sample", **cfg), train.stats).to(dev).train()
    opt = torch.optim.AdamW(p.parameters(), lr=lr)
    for step in range(steps):
        i = torch.randint(0, len(items), (64,), device=dev)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, 2 * (steps - step) / steps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = p({k: v[i] for k, v in data.items()})["loss"]
        loss.backward()
        opt.step()
        opt.zero_grad()
    return p


AT_REST = (7, 9)                  # frames with the hand still: once it moves, its own movement gives the destination away and a small network does not need the selector (seen on 2027-01-02)
NEEDS_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU to learn in seconds")


@NEEDS_GPU
@pytest.mark.parametrize("in_vision", [True, False])
def test_it_obeys_in_a_known_scene(tmp_path, in_vision):
    """One picture and two orders: only the selector can tell them apart."""
    kw = dict(image_size=IMG, proprio_dropout_prob=0.0, selector_tools=TOOLS)
    train = ZarrDataset(str(made_up(tmp_path / "w.zarr", scenes=1)), action_representation="relative_ee", **kw)
    p = learn(train, dict(selector_in_vision=in_vision, selector_dropout_p=0.0), [train[i] for i, (_, k) in enumerate(train.frames) if k in AT_REST], 200, 1e-3, torch.device("cuda"))
    r = evaluate_choice(p, ZarrDataset(str(tmp_path / "w.zarr"), action_representation="absolute", stats=train.stats, **kw), torch.device("cuda"), every=2)
    assert r["choice_own"] == r["choice_other"] == 1.0


@NEEDS_GPU
def test_it_learns_to_obey_from_the_pictures(tmp_path):
    """Two squares, and it goes to the one that is asked for, in scenes it has never seen and also when the demonstration of that picture went to the other. With nothing asked for it cannot know.
    With the selector in the vision. Only in the actions, the same small network is still at chance after 1000 steps (55 %, 2027-01-02)."""
    dev, size = torch.device("cuda"), 128                                      # with 64 pixels its feature map is 2 x 2 and it sees nothing
    kw = dict(image_size=size, proprio_dropout_prob=0.0, selector_tools=TOOLS)
    train = ZarrDataset(str(made_up(tmp_path / "train.zarr", scenes=400, size=size)), action_representation="relative_ee", **kw)
    test = ZarrDataset(str(made_up(tmp_path / "test.zarr", scenes=40, seed=1, size=size)), action_representation="absolute", stats=train.stats, **kw)
    cfg = dict(input_shapes={"observation.image": [3, size, size], "observation.state": [8]}, crop_shape=(112, 112))
    p = learn(train, cfg, [train[i] for i, (_, k) in enumerate(train.frames) if k in AT_REST], 700, 5e-4, dev)
    r = evaluate_choice(p, test, dev, every=3)
    print(r)
    assert r["choice_own"] > 0.9 and r["choice_other"] > 0.9 and 0.25 < r["choice_empty"] < 0.75
