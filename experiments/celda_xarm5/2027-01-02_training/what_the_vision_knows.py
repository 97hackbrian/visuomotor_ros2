#!/usr/bin/env python3
"""What do the 64 numbers that the vision of a policy gives say about where the gripper has to end? It changes nothing in the policy: a small regressor is fitted on top, with demonstrations, and checked with others.

    python3 experiments/celda_xarm5/2027-01-02_training/what_the_vision_knows.py DATASET.zarr CHECKPOINT VAL_EPISODES.json [--tool fruit_picker] [--jobs 6]

For pictures of demonstrations of one tool, some of them seen from a gripper too tilted (up to 15 degrees), it asks for what is left until the pose where the gripper closes: tilt (degrees), and place (mm, in the axes
of the gripper: along the tool, to the side, and how far). Three regressors: with the state alone, with the vision, and with both. If the vision does not help with the tilt, the policy cannot correct it either.
"""
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import zarr

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "visuomotor_core"))
from visuomotor_core.geometry.view_shift import _around, across_the_arm, off_the_way, shift_view_careful, tilt_of, travels_with_camera  # noqa: E402
from visuomotor_core.models.diffusion_policy import DiffusionPolicy  # noqa: E402
from visuomotor_core.utils.rotations import quat_multiply, quat_rotate  # noqa: E402

LEFT = (200, 120, 60, 30, 15, 5, 0)                                            # mm to the place where the gripper closes
FINGERS = np.array([0.0, 0.0, 0.162])


def windows(job):
    path, name, home, seed = job
    g, rng = zarr.open_group(path, mode="r")[name], np.random.default_rng(seed)
    st = g["state"][:].astype(float)
    close = int(np.argmax(g["action"][:, 7] < -0.005))
    left = 1000 * np.linalg.norm(st[:, :3] - st[close, :3], axis=1)
    k = np.array(g.attrs["camera_K_256"])
    K = (k[0], k[4], k[2], k[5])
    grip = travels_with_camera(np.stack([g["depth"][int(f)] for f in np.linspace(0, max(close - 20, 1), 6)]))
    goal = st[close]
    end, out = tilt_of(goal[:3] + home, goal[3:7]), []
    tip = goal[:3] + quat_rotate(goal[3:7], FINGERS)
    for mm in LEFT:
        t = max(close - 5, 1) if mm == 0 else int(np.argmax(left <= mm))
        im, dep, s = g["image"][t], g["depth"][t].astype(np.float32) / 1000, st[t]
        flange = np.eye(4)
        flange[:3, :3], flange[:3, 3] = np.stack([quat_rotate(s[3:7], e) for e in np.eye(3)], 1), s[:3] + home
        hold, across = np.linalg.inv(flange) @ g["cam_pose_base"][t], across_the_arm(s[:3] + home)
        for lean in (0.0, *np.radians(rng.uniform(-15, 15, 2))):
            move = off_the_way(s[3:7], np.zeros(3), 0.0, lean, across, FINGERS[2])
            view = shift_view_careful(im, dep, K, np.linalg.inv(hold) @ move @ hold, grip)[0] if lean else im
            q = quat_multiply(_around(across, lean), s[3:7])
            p = s[:3] + quat_rotate(s[3:7], FINGERS) - quat_rotate(q, FINGERS)
            now = tilt_of(p + home, q)
            to_go = quat_rotate(q * [-1, -1, -1, 1], tip - p) - FINGERS          # in the axes of the gripper
            out.append((view, np.r_[p, q, now], np.r_[math.degrees(end - now), 1000 * to_go], mm))
    return name, out


def fit(x, y, train, dev, steps=1500):
    """A small network from ``x`` to ``y``: what it says for the rest."""
    torch.manual_seed(0)
    x, y = torch.from_numpy(x).float().to(dev), torch.from_numpy(y).float().to(dev)
    tr = torch.from_numpy(train).to(dev)
    mx, sx, my, sy = x[tr].mean(0), x[tr].std(0) + 1e-3, y[tr].mean(0), y[tr].std(0) + 1e-3
    x, z = (x - mx) / sx, (y - my) / sy
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, y.shape[1])).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    at = torch.nonzero(tr)[:, 0]
    for _ in range(steps):
        b = at[torch.randint(len(at), (256,), device=dev)]
        loss = torch.nn.functional.smooth_l1_loss(net(x[b]), z[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        return (net(x) * sy + my).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("checkpoint")
    ap.add_argument("episodes_file")
    ap.add_argument("--tool", default="fruit_picker")
    ap.add_argument("--train", type=int, default=200, help="how many demonstrations to fit it with")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    root = zarr.open_group(a.dataset, mode="r")
    conv = dict(root.attrs)["xarm5_conversion"]
    home = np.array(conv["home_xyz_m"]) if conv.get("relative_coordinates", True) else np.zeros(3)
    val = set(json.loads(Path(a.episodes_file).read_text())["val_episodes"])
    mine = [n for n in sorted(root.group_keys(), key=lambda s: int(s.split("_")[1])) if root[n].attrs.get("tool") == a.tool]
    rest = [n for n in mine if n not in val]
    use = [n for n in mine if n in val] + [rest[i] for i in np.random.default_rng(0).permutation(len(rest))[:a.train]]
    with ProcessPoolExecutor(a.jobs) as ex:
        got = list(ex.map(windows, [(a.dataset, n, home, i) for i, n in enumerate(use)], chunksize=4))
    views = np.stack([w[0] for _, o in got for w in o])
    state, y, mm = (np.stack([w[i] for _, o in got for w in o]) for i in (1, 2, 3))
    train = np.array([n not in val for n, o in got for _ in o])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = DiffusionPolicy.from_pretrained(Path(a.checkpoint)).eval().to(dev)
    feats = []
    with torch.no_grad():
        for i in range(0, len(views), 256):
            im = torch.from_numpy(views[i:i + 256]).to(dev).permute(0, 3, 1, 2).float() / 255
            im = policy.normalize_inputs({"observation.image": im[:, None], "observation.state": torch.zeros(len(im), 1, 8, device=dev)})["observation.image"][:, 0]
            sel = policy.selector_for(a.tool, len(im), dev) if policy.config.selector_tools else None
            feats.append(policy.diffusion.rgb_encoder(im, selector=sel).float().cpu().numpy())
    feats = np.concatenate(feats)
    print(f"{a.tool}: fitted with {int(train.sum())} views of {sum(n not in val for n, _ in got)} demonstrations, checked with {int((~train).sum())} of {sum(n in val for n, _ in got)} others")
    says = {"state alone": fit(state, y, train, dev), "vision": fit(feats, y, train, dev), "both": fit(np.c_[feats, state], y, train, dev)}
    for j, what in enumerate(("tilt (degrees)", "along (mm)", "to the side (mm)", "how far (mm)")):
        print(f"\n{what}: mean error on the others, by mm left to the tool" + (" (share of the variance that it explains)" if j == 0 else ""))
        print(f"{'':14s}" + "".join(f"{m:>15d}" for m in LEFT))
        for n, p in says.items():
            row = []
            for m in LEFT:
                k = ~train & (mm == m)
                e = p[k, j] - y[k, j]
                row.append(f"{np.abs(e).mean():8.1f}" + (f" ({1 - (e ** 2).sum() / max(((y[k, j] - y[k, j].mean()) ** 2).sum(), 1e-9):4.2f})" if j == 0 else ""))
            print(f"{n:14s}" + "".join(f"{r:>15s}" for r in row))


if __name__ == "__main__":
    main()
