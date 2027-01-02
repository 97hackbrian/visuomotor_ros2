#!/usr/bin/env python3
"""Does a policy correct itself when the arm is a few millimetres off the way of the demonstration? It only reads; it trains nothing.

    python3 tools/sim/celda_xarm5/offset_probe.py DATASET.zarr CHECKPOINT OUT.json [--episodes-file …_val_episodes.json] [--offset-mm 10] [--every 2]

Every demonstration is perfect, so a policy that learns from them never sees what to do when it is off. Here pictures of demonstrations it has not been trained with are seen again as if the camera (and the arm
with it) were some millimetres to one side, higher or lower: each pixel moves as its depth says, and the gripper, which travels with the camera, stays in place. The policy is asked where it would go from there.
  gain 1: it still ends where the demonstration did, so it corrects the whole offset;   gain 0: it makes the same movement as if nothing had happened, and ends up just as far off.
It is measured at several distances before the gripper closes, along the three axes of the camera: to the side, along the tool, and towards it.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import zarr

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "visuomotor_core"))
from visuomotor_core.models.diffusion_policy import DiffusionPolicy  # noqa: E402

AXES = {"side": (1, 0, 0), "along": (0, 1, 0), "depth": (0, 0, 1)}              # of the camera: right, down, ahead
STAGES = (60, 30, 15, 5, 0)                                                    # mm left to the place where the gripper closes


def travels_with_camera(depth_mm):
    """Pixels (H, W) that show the gripper: those without depth, because it is too near, or with the same one in every picture of ``depth_mm`` (n, H, W) although the arm moves between them."""
    d = depth_mm.astype(np.int32)
    same = (d == 0).all(0) | ((d > 0).all(0) & (d.max(0) - d.min(0) <= 3))
    return cv2.dilate(same.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def seen_from(image, depth_m, K, d, gripper):
    """The picture as seen by the camera moved ``d`` (metres, in its own axes). The gripper moves with the camera: its pixels stay where they are."""
    fx, fy, cx, cy = K
    h, w = depth_m.shape
    v, u = np.mgrid[:h, :w].astype(np.float32)
    known = (depth_m > 0) & ~gripper
    z = np.where(known, depth_m, 0).astype(np.float32)
    far = float(np.median(z[known])) if known.any() else 0.5
    z = np.where(known, z, far).astype(np.float32)
    su, sv = u.copy(), v.copy()
    for _ in range(4):                                                          # which pixel of the old picture lands on each pixel of the new one
        zs = cv2.remap(z, su.astype(np.float32), sv.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        su = cx + ((u - cx) * (zs - d[2]) + fx * d[0]) / zs
        sv = cy + ((v - cy) * (zs - d[2]) + fy * d[1]) / zs
    out = cv2.remap(image, su.astype(np.float32), sv.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    hidden = cv2.remap(gripper.astype(np.uint8), su.astype(np.float32), sv.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0      # what the gripper was hiding: as it was
    return np.where((gripper | (depth_m == 0) | hidden)[..., None], image, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("checkpoint")
    ap.add_argument("out", type=Path)
    ap.add_argument("--episodes-file", default="")
    ap.add_argument("--offset-mm", type=float, default=10.0)
    ap.add_argument("--every", type=int, default=2, help="one of every so many episodes")
    ap.add_argument("--steps", type=int, default=5, help="denoising steps, as on the robot")
    ap.add_argument("--pictures", type=Path, help="write here some of the moved pictures, to look at them")
    a = ap.parse_args()
    root = zarr.open_group(a.dataset, mode="r")
    names = json.loads(Path(a.episodes_file).read_text())["val_episodes"] if a.episodes_file else sorted(root.group_keys())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = DiffusionPolicy.from_pretrained(Path(a.checkpoint)).eval().to(dev)
    policy.diffusion.num_inference_steps = a.steps
    tools = policy.config.selector_tools
    jobs, pics = [], []
    for name in names[::a.every]:
        g = root[name]
        at, st = dict(g.attrs), g["state"][:]
        close = int(np.argmax(g["action"][:, 7] < -0.005))                     # the gripper is ordered to close here
        left = 1000 * np.linalg.norm(st[:, :3] - st[close, :3], axis=1)
        K = np.array(at["camera_K_256"]).reshape(3, 3)
        K = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        gripper = travels_with_camera(np.stack([g["depth"][int(f)] for f in np.linspace(0, max(close - 20, 1), 6)]))
        for mm in STAGES:
            k = max(close - 5, 1) if mm == 0 else int(np.argmax(left <= mm))   # 0: at rest over the tool, a quarter of a second before closing
            img, dep = g["image"][k - 1:k + 1], g["depth"][k - 1:k + 1] / 1000.0
            R = g["cam_pose_base"][k][:3, :3]
            for axis, e in {"none": (0, 0, 0), **AXES}.items():
                for sign in ((1,) if axis == "none" else (1, -1)):
                    d = sign * a.offset_mm / 1000 * np.array(e, float)
                    im = np.stack([seen_from(i, z, K, d, gripper) for i, z in zip(img, dep)]) if axis != "none" else img
                    s = st[k - 1:k + 1].copy()
                    s[:, :3] += (R @ d).astype(np.float32)
                    jobs.append(dict(name=name, tool=at.get("tool"), many=at.get("tools_on_table") == "all", raised=bool(at.get("support_raised")), mm=mm, axis=axis, sign=sign, d=R @ d, image=im, state=s,
                                     sel=[float(t == at.get("tool")) for t in tools]))
                    if a.pictures and len(pics) < 28 and mm in (30, 0):
                        pics.append(im[1])
    ends = []
    with torch.no_grad():
        for i in range(0, len(jobs), 128):
            part = jobs[i:i + 128]
            obs = {"observation.image": torch.from_numpy(np.stack([j["image"] for j in part])).to(dev).permute(0, 1, 4, 2, 3).float() / 255, "observation.state": torch.from_numpy(np.stack([j["state"] for j in part])).to(dev).float()}
            if tools:
                obs["observation.selector"] = torch.tensor([j["sel"] for j in part], device=dev)
            out = 0
            for seed in range(4):                                              # the mean of four draws: what is measured is the offset and not the noise
                torch.manual_seed(seed)
                out = out + policy.predict_chunk(obs).float()[:, -1, :3] / 4
            ends.append(out.cpu().numpy())
    ends = np.concatenate(ends)
    base = {(j["name"], j["mm"]): e for j, e in zip(jobs, ends) if j["axis"] == "none"}
    rows = [dict(episode=j["name"], tool=j["tool"], many=j["many"], raised=j["raised"], left_mm=j["mm"], axis=j["axis"], sign=j["sign"],
                 gain=float(1 - (e - base[j["name"], j["mm"]]) @ j["d"] / (j["d"] @ j["d"]))) for j, e in zip(jobs, ends) if j["axis"] != "none"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"checkpoint": a.checkpoint, "offset_mm": a.offset_mm, "rows": rows}))
    med = lambda f: np.median([r["gain"] for r in rows if f(r)]) if any(f(r) for r in rows) else float("nan")  # noqa: E731
    print(f"{len(base) // len(STAGES)} demonstrations, {a.offset_mm:g} mm off. Part of the offset that it corrects in the next 0.75 s (1 = all, 0 = nothing), median")
    print("left to the tool, mm  " + "".join(f"{m:>8d}" for m in STAGES))
    for axis in AXES:
        print(f"{axis:20s}  " + "".join(f"{med(lambda r: r['axis'] == axis and r['left_mm'] == m):8.2f}" for m in STAGES))
    for t in sorted({r["tool"] for r in rows if r["tool"]}):
        print(f"{t:20s}  " + "".join(f"{med(lambda r: r['tool'] == t and r['left_mm'] == m):8.2f}" for m in STAGES))
    for n, f in (("low table", False), ("raised table", True)):
        print(f"{n:20s}  " + "".join(f"{med(lambda r: r['raised'] == f and r['left_mm'] == m):8.2f}" for m in STAGES))
    if a.pictures:
        a.pictures.parent.mkdir(parents=True, exist_ok=True)
        side = 7
        pics += [np.full_like(pics[0], 255)] * (-len(pics) % side)
        cv2.imwrite(str(a.pictures), cv2.cvtColor(np.vstack([np.hstack(pics[i:i + side]) for i in range(0, len(pics), side)]), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
