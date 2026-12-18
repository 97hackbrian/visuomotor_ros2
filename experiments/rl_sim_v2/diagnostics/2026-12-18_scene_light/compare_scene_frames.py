#!/usr/bin/env python3
"""Primer cuadro de la cámara de muñeca: demos v7 frente a la escena actual (new_world_3.usda) en HOME.

Uso (contenedor): python3 compare_scene_frames.py --v7 DIR_CON_episode_N/image --now 'GLOB_PNG' --out-dir DIR
--v7: carpeta con copias de episode_N/image (.zarray + chunk 0.0.0.0) de demonstrations_v7_done_fixed.zarr.
Solo lee; escribe la figura (PNG 300 dpi + PDF) y stats.json.
"""
import argparse, glob, json, os
import numpy as np
import zarr
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def lum(m):
    m = m.astype(float)
    return 0.299 * m[..., 0] + 0.587 * m[..., 1] + 0.114 * m[..., 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7", required=True)
    ap.add_argument("--now", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    v7 = [(os.path.basename(d), np.asarray(zarr.open(d + "/image", mode="r")[0]))
          for d in sorted(glob.glob(a.v7 + "/episode_*"), key=lambda p: int(p.split("_")[-1]))]
    now = [(os.path.basename(p)[:-4], np.asarray(Image.open(p).convert("RGB"))) for p in sorted(glob.glob(a.now))]
    Lv, Ln = np.mean([lum(x) for _, x in v7], axis=0), np.mean([lum(x) for _, x in now], axis=0)
    quads = {"top_left": np.s_[:128, :128], "top_right": np.s_[:128, 128:],
             "bottom_left": np.s_[128:, :128], "bottom_right": np.s_[128:, 128:]}
    st = {"n_v7": len(v7), "n_now": len(now),
          "mean_rgb_v7": np.stack([x for _, x in v7]).reshape(-1, 3).mean(0).round(1).tolist(),
          "mean_rgb_now": np.stack([x for _, x in now]).reshape(-1, 3).mean(0).round(1).tolist(),
          "luminance_by_quadrant": {k: {"v7": round(float(Lv[s].mean()), 1), "now": round(float(Ln[s].mean()), 1)}
                                    for k, s in quads.items()}}
    json.dump(st, open(os.path.join(a.out_dir, "stats.json"), "w"), indent=1)
    k = min(4, len(v7), len(now))
    fig, axs = plt.subplots(3, k, figsize=(2.6 * k, 8.2))
    for i in range(k):
        axs[0, i].imshow(v7[i][1]); axs[0, i].set_title("v7 demo, " + v7[i][0].replace("episode_", "ep. "), fontsize=9)
        axs[1, i].imshow(now[i][1]); axs[1, i].set_title("current scene, HOME", fontsize=9)
    axs[2, 0].imshow(Lv, cmap="gray", vmin=0, vmax=160); axs[2, 0].set_title(f"v7 mean luminance (n={len(v7)})", fontsize=9)
    axs[2, 1].imshow(Ln, cmap="gray", vmin=0, vmax=160); axs[2, 1].set_title(f"current mean luminance (n={len(now)})", fontsize=9)
    im = axs[2, 2].imshow(Ln - Lv, cmap="RdBu_r", vmin=-80, vmax=80); axs[2, 2].set_title("current − v7", fontsize=9)
    fig.colorbar(im, ax=axs[2, 2], fraction=0.046)
    for ax in axs.ravel():
        ax.axis("off")
    fig.suptitle("Wrist camera at episode start: v7 demonstrations vs current simulation scene", fontsize=11)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(os.path.join(a.out_dir, "fig_scene_v7_vs_now." + ext), bbox_inches="tight", **kw)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
