#!/usr/bin/env python3
"""Vista de la política en HOME: demos v7, escena actual y escena reconstruida (entorno en la posición de v7).

Uso (contenedor): python3 compare_rebuilt.py --v7 DIR --now 'GLOB_PNG' --rebuilt 'GLOB_PNG' --out-dir DIR
--v7: carpeta con copias de episode_N/image de demonstrations_v7_done_fixed.zarr (como compare_scene_frames.py).
Solo lee; escribe fig_scene_rebuilt.{png,pdf} (300 dpi) y stats_rebuilt.json.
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


def pngs(pattern):
    return [(os.path.basename(p)[:-4], np.asarray(Image.open(p).convert("RGB"))) for p in sorted(glob.glob(pattern))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7", required=True)
    ap.add_argument("--now", required=True)
    ap.add_argument("--rebuilt", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    v7 = [(os.path.basename(d), np.asarray(zarr.open(d + "/image", mode="r")[0]))
          for d in sorted(glob.glob(a.v7 + "/episode_*"), key=lambda p: int(p.split("_")[-1]))]
    sets = {"v7": v7, "now": pngs(a.now), "rebuilt": pngs(a.rebuilt)}
    L = {k: np.mean([lum(x) for _, x in v], axis=0) for k, v in sets.items()}
    quads = {"top_left": np.s_[:128, :128], "top_right": np.s_[:128, 128:],
             "bottom_left": np.s_[128:, :128], "bottom_right": np.s_[128:, 128:]}
    st = {"n": {k: len(v) for k, v in sets.items()},
          "mean_rgb": {k: np.stack([x for _, x in v]).reshape(-1, 3).mean(0).round(1).tolist() for k, v in sets.items()},
          "mean_luminance": {k: round(float(L[k].mean()), 1) for k in sets},
          "luminance_by_quadrant": {q: {k: round(float(L[k][s].mean()), 1) for k in sets} for q, s in quads.items()},
          "mae_mean_luminance_vs_v7": {k: round(float(np.abs(L[k] - L["v7"]).mean()), 1) for k in ("now", "rebuilt")}}
    json.dump(st, open(os.path.join(a.out_dir, "stats_rebuilt.json"), "w"), indent=1)
    k = min(4, *(len(v) for v in sets.values()))
    fig, axs = plt.subplots(4, k, figsize=(2.6 * k, 10.8))
    titles = {"v7": "v7 demo", "now": "current scene", "rebuilt": "rebuilt v7 layout"}
    for r, key in enumerate(sets):
        for i in range(k):
            axs[r, i].imshow(sets[key][i][1]); axs[r, i].set_title(f"{titles[key]}, {sets[key][i][0]}", fontsize=8)
    for i, key in enumerate(("v7", "now", "rebuilt")):
        if i < k:
            axs[3, i].imshow(L[key], cmap="gray", vmin=0, vmax=160)
            axs[3, i].set_title(f"{titles[key]}, mean luminance", fontsize=8)
    if k >= 4:
        im = axs[3, 3].imshow(L["rebuilt"] - L["v7"], cmap="RdBu_r", vmin=-80, vmax=80)
        axs[3, 3].set_title("rebuilt − v7", fontsize=8); fig.colorbar(im, ax=axs[3, 3], fraction=0.046)
    for ax in axs.ravel():
        ax.axis("off")
    fig.subplots_adjust(top=0.935, bottom=0.01, left=0.01, right=0.99, hspace=0.14, wspace=0.05)
    fig.suptitle("Wrist camera at episode start (v7 demonstrations, current scene, rebuilt v7 layout)", fontsize=11, y=0.975)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(os.path.join(a.out_dir, "fig_scene_rebuilt." + ext), bbox_inches="tight", **kw)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
