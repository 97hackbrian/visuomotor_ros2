#!/usr/bin/env python3
"""Films and pictures of T7 in the simulated cell, from the frames of try_real_model.py. They show the user's own mount: the folder is out of git.

    python3 experiments/celda_xarm5/2027-01-01_real_model_T7/compose.py misc/real_model_T7_2027-01-01            (the host: ffmpeg, OpenCV and numpy)
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
TODAY, DECEMBER, REAL = HERE / "run_today/today", HERE / "run/december", REPO / "experiments/xarm5_real_trials/2026-12-14"


def say(im, s, at, size=0.8, back=(24, 24, 24)):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, size, 1)
    if back:
        cv2.rectangle(im, (at[0] - 8, at[1] - h - 8), (at[0] + w + 8, at[1] + 10), back, -1)
    cv2.putText(im, s, at, cv2.FONT_HERSHEY_DUPLEX, size, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def film(name, tiles, columns, width, hold=30):
    """Several trials at once, each one waiting on its last frame. ``tiles``: (folder of frames, heading)."""
    L = [(sorted(f.glob("*.jpg")), h) for f, h in tiles]
    n = max(len(f) for f, _ in L) + hold
    first = cv2.imread(str(L[0][0][0]))
    h, rows = round(first.shape[0] * width / first.shape[1]), -(-len(L) // columns)
    size = (columns * width + 6 * (columns - 1)) // 2 * 2, (rows * h + 6 * (rows - 1)) // 2 * 2
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "25", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(OUT / name)], stdin=subprocess.PIPE)
    last = {}
    for k in range(n):
        im = np.full((size[1], size[0], 3), 255, np.uint8)
        for j, (f, heading) in enumerate(L):
            i = min(k, len(f) - 1)
            if last.get(j, (-1,))[0] != i:
                x = cv2.resize(cv2.imread(str(f[i])), (width, h), interpolation=cv2.INTER_AREA)
                if width > 900:
                    x[4:round(0.040 * width), 4:round(0.49 * width)] = 24         # over the heading that the frame brings; in the small ones, the new one is enough
                last[j] = i, say(x, heading, (12, 30), 0.6 if width < 900 else 0.75)
            y, x = (j // columns) * (h + 6), (j % columns) * (width + 6)
            im[y:y + h, x:x + width] = last[j][1]
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait() == 0, name
    print(name, f"{n / 20:.0f} s, {(OUT / name).stat().st_size / 1e6:.1f} MB")


JOBS = sys.argv[2:] or ["nine", "trial", "views"]
if "nine" in JOBS:
    film("t7_red_shears_nine_places_today.mp4", [(TODAY / f"frames/{100 + k}", f"Place {k}") for k in (7, 8, 9, 4, 5, 6, 1, 2, 3)], 3, 640)
if "trial" in JOBS:
    film("t7_red_shears_place_of_real_trial_39.mp4", [(DECEMBER / "frames/39", "Camera as in December (as in the real trial 39)"), (TODAY / "frames/39", "The world as it is, with mount and gripper")], 1, 1280)
if "views" not in JOBS:
    sys.exit()
# The real trials next to the simulated ones, as the camera saw them
results = json.loads((HERE / "results.json").read_text())
by = {w: {r["id"]: r for r in L} for w, L in results["trials"].items()}
W, H, rows = 384, 288, []
heads = ("REAL: start", "SIMULATED: start", "REAL: end", "SIMULATED: end, old camera", "SIMULATED: end, world as it is")
for t in (39, 34, 16, 41):
    real = results["real"][str(t)]
    files = [REAL / f"trial_{t:03d}/pre.png", DECEMBER / f"images/{t}_start.png", REAL / f"trial_{t:03d}/final.png", DECEMBER / f"images/{t}_end.png", TODAY / f"images/{t}_end.png"]
    notes = [f"trial {t}", "", f"{real['centre_to_tool_end_mm']:.0f} mm from the tool", *(f"{by[w][t]['centre_to_tool_end_mm']:.0f} mm from the tool" for w in ("december", "today"))]
    row = []
    for k, (f, note) in enumerate(zip(files, notes)):
        im = cv2.resize(cv2.imread(str(f)), (W, H), interpolation=cv2.INTER_AREA)
        if k >= 2:
            cv2.drawMarker(im, (W // 2, H // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
        row.append(say(im, note, (10, H - 14), 0.55) if note else im)
    rows.append(np.hstack([np.pad(x, ((0, 6), (0, 6), (0, 0)), constant_values=255) for x in row]))
top = np.full((40, rows[0].shape[1], 3), 24, np.uint8)
for k, s in enumerate(heads):
    say(top, s, (12 + k * (W + 6), 27), 0.58, None)
cv2.imwrite(str(OUT / "t7_real_and_simulated_views.jpg"), np.vstack([top, *rows]), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("t7_real_and_simulated_views.jpg")
