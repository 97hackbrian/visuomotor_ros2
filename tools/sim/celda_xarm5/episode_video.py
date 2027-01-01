#!/usr/bin/env python3
"""A video of recorded demonstrations, to look at them before recording the rest: what the wrist camera saw, with which tool was asked for and when the gripper closes and the demonstration ends. It only
reads. Runs on the host: Pillow and ffmpeg.

    python3 tools/sim/celda_xarm5/episode_video.py <folder outside git> datasets/raw_sim/catalogs_v1_sickle/episode_00000.json [...]
"""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def frames(js):
    """The pictures of an episode, 640 x 480, with a line of text under them."""
    m, z = json.loads(js.read_text()), np.load(js.with_suffix(".npz"))
    e, at, data, t = m["environment"], z["color_jpeg_offset"], z["color_jpeg"], z["image_stamp"]
    grip = np.interp(t, z["robot_stamp"], z["gripper"])
    done = (t > m["t_close"] + 0.3) & (np.abs(grip - grip[-1]) < 2e-4)
    font, small = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 15)
    many = len(e.get("others") or [])
    for k in range(len(t)):
        im = Image.new("RGB", (640, 540), "white")
        im.paste(Image.open(io.BytesIO(data[at[k]:at[k + 1]].tobytes())).resize((640, 480)), (0, 0))
        d = ImageDraw.Draw(im)
        phase = "done" if done[k] else "closing" if t[k] > m["t_close"] else "approaching"
        d.text((12, 484), f"asked for: {e['tool']}" + (f"   ({many + 1} tools on the table)" if many else ""), fill="black", font=font)
        d.text((12, 512), f"{t[k] - t[0]:5.1f} s   {phase}   {e['scene']}, {e['conditions']['lighting']}, table {'raised' if e['raise_m'] > 0.05 else 'low'}   {js.parent.name} {m['demo']}", fill="#3f4650", font=small)
        yield np.asarray(im)


def write(js, out):
    path = out / f"{js.parent.name}_{js.stem}.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x540", "-r", "20", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    n = 0
    for im in frames(js):
        p.stdin.write(im.tobytes())
        n += 1
    p.stdin.close()
    assert p.wait() == 0, "ffmpeg failed"
    return path, n


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for f in sys.argv[2:]:
        print("%s: %d pictures" % write(Path(f), out), flush=True)
