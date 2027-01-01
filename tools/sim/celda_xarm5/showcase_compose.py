#!/usr/bin/env python3
"""From the frames of showcase.py to finished files: videos (H.264, 20 per second) and contact sheets. Runs on the host: needs ffmpeg and Pillow.

    python3 tools/sim/celda_xarm5/showcase_compose.py RAW OUT
"""
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

raw, out = map(Path, sys.argv[1:3])
images, videos = out / "images", out / "videos"
images.mkdir(parents=True, exist_ok=True)
videos.mkdir(exist_ok=True)
for f in sorted((raw / "images").glob("*.jpg")):
    shutil.copy(f, images / f.name)


def sheet(name, files, columns, width, captions=()):
    """Several pictures in one, side by side."""
    L = [Image.open(f).convert("RGB") for f in files]
    L = [x.resize((width, round(x.height * width / x.width)), Image.LANCZOS) for x in L]
    h, rows = max(x.height for x in L), -(-len(L) // columns)
    im = Image.new("RGB", (columns * width + (columns - 1) * 8, rows * h + (rows - 1) * 8), (24, 24, 24))
    for k, x in enumerate(L):
        at = (k % columns) * (width + 8), (k // columns) * (h + 8)
        im.paste(x, at)
        if captions:
            ImageDraw.Draw(im).text((at[0] + 24, at[1] + 18), captions[k], (20, 20, 20), ImageFont.truetype("DejaVuSans.ttf", 40))
    im.save(images / name, quality=90)


def video(name, folders):
    """One video with the frames of those folders, one after another."""
    frames = [f for d in folders for f in sorted(d.glob("*.jpg"))]
    w, h = Image.open(frames[0]).size
    long = name.startswith(("tool_cases", "simulation_overview", "arm_clearance"))                     # to be sent: 30 MB at most
    scale = "scale=1920:-2,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x181818" if w > 1700 else "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", "20", "-c:v", "mjpeg", "-i", "-", "-vf", scale, "-c:v", "libx264", "-crf", "27" if long else "20", "-preset", "medium", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(videos / name)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.read_bytes() if Image.open(f).size == (w, h) else b"")
    p.stdin.close()
    assert p.wait() == 0, name
    print(f"{name}: {len(frames) / 20:.0f} s, {(videos / name).stat().st_size / 1e6:.1f} MB")


F = raw / "frames"
for d in sorted(F.glob("expert_demo_*")):
    video(f"{d.name}.mp4", [d])
TOOLS = ("pruning_shears", "fruit_shears", "fruit_picker", "sprayer", "sickle")
for t in TOOLS:                                                              # every usual way of finding each tool, one after another, and the closest moment of each
    L = sorted(F.glob(f"case_{t}_*"), key=lambda d: d.name)
    if L:
        video(f"tool_cases_{t}.mp4", L)
        sheet(f"tool_cases_{t}.jpg", [images / f"{d.name}_closest.jpg" for d in L], 2, 1280)
before, after = F / "clearance_before", F / "clearance_after"
if before.exists() and after.exists():                                       # side by side, the same instant in both: only the views close to the wrist
    both = raw / "frames" / "clearance_both"
    both.mkdir(exist_ok=True)
    for x, y in zip(sorted(before.glob("*.jpg")), sorted(after.glob("*.jpg"))):
        L = [Image.open(f).convert("RGB") for f in (x, y)]
        w, head, wide = 1280, 124, 1500                                       # of showcase.board: the large view, its heading, and how far the words of the heading go
        im = Image.new("RGB", (2 * w + 8, L[0].height), (255, 255, 255))
        for k, v in enumerate(L):
            im.paste((24, 24, 24), (k * (w + 8), 0, k * (w + 8) + w, head))
            im.paste(v.crop((0, 0, wide, head)).resize((w, round(head * w / wide)), Image.LANCZOS), (k * (w + 8), 8))
            im.paste(v.crop((0, head, w, v.height)), (k * (w + 8), head))
        im.resize((1920, round(im.height * 1920 / im.width)), Image.LANCZOS).save(both / x.name, quality=92)
    video("arm_clearance_before_and_after.mp4", [both])
if (F / "clearance_random_orders").exists():
    video("arm_clearance_random_orders.mp4", [F / "clearance_random_orders"])
turns = sorted(F.glob("tool_turntable_*"))
if turns:
    video("tools_turntable.mp4", turns)
demos = sorted(F.glob("expert_demo_*"), key=lambda d: ("real_table" not in d.name, d.name))
if demos:
    video("simulation_overview.mp4", demos)
for name, pattern, columns, width in (("all_scenes.jpg", "scene_*.jpg", 2, 1280), ("all_variations.jpg", "variation_*.jpg", 3, 960), ("all_grasps.jpg", "expert_demo_*_end.jpg", 2, 1280)):
    L = sorted(images.glob(pattern), key=lambda f: ("real_table" not in f.name, f.name))
    if L:
        sheet(name, L, columns, width)
L = [raw / "parts" / f"{t}.jpg" for t in TOOLS]
if all(f.exists() for f in L):
    sheet("all_tools.jpg", L, 3, 900, [t.replace("_", " ").capitalize() for t in TOOLS])
print(out, "|", len(list(images.glob("*.jpg"))), "images |", len(list(videos.glob("*.mp4"))), "videos")
