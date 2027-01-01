#!/usr/bin/env python3
"""A lighter copy of recorded demonstrations, to train on another computer: everything but the 640 x 480 pictures, which no model uses (the network sees 256 x 256). The originals are only read, and each copy
says which one it comes from (``full_npz_sha256``). What can be copied, and is not there yet, is copied; it can run while the recorder works.

    python3 tools/sim/celda_xarm5/light_copy.py OUT datasets/raw_sim/catalogs_v1_sickle [...] [--demos 0:48]       # leaves OUT/catalogs_v1_sickle/episode_NNNNN.{npz,json,sha256}
"""
import argparse
import hashlib
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DROP = ("color_jpeg.npy", "color_jpeg_offset.npy")


def copy(job):
    js, out = job
    m, src, dst = json.loads(js.read_text()), js.with_suffix(".npz"), out / f"{js.stem}.npz"
    if (out / js.name).exists():
        return 0
    data = src.read_bytes()
    assert hashlib.sha256(data).hexdigest() == m["npz_sha256"], f"{src} is damaged"
    part = out / f".{js.stem}.part"
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(part, "w", zipfile.ZIP_BZIP2) as b:                    # 14 % smaller than the recorder's, 3 s each
        for name in a.namelist():
            if name not in DROP:
                b.writestr(name, a.read(name))
    digest = hashlib.sha256(part.read_bytes()).hexdigest()
    os.replace(part, dst)
    (out / f"{js.stem}.sha256").write_text(f"{digest}  {dst.name}\n")
    tmp = out / f".{js.stem}.json.part"
    tmp.write_text(json.dumps({**m, "npz_sha256": digest, "npz_bytes": dst.stat().st_size, "light_copy": True, "full_npz_sha256": m["npz_sha256"]}, indent=1, ensure_ascii=False))
    os.replace(tmp, out / js.name)                                             # the .json goes last: if it is there, the copy is whole
    return dst.stat().st_size


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("raw", nargs="+", type=Path)
    ap.add_argument("--demos", default="0:100000", help="only these: first:last, without the last")
    a = ap.parse_args()
    first, last = map(int, a.demos.split(":"))
    for raw in a.raw:
        out = a.out / raw.name
        out.mkdir(parents=True, exist_ok=True)
        for f in ("batch.json", "recipe_report.txt", "attempts.jsonl"):
            if (raw / f).exists():
                (out / f).write_bytes((raw / f).read_bytes())
        J = [(j, out) for j in sorted(raw.glob("episode_*.json")) if j.stat().st_size and first <= int(j.stem[8:]) < last]
        with ProcessPoolExecutor(int(os.environ.get("JOBS", 6))) as pool:
            n = [x for x in pool.map(copy, J, chunksize=2) if x]
        whole = sum((out / f"{j.stem}.npz").stat().st_size for j, _ in J)
        print(f"{raw.name}: {len(n)} copied now, {len(J)} in all, {whole / 1e9:.1f} GB instead of {sum(j.with_suffix('.npz').stat().st_size for j, _ in J) / 1e9:.1f}", flush=True)
