"""Fingerprint of the cell's world with every file it uses. The sha256 of the .usda is not enough: it only names the tools, and if a mesh or a texture changes it stays the same.
Only the files in use count: two computers with the same world give the same fingerprint, whatever else their folders hold. To list them: bash usd_python.sh world_fingerprint.py WORLD"""
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path


def world_fingerprint(world, files=None):
    """sha256 of the files that the world uses (or of ``files``, relative to its folder): their names and their contents."""
    h = hashlib.sha256()
    for f in files or world_files(world):
        h.update(f.encode() + hashlib.sha256((Path(world).parent / f).read_bytes()).digest())
    return h.hexdigest()


def world_files(world):
    """What the world uses, itself included, relative to its folder. USD looks for it in a process of its own, so the answer is the same with the simulator open or closed."""
    r = subprocess.run(["bash", str(Path(__file__).with_name("usd_python.sh")), __file__, str(world)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    return r.stdout.splitlines()


def find_files(world):
    """The same list, with USD loaded. It stops if a file is missing or outside the world's folder."""
    from pxr import Usd, UsdUtils
    world = os.path.realpath(world)
    root = os.path.dirname(world) + "/"
    layers, assets, missing = UsdUtils.ComputeAllDependencies(world)
    files = {os.path.realpath(p) for p in [x.realPath for x in layers] + list(assets) if p}
    stage = Usd.Stage.Open(world)
    for prim in stage.Traverse():                                        # the environment node names its skies and cloths inside a text: USD does not see them as dependencies
        for attr in prim.GetAttributes():
            text = attr.Get() if attr.GetTypeName() == "string" else None
            files |= {os.path.realpath(root + f) for f in re.findall(r"celda_xarm5/[\w./-]+\.(?:png|jpg|hdr|exr|usd[ac]?)", text or "")}
    bad = sorted(f for f in files if not (os.path.exists(f) and f.startswith(root))) + [str(m) for m in missing if str(m) != "OmniPBR.mdl"]      # OmniPBR comes with Isaac Sim
    if bad:
        sys.exit(f"the world uses files that are missing or outside its folder: {bad}")
    return sorted(f[len(root):] for f in files)


if __name__ == "__main__":
    print("\n".join(find_files(sys.argv[1])))
