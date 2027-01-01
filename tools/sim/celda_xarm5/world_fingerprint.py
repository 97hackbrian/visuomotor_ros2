"""Fingerprint of the cell's world with everything it brings along. The sha256 of the .usda is not enough: it only names the tools, and if a mesh or a texture changes it stays the same."""
import hashlib
from pathlib import Path


def world_fingerprint(world):
    """sha256 of the world's file and of every file in its ``celda_xarm5/`` folder (tools, robot, textures and skies: 240 MB, half a second)."""
    world = Path(world)
    folder, h = world.parent / "celda_xarm5", hashlib.sha256(world.read_bytes())
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(f.relative_to(folder).as_posix().encode() + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()
