#!/usr/bin/env python3
"""Does the simulated arm really hit itself? With the kinematics that prevents it out of the way, it is sent into its own links, by joint moves. Inside Isaac, without ROS (the files that evaluar.sh copies):

    ./python.sh check_self_contact.py WORLD.usda [--instance 0]
It must stop against itself, with the collision error of the control box (C31). And with the collision of the arm with itself switched off, as the importer of the URDF leaves it, it must go through: otherwise the first
result would prove nothing.
"""
import argparse
import math
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("--instance", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, str(HERE))
from celda_sesion import abrir  # noqa: E402

c = abrir(a.world, str(HERE / "grabacion_params.yaml"), [str(HERE / "xarm5_real_params.yaml"), str(HERE / "xarm5_wrist_v2_params.yaml")], instancia=a.instance)
import struct  # noqa: E402

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

M, B, home = c.bridge.ik.model, c.B, c.bridge.home


def targets():
    """Postures where some part is 2 cm or more inside another, that a straight joint move from HOME3 reaches without going near the table or the tool: one for each pair of parts that can meet that way."""
    rng, out, seen = np.random.default_rng(0), [], set()
    for _ in range(40000):
        q = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-1.8, 0.3), rng.uniform(-3.6, -0.5), rng.uniform(-1.6, 3.1), rng.uniform(-3.1, 3.1)])
        p = M.near(q, 0.0)
        if not p or p[0][0] > -0.02:
            continue
        way = [np.array(home) + s * (q - home) for s in np.linspace(0, 1, 40)]
        low = min(float(M.arm.between(w)[0, j][2, 3]) for w in way for j in (3, 4, 5))
        first = next(M.near(w, 0.0)[0][1:3] for w in way if M.near(w, 0.0))
        if low > 0.28 and first not in seen:
            seen.add(first)
            out.append((q, first))
    assert len(out) >= 2, "too few postures to try"
    return out


def send(q):
    """A joint move ordered to the box, with its range of joints off. Returns how far inside itself the arm got (mm, negative), with the joints that the physics gives, and the error."""
    c.colocar_brazo(home)
    for _ in range(10):
        c.cuadro()
    with c.BOX.lock:
        c.BOX.err, c.BOX.reduced_on, c.BOX.mt_able, c.BOX.mt_brake, c.BOX.mode, c.BOX.state = 0, 0, 0x1F, 0x1F, B.MODE_POSITION, 0
        c.BOX._command(B.MOVE_JOINT, struct.pack("<10f", *map(float, q), 0.0, 0.0, 0.5, 10.0, 0.0))
    deep, off = 9.0, 0.0
    for _ in range(int(c.FPS * (2.0 + np.abs(np.array(q) - home).max() / 0.5))):
        c.cuadro()
        now = c.S["q"][c.arm].tolist()
        deep = min(deep, M.distance(now)[0])
        if c.BOX.err:
            break
    return 1000 * deep, int(c.BOX.err), math.degrees(float(np.abs(np.array(c.S["q"][c.arm]) - q).max()))


try:
    cases, good = targets(), []
    stage, tl = omni.usd.get_context().get_stage(), omni.timeline.get_timeline_interface()
    for name, on in (("the arm hits itself", True), ("switched off", False)):
        if not on:
            tl.stop()
            c.app.update()
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                root = next(p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/xarm5")) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
                root.GetAttribute("physxArticulation:enabledSelfCollisions").Set(False)
            tl.play()
            for _ in range(30):
                c.app.update()
        for q, pair in cases:
            deep, err, left = send(q)
            soft = pair[1] == "gripper"                                       # its shape has the fingers open, halfway and closed at once, and they give: how deep they look means nothing
            good.append(err == 31 and left > 5 and (soft or deep > -12.0) if on else err == 0 and left < 2 and deep < -15.0)
            print(f"CONTACT {name}: {pair[0]} - {pair[1]} | got {deep:.1f} mm {'apart' if deep > 0 else 'inside'} | error C{err} | {left:.0f} deg short of the order | {'RIGHT' if good[-1] else 'WRONG'}", flush=True)
    print("CONTACT", "RIGHT" if all(good) else "WRONG", sum(good), "of", len(good), flush=True)
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    raise
finally:
    c.app.close()
