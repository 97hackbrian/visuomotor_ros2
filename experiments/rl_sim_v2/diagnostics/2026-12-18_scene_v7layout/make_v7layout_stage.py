#!/usr/bin/env python3
"""Copia de new_world_3.usda con el entorno en la posición relativa al robot que tenía al grabar v7.

Después de v7 se trasladó el Husky (con el brazo y su placa, que es la mesa de trabajo) de (0, -0,917) a
(-0,734, -0,836) m. Para recuperar la geometría relativa sin tocar las coordenadas del robot (las poses de
evaluación, el mapeo mundo -> link_base y los límites de aparición siguen valiendo), se trasladan en xy, por el mismo
desplazamiento, los prims del entorno que no se movieron con el robot: Static_obs (plantas/huerto, herramientas,
cajón) y _34991_GEO_2. Las luces (DomeLight y DistantLight) no dependen de la posición. No se mueven: el robot, el
terreno (el robot se apoya en él; trasladarlo cambiaría su altura), el objeto a tomar (lo reubica el evaluador) ni la
canasta de `others` (el usuario la movió junto con el robot). Los demás objetos de Dynamic_obs y `others` están
inactivos o invisibles.

Solo lee el original; escribe una copia nueva (se niega a sobrescribir) y verifica que cambien solo esas líneas.
Uso: python3 make_v7layout_stage.py --src .../new_world_3.usda --dst .../new_world_3_v7layout.usda
"""
import argparse, hashlib, json, re
from pathlib import Path

OLD_HUSKY_XY = (0.0, -0.9168271046204326)          # new_world_3.usda del 2026-09-26 (git 40940e6 de robo_imitate)
PRIMS = ["World/Static_obs", "World/_34991_GEO_2"]
DEF_RE = re.compile(r'^(\s*)(?:over|def|class)\s+(?:\w+\s+)?"([^"]+)"')
TR_RE = re.compile(r'^(\s*double3 xformOp:translate = \()([^)]*)(\).*)$')


def prim_lines(lines):
    """Ruta del prim al que pertenece cada línea (por sangría, como lo escribe Kit)."""
    stack, out = [], []
    for ln in lines:
        m = DEF_RE.match(ln)
        ind = len(ln) - len(ln.lstrip(" "))
        if m:
            while stack and stack[-1][0] >= ind:
                stack.pop()
            stack.append((ind, m.group(2)))
            out.append(("/".join(n for _, n in stack), True))
            continue
        while stack and ln.strip() == "}" and stack[-1][0] >= ind:
            stack.pop()
        out.append(("/".join(n for _, n in stack), False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        raise SystemExit(f"{dst} ya existe; no se sobrescribe")
    text = src.read_text()
    lines = text.splitlines(keepends=True)
    paths = prim_lines(lines)
    husky = [TR_RE.match(l) for l, (p, _) in zip(lines, paths) if p == "World/husky_A200_robot" and TR_RE.match(l)]
    hx, hy, _ = (float(v) for v in husky[0].group(2).split(","))
    dx, dy = hx - OLD_HUSKY_XY[0], hy - OLD_HUSKY_XY[1]
    changed = []
    for i, (l, (p, _)) in enumerate(zip(lines, paths)):
        m = TR_RE.match(l)
        if m and p in PRIMS and p not in [c["prim"] for c in changed]:
            x, y, z = (float(v) for v in m.group(2).split(","))
            lines[i] = f"{m.group(1)}{x + dx!r}, {y + dy!r}, {z!r}{m.group(3)}\n"
            changed.append({"prim": p, "line": i + 1, "old": [x, y, z], "new": [x + dx, y + dy, z]})
    if sorted(c["prim"] for c in changed) != sorted(PRIMS):
        raise SystemExit(f"no se encontró el translate de todos los prims: {changed}")
    out = "".join(lines)
    diff = [i for i, (o, n) in enumerate(zip(text.splitlines(), out.splitlines())) if o != n]
    assert len(diff) == len(PRIMS) and len(text.splitlines()) == len(out.splitlines()), diff
    dst.write_text(out)
    rep = {"src": str(src), "src_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "dst": str(dst), "dst_sha256": hashlib.sha256(out.encode()).hexdigest(),
           "husky_xy_now": [hx, hy], "husky_xy_v7": list(OLD_HUSKY_XY), "shift_xy": [dx, dy], "changed": changed}
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    main()
