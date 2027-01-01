#!/usr/bin/env python3
"""Arma el dataset de entrenamiento con las demostraciones de record_demos.py, con las convenciones del dataset real (v8, v9, Free-Drive).

    python3 tools/sim/celda_xarm5/build_sim_dataset.py datasets/demonstrations_sim_v1_xarm5.zarr datasets/raw_sim/catalogs_v1_* [--forward]        # los cinco catálogos en uno
Un cuadro por imagen (20 por segundo exactos, así que no hay que remuestrear imágenes); la pose del brazo se interpola al sello de cada una.
  state (8)  posición de la brida respecto de HOME3, cuaternión (hemisferio de HOME3) y apertura medida del gripper (0 abierto, -0,01 cerrado)
  action (9) lo mismo, con la ORDEN del gripper en vez de la apertura, y ``done`` = 1 desde que el gripper terminó de cerrar y el brazo está quieto
Cada episodio lleva ``tool`` (la que se pidió), ``selector`` (lo mismo en números: un 1 en su lugar de la lista ``tools`` de la raíz, en orden alfabético) y ``tools_on_table`` (``one`` o ``all``). El
selector no entra en ``state``: es una entrada aparte, y la regla del proyecto es que el estado solo lleve lo que miden los sensores.
Agrega depth, cam_pose_base (lo que pide build_geometry_targets.py --from-dataset), joints y grasp_pose_base (punto de sujeción real; no es entrada).
Escribe en una carpeta temporal, verifica y recién entonces reemplaza al derivado anterior. No toca los crudos.
Al lado deja ``<dst>_episodes.csv`` (qué es cada episodio) y ``<dst>_val_episodes.json``: una de cada diez queda para validar, con la misma mezcla que el resto y sin repartir entre los dos lados las dos
grabaciones de una misma escena (validation_split.py). Se entrena con ``train.py --val_episodes_file``.
Cada episodio se relee del disco después de escribirlo. Para comprobar además que otro equipo lo armó igual (el procesador de la PC de escritorio es inestable): en un equipo, ``--digests huellas.json``, que no
arma nada, solo calcula la huella de cada demostración; en el otro, ``--same-as huellas.json``. Da lo mismo partir de los crudos o de su copia liviana.
"""
import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zarr

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "visuomotor_bringup"), str(REPO / "tools/xarm5"), str(Path(__file__).resolve().parent), str(REPO / "visuomotor_core")]
import demo_recipe  # noqa: E402
import experts as E  # noqa: E402
import validation_split  # noqa: E402
from virtual_control_box import forward  # noqa: E402
from visuomotor_bringup.xarm5_interface import quat_to_matrix, rpy_to_quat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dst")
ap.add_argument("raw", nargs="+")
ap.add_argument("--forward", action="store_true", help="además, un paso de entrenamiento en la GPU")
ap.add_argument("--digests", type=Path, help="build nothing: write here the digest of each demonstration, to compare with a dataset built on another computer")
ap.add_argument("--same-as", type=Path, nargs="*", default=[], help="files of --digests from another computer: the demonstrations they name have to be identical")
ap.add_argument("--jobs", type=int, default=max((os.cpu_count() or 4) // 4, 2), help="how many demonstrations at once")
a = ap.parse_args()
# color óptico (x derecha, y abajo, z adelante) en la brida: D435i en el acople de 18 grados
s, c = math.sin(E.A), math.cos(E.A)
T_FLANGE_CAM = np.eye(4)
T_FLANGE_CAM[:3, :3], T_FLANGE_CAM[:3, 3] = np.array([[0, -c, -s], [1, 0, 0], [0, -s, c]]), E.CAM
# para build_geometry_targets.py: altura exacta de la mesa, base del gripper en el marco óptico y escala de su apertura
import yaml  # noqa: E402
CELL = yaml.safe_load((Path(__file__).resolve().parent / "cell_params.yaml").read_text())
T_FLANGE_GRIPPER = np.eye(4)
T_FLANGE_GRIPPER[2, 3] = CELL["muneca"]["acople_espesor_m"]                                  # gripper_fix del URDF de la celda
T_OPT_GRIPPER = np.linalg.inv(T_FLANGE_CAM) @ T_FLANGE_GRIPPER
BRIDGE = yaml.safe_load((REPO / "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml").read_text())["xarm5_bridge"]["ros__parameters"]


def episode(npz, meta, tools):
    z = np.load(npz)
    t, r = z["image_stamp"], z["robot_stamp"]
    keep = (t >= r[0]) & (t <= r[-1])
    t = t[keep]
    n = len(t)
    at = lambda y: np.interp(t, r, y)
    pose = z["robot_pose"]
    xyz = np.stack([at(pose[:, k]) for k in range(3)], 1) / 1000.0
    q = np.array([rpy_to_quat(*p[3:]) for p in pose])
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))[:, None]                        # signo continuo antes de interpolar
    quat = np.stack([at(q[:, k]) for k in range(4)], 1)                                                  # pasos de 8 ms: lineal y normalizar alcanza
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    home = forward(meta["robot"]["home3_joints_rad"])
    q_ref = np.asarray(rpy_to_quat(*home[3:]))
    quat *= np.where(quat @ q_ref < 0, -1.0, 1.0)[:, None]
    grip = at(z["gripper"])
    order = z["command_gripper"][np.clip(np.searchsorted(z["command_stamp"], t, side="right") - 1, 0, None)]
    # la apertura ya no cambia y el brazo está quieto
    closed = (t > meta["t_close"] + 0.3) & (np.abs(grip - grip[-1]) < 2e-4) & (np.linalg.norm(xyz - xyz[-1], axis=1) < 5e-4)
    first = n - int(np.argmin(closed[::-1])) if not closed.all() else 0
    done = np.arange(n) >= first
    state = np.c_[xyz - np.array(home[:3]), quat, grip].astype(np.float32)
    action = np.c_[state[:, :7], order, done].astype(np.float32)
    cam = np.repeat(np.eye(4)[None], n, 0)
    cam[:, :3, :3], cam[:, :3, 3] = np.array([quat_to_matrix(v) for v in quat]), xyz
    cam = cam @ T_FLANGE_CAM
    g = z["grasp_pose_xyzquat"][np.clip(np.searchsorted(z["grasp_stamp"], t), 0, len(z["grasp_stamp"]) - 1)]
    arrays = {"image": z["image"][keep], "state": state, "action": action, "timestamp": t, "image_stamp": t, "pose_stamp": t, "inliers": np.zeros(n, np.int32),
              "lost": np.zeros(n, bool), "joints": np.stack([at(z["robot_joints"][:, k]) for k in range(5)], 1).astype(np.float32), "depth": z["depth"][keep],
              "cam_pose_base": cam.astype(np.float32), "grasp_pose_base": g.astype(np.float32)}
    dt, step = np.diff(t), np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    pitch_yaw = np.array([forward(j)[3:] for j in arrays["joints"][[0, -1]]])
    bad = []
    if np.abs(dt - 0.05).max() > 1e-6:
        bad.append(f"imágenes no parejas: {dt.min():.4f} a {dt.max():.4f} s")
    if done.sum() < 20 * meta.get("recorder_params", {}).get("quieto_final_s", 2.0) or not done[-1]:
        bad.append(f"done corto: {int(done.sum())} cuadros")
    if step.max() > 0.15 * 0.05 * 1.35:
        bad.append(f"salto de {1000 * step.max():.1f} mm entre cuadros")
    if not (order[0] == 0 and order[-1] < -0.005 and (np.diff(order) <= 0).all()):
        bad.append("la orden del gripper no es abrir y luego cerrar una vez")
    K = np.array(meta["camera"]["K"], float).reshape(3, 3)
    K256 = np.diag([256 / 640, 256 / 480, 1.0]) @ K
    K256[0, 2], K256[1, 2] = (K[0, 2] + 0.5) * 256 / 640 - 0.5, (K[1, 2] + 0.5) * 256 / 480 - 0.5
    env, got = meta["environment"], demo_recipe.from_episode(meta)
    selector = [float(t == env["tool"]) for t in tools]
    if env["tool"] not in tools:
        bad.append(f"{env['tool']} no está entre {tools}")
    attrs = {"source": "sim", "pose_source": "sim_joints", "xarm5_aligned": True, "frame": "link_base", "ee_frame": "xarm_tcp", "orientation_mode": "arm_plane", "relative_coordinates": True,
             "quaternion_hemisphere": "home", "home_xyz_m": list(home[:3]), "sampling_rate_hz": 20.0, "total_steps": n, "done_frames": int(done.sum()), "camera_K_256": K256.ravel().tolist(),
             "camera_K_640": K.ravel().tolist(), "camera_image_size_640": [640, 480], "cam_pose_source": "sim_joints", "cam_pose_frame": "camera_color_optical_frame in link_base (x right, y down, z forward)",
             "depth_unit_m": 0.001, "depth_scale": 1.0, "depth_scale_correction": 1.0, "support_raised": env["raise_m"] > 0.05, "support_raise_m": env["raise_m"],
             "table_z_m": CELL["celda"]["mesa"]["z_superior_m"] + env["raise_m"], "T_opt_gripper_base": T_OPT_GRIPPER.tolist(),
             "gripper_drive_closed_rad": BRIDGE["xarm_gripper_joint_closed"], "gripper_policy_closed_pos": BRIDGE["gripper_policy_closed_pos"],
             **got, "selector": selector, "others": env.get("others", []), "expert": meta["expert"], "seed": env["seed"], "environment": env, "recipe_sha256": meta.get("recipe_sha256", ""), "raw_episode": meta["episode"],
             "raw_npz_sha256": meta["npz_sha256"], "raw_git_commit": meta["git_commit"], "world_sha256": meta["world_sha256"], "world_full_sha256": meta.get("world_full_sha256", ""),
             "grasp_lift_mm": meta["lift_mm"], "validation_verdict": "OK" if not bad else "REVISAR", "audit_flags": bad}
    info = {"frames": n, "done": int(done.sum()), "visible": float(E.visible(np.c_[xyz, tilt_yaw(quat, xyz)], g[:, :3]).mean()), "vmax": float(step.max() / 0.05), **got, "seed": env["seed"],
            "raised": attrs["support_raised"], "start": (xyz[0] - np.array(home[:3])).tolist(), "grasp": g[-1, :3].tolist(), "bad": bad}
    return arrays, attrs, info, home, q_ref, pitch_yaw


def tilt_yaw(quat, xyz):
    from visuomotor_bringup.xarm5_interface import arm_azimuth, arm_plane_params
    v = np.array([arm_plane_params(q, arm_azimuth(p)) for q, p in zip(quat, xyz)])
    return np.c_[-v[:, 0], v[:, 1]]


dst = Path(a.dst)
tmp = dst.with_name(dst.stem + ".tmp.zarr")
if tmp.exists() and not a.digests:
    shutil.rmtree(tmp)
root, report, k, home, q_ref = None if a.digests else zarr.open_group(str(tmp), mode="w"), {}, 0, None, None
# El orden del selector: el de la receta con que se grabó, igual en todos los catálogos. Sin batch.json (ensayos), las herramientas que haya
orders = {tuple(json.loads((Path(r) / "batch.json").read_text())["recipe"]["tools"]) for r in a.raw if (Path(r) / "batch.json").exists()}
assert len(orders) <= 1, f"los crudos tienen distintas herramientas: {orders}"
tools = list(orders.pop()) if orders else sorted({json.loads(f.read_text())["environment"]["tool"] for r in a.raw for f in Path(r).glob("episode_*.json")})
if root is not None:
    root.attrs["tools"] = tools


def digest(v):
    v = np.ascontiguousarray(v)
    return hashlib.sha256(f"{v.dtype.str}{v.shape}".encode() + v.tobytes()).hexdigest()[:16]


def convert(js):
    """One demonstration, written in a place of its own; the main process then gives it its number."""
    meta = json.loads(js.read_text())
    npz = js.with_suffix(".npz")
    assert hashlib.sha256(npz.read_bytes()).hexdigest() == meta["npz_sha256"], f"sha256 distinto: {npz}"
    arrays, attrs, info, h, qr, _ = episode(npz, meta, tools)
    info["digests"] = {name: digest(arrays[name]) for name in ("image", "depth", "state", "action")}
    if not info["bad"] and not a.digests:
        g = zarr.open_group(str(tmp / f"{js.parent.name}.{js.stem}"), mode="w")
        for name, v in arrays.items():
            g.create_dataset(name, data=v, chunks=(1, *v.shape[1:]) if name in ("image", "state", "action", "depth") else v.shape)
        g.attrs.update({**attrs, "source_raw": js.parent.name, "digests": info["digests"]})
        back = zarr.open_group(str(tmp / f"{js.parent.name}.{js.stem}"), mode="r")
        wrong = [name for name, d in info["digests"].items() if digest(back[name][:]) != d]
        assert not wrong, f"{js}: what was written is not what was computed: {wrong}"
    return info, h, qr


files = [js for raw in map(Path, a.raw) for js in sorted(raw.glob("episode_*.json"))]
with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("fork")) as pool:
    for js, (info, h, qr) in zip(files, pool.map(convert, files, chunksize=4)):
        assert home is None or np.allclose(h, home), "crudos con distinto HOME3"
        home, q_ref = h, qr
        if info["bad"]:
            print("EXCLUIDO", js.parent.name, js.stem, info["bad"], flush=True)
            report[f"{js.parent.name}/{js.stem}"] = info
            continue
        if not a.digests:
            (tmp / f"{js.parent.name}.{js.stem}").rename(tmp / f"episode_{k}")
        report[f"episode_{k}"] = {**info, "raw": f"{js.parent.name}/{js.stem}"}
        k += 1
        if k % 200 == 0:
            print(f"   {k} de {len(files)}", flush=True)
mine = {v.get("raw", n): v["digests"] for n, v in report.items()}
if a.digests:
    a.digests.write_text(json.dumps(mine, indent=0))
    print(f"huellas de {len(mine)} demostraciones en {a.digests}; no se armó nada")
    sys.exit(0)
other = {n: d for f in a.same_as for n, d in json.loads(f.read_text()).items()}
differ = [n for n, d in other.items() if mine.get(n) != d]
if other:
    print(f"comparadas con otro equipo: {len(other)} demostraciones, {len(differ)} distintas {differ[:5]}", flush=True)
root.attrs.update({"xarm5_conversion": {"builder": "build_sim_dataset.py", "converter_version": 1, "relative_coordinates": True, "quaternion_hemisphere": "home", "quaternion_reference_xyzw": q_ref.tolist(),
                                        "orientation_mode": "arm_plane", "home_xyz_m": list(home[:3]), "home_rpy_rad": list(home[3:]), "source_raw": a.raw, "timestamp": time.time(),
                                        "note": "Simulación. HOME3 de la muñeca nueva (gripper y D435i a 18 grados): no mezclar con datos de la muñeca anterior sin revisar la home."}})
ok = [v for v in report.values() if not v["bad"]]
q = lambda key: np.percentile([v[key] for v in ok], [5, 50, 95]).round(3).tolist()
print(f"{k} episodios, {sum(v['frames'] for v in ok)} cuadros | cuadros p5/50/95 {q('frames')} | done {q('done')} | a la vista {q('visible')} | velocidad máx {q('vmax')} m/s", flush=True)
for key in ("tool", "tools_on_table", "scene", "table", "lighting", "aruco_1", "aruco_2"):
    print("  ", key, {str(x): sum(v[key] == x for v in ok) for x in sorted({v[key] for v in ok}, key=str)})
from verify_training_dataset import training_check  # noqa: E402  (la misma prueba de carga y de un paso que los datasets reales)

tr = training_check(str(tmp), [f"episode_{i}" for i in range(k)], a.forward, 8)
print("   entrenamiento:", {x: tr[x] for x in ("windows", "action_offset", "batch_shapes", "forward_backward") if x in tr}, flush=True)
good = k > 0 and not differ and (not a.forward or tr["forward_backward"]["finite"])
if not good:
    sys.exit(f"no pasa la verificación: queda en {tmp}")
if dst.exists():
    shutil.rmtree(dst)
tmp.rename(dst)
dst.with_name(dst.stem + "_report.json").write_text(json.dumps({"episodes": report, "training": tr}, indent=1, default=str))
rows = [{"name": n, **{x: v[x] for x in ("raw", "tool", "tools_on_table", "scene", "table", "lighting", "seed", "frames", "done")}} for n, v in report.items() if not v["bad"]]
val = validation_split.choose(rows)
with open(dst.with_name(dst.stem + "_episodes.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, [*rows[0], "val"])
    w.writeheader()
    w.writerows({**r, "val": int(r["name"] in set(val))} for r in rows)
dst.with_name(dst.stem + "_val_episodes.json").write_text(json.dumps({"val_episodes": val, "dataset": dst.name, "rule": "validation_split.py: a tenth of each catalogue, and both recordings of a scene on the same side"}, indent=1))
print(f"escrito {dst}: {k - len(val)} para entrenar y {len(val)} para validar", flush=True)
