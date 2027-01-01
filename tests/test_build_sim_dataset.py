"""Del experto al dataset sin abrir el simulador: un episodio numérico pasa por demo_writer.py y build_sim_dataset.py igual que uno grabado.

Comprueba sobre todo el final: desde que la garra empieza a cerrar el brazo no se mueve, y ``done`` espera a que la garra termine.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")
pytest.importorskip("cv2")
REPO = Path(__file__).resolve().parents[1]
CELDA = REPO / "tools/sim/celda_xarm5"
sys.path[:0] = [str(CELDA), str(REPO / "visuomotor_bringup/visuomotor_bringup")]
import ensayo_numerico as N  # noqa: E402

E, P = N.E, N.P
ALL = ["fruit_picker", "fruit_shears", "pruning_shears", "sickle", "sprayer"]            # el orden del selector
CERRADA, APERTURA = 0.7, {"fruit_picker": -0.0061, "pruning_shears": -0.0084}      # rad de la garra cerrada (da igual el valor) y dónde se detiene sobre cada herramienta


def sujecion(tool):
    if tool == "fruit_picker":                                                  # atravesado y rodado 7 grados
        t = np.radians(7)
        return {"xyz_m": [0.55, 0.0, 0.060], "close_deg": 0.0, "axis": [0.0, 1.0, 0.0], "table_m": E.MESA, "facing": [float(np.sin(t)), 0.0, -float(np.cos(t))],
                "flange_m": 0.170}
    return {"xyz_m": [0.55, 0.05, 0.030], "close_deg": 90.0, "axis": [1.0, 0.0, 0.0], "table_m": E.MESA, "facing": None, "flange_m": None}


def grabar(tmp, i, tool, corto_s=0.0):
    """Lo que hace record_demos.demo(), con el brazo perfecto y la garra a velocidad constante. Deja la carpeta que espera demo_writer.py."""
    caja, k = N.Caja(), 0
    puente = N.Bridge(N.PUENTE, P["limites"], caja)
    caja.reset(list(puente.home), 0.0)
    puente.arm()
    s, garra, robot, orders, grasps, t_img = sujecion(tool), 0.0, [], [], [], []
    cmd, experto, p = N.flange(caja.meas_q), E.Campo(), np.array(s["xyz_m"])

    def orden(q, cerrar):
        nonlocal k, garra
        puente.target = (np.array(q[:3]), N.quat_of(q))
        orders.append((k / N.FISICA, *q[:3], *N.quat_of(q), -0.01 if cerrar else 0.0))
        grasps.append((k / N.FISICA, *p, 0.0, 0.0, 0.0, 1.0))
        for _ in range(N.FISICA // N.FPS):
            if k % round(N.FISICA / puente.hz) == 0:
                puente.tick()
            caja.step(1 / N.FISICA)
            k += 1
            garra = max(garra - 0.01 / 0.8 / N.FISICA, APERTURA[tool]) if cerrar else 0.0
            robot.append((k / N.FISICA, *caja.meas_q, garra / -0.01 * CERRADA))
        t_img.append(k / N.FISICA)
        assert not caja.err

    for _ in range(6):
        orden(cmd, False)
    for _ in range(400):
        cmd, listo = experto.step(cmd, E.meta(s, cmd[4]), p)
        orden(cmd, False)
        if listo:
            break
    assert listo
    for _ in range(int(P["antes_de_cerrar_s"] * N.FPS)):
        orden(cmd, False)
    t_cierre = k / N.FISICA
    for _ in range(int((P["cierre_s"] + P["quieto_final_s"] - corto_s) * N.FPS)):
        orden(cmd, True)
    d = tmp / f"episode_{i:05d}"
    d.mkdir()
    n = len(t_img)
    for nombre, v in (("robot", robot), ("orders", orders), ("grasps", grasps), ("t", t_img)):
        np.save(d / f"{nombre}.npy", np.array(v, float))
    ramp = np.arange(64)[None, None, :, None] * 3 + np.arange(n)[:, None, None, None] % 40 + 10             # pictures with something in them, and another one each time
    np.save(d / "color.npy", np.broadcast_to(ramp, (n, 48, 64, 3)).astype(np.uint8))
    np.save(d / "depth.npy", np.full((n, 48, 64), 400, np.uint16))
    (d / "meta.json").write_text(json.dumps({
        "episode": d.name, "demo": i, "expert": "campo", "t_close": t_cierre, "gripper_closed_rad": CERRADA, "lift_mm": 40.0, "world_sha256": "", "git_commit": "", "recorder_params": P,
        "camera": {"image_size": 256, "jpeg_quality": 95, "K": [E.FX, 0, E.CX, 0, E.FY, E.CY, 0, 0, 1]}, "robot": {"home3_joints_rad": list(puente.home)},
        "environment": {"tool": tool, "scene": "real_table", "seed": i, "raise_m": 0.0, "rest_pose": 0, "others": [{"tool": t, "xy": [0.7, 0.1], "yaw": 0.0} for t in ALL if t != tool] if i % 2 else [],
                        "conditions": {"lighting": "normal", "aruco": ["uncovered", "covered"], "aruco_cover": [None, "cloth"]}}}))
    return d


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    base = tmp_path_factory.mktemp("sim")
    crudo, paso = base / "crudo", base / "paso"
    crudo.mkdir()
    paso.mkdir()
    tools = ["fruit_picker", "pruning_shears"]
    rutas = "".join(f"{grabar(paso, i, t)}\n" for i, t in enumerate(tools))
    r = subprocess.run([sys.executable, str(CELDA / "demo_writer.py"), str(crudo)], input=rutas, capture_output=True, text=True)
    assert r.stdout.count("ok ") == 2, r.stdout + r.stderr[-1500:]
    (crudo / "batch.json").write_text(json.dumps({"recipe": {"tools": ALL}}))
    dst = base / "sim_xarm5.zarr"
    r = subprocess.run([sys.executable, str(CELDA / "build_sim_dataset.py"), str(dst), str(crudo)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and "EXCLUIDO" not in r.stdout, r.stdout + r.stderr[-2500:]
    g = zarr.open_group(str(dst), mode="r")
    return {"base": base, **{t: (g[f"episode_{i}"]["state"][:], g[f"episode_{i}"]["action"][:], dict(g[f"episode_{i}"].attrs)) for i, t in enumerate(tools)}}


@pytest.mark.parametrize("tool", ["fruit_picker", "pruning_shears"])
def test_termino_con_la_garra_cerrada_y_el_brazo_quieto(dataset, tool):
    state, action, attrs = dataset[tool]
    done, cierra = int(np.argmax(action[:, 8] > 0.5)), int(np.argmax(action[:, 7] < -0.005))
    assert attrs["tool"] == tool and attrs["validation_verdict"] == "OK" and attrs["selector"] == [float(t == tool) for t in ALL]
    assert (attrs["tools_on_table"], len(attrs["others"])) == (("one", 0) if tool == "fruit_picker" else ("all", 4))      # dónde está cada una, para la ayuda 3D
    assert state.shape[1] == 8                                                              # el selector no entra en el estado
    assert (attrs["scene"], attrs["table"], attrs["lighting"], attrs["aruco_2"], attrs["aruco_2_cover"]) == ("real_table", "low", "normal", "covered", "cloth")
    assert 0 < cierra < done and np.all(np.diff(action[:, 8]) >= 0) and action[done:, 8].sum() >= 40      # 2 s
    assert np.abs(state[done:, 7] - state[-1, 7]).max() < 2.5e-4                           # la garra ya no se mueve
    assert np.linalg.norm(state[cierra:, :3] - state[-1, :3], axis=1).max() < 6e-4         # y el brazo está quieto desde que empezó a cerrar
    assert state[cierra - 1, 7] == pytest.approx(0.0, abs=1e-6)                            # viaja abierta del todo


@pytest.mark.parametrize("tool", ["fruit_picker", "pruning_shears"])
def test_la_orden_del_brazo_no_cambia_al_cerrar(dataset, tool):
    """Pedido del usuario (2026-12-31): nada de empujones mientras la garra cierra. En las acciones que aprende la política tampoco."""
    _, action, _ = dataset[tool]
    cierra = int(np.argmax(action[:, 7] < -0.005))
    assert np.linalg.norm(action[cierra:, :3] - action[cierra, :3], axis=1).max() < 6e-4


def test_un_final_corto_queda_afuera(tmp_path):
    """Con menos de 2 s de garra cerrada y brazo quieto, la demostración no entra: es la señal de término que aprende el modelo."""
    crudo, paso = tmp_path / "crudo", tmp_path / "paso"
    crudo.mkdir()
    paso.mkdir()
    rutas = f"{grabar(paso, 0, 'pruning_shears')}\n{grabar(paso, 1, 'pruning_shears', corto_s=0.9)}\n"
    subprocess.run([sys.executable, str(CELDA / "demo_writer.py"), str(crudo)], input=rutas, capture_output=True, text=True, check=True)
    r = subprocess.run([sys.executable, str(CELDA / "build_sim_dataset.py"), str(tmp_path / "x.zarr"), str(crudo)], capture_output=True, text=True, cwd=REPO)
    assert r.stdout.count("EXCLUIDO") == 1 and "done corto" in r.stdout, r.stdout + r.stderr[-1500:]


def test_a_light_copy_gives_the_same_dataset(dataset, tmp_path):
    """Without the 640 x 480 pictures (light_copy.py), what travels to the computer that trains gives the same arrays."""
    crudo, out = dataset["base"] / "crudo", tmp_path / "light"
    for _ in range(2):                                                         # the second time there is nothing left to copy
        r = subprocess.run([sys.executable, str(CELDA / "light_copy.py"), str(out), str(crudo)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    assert "0 copied now, 2 in all" in r.stdout
    z = np.load(out / "crudo/episode_00000.npz")
    assert "color_jpeg" not in z.files and "image" in z.files and "depth" in z.files
    dst = tmp_path / "light_xarm5.zarr"
    r = subprocess.run([sys.executable, str(CELDA / "build_sim_dataset.py"), str(dst), str(out / "crudo")], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr[-1500:]
    a, b = zarr.open_group(str(dataset["base"] / "sim_xarm5.zarr"), mode="r"), zarr.open_group(str(dst), mode="r")
    for e in ("episode_0", "episode_1"):
        assert sorted(a[e].array_keys()) == sorted(b[e].array_keys()) and all(np.array_equal(a[e][k][:], b[e][k][:]) for k in a[e].array_keys())


def test_two_computers_build_the_same(dataset, tmp_path):
    """--digests on one computer and --same-as on the other: identical passes, and a single changed number does not."""
    raw, d = str(dataset["base"] / "crudo"), tmp_path / "digests.json"
    run = lambda *x: subprocess.run([sys.executable, str(CELDA / "build_sim_dataset.py"), *map(str, x)], capture_output=True, text=True, cwd=REPO)
    dst = tmp_path / "other_xarm5.zarr"
    r = run(dst, raw, "--digests", d)
    assert r.returncode == 0 and not dst.exists() and len(json.loads(d.read_text())) == 2, r.stdout + r.stderr[-800:]
    r = run(dst, raw, "--same-as", d)
    assert r.returncode == 0 and "2 demostraciones, 0 distintas" in r.stdout, r.stdout + r.stderr[-800:]
    m = json.loads(d.read_text())
    m[next(iter(m))]["state"] = "0" * 16
    d.write_text(json.dumps(m))
    r = run(tmp_path / "third_xarm5.zarr", raw, "--same-as", d)
    assert r.returncode != 0 and "1 distintas" in r.stdout and not (tmp_path / "third_xarm5.zarr").exists()


def test_the_last_check_finds_a_changed_image(dataset, tmp_path):
    """check_dataset.py reads from disk: a good copy passes, and one with a single changed pixel, or a scene on both sides, does not."""
    import shutil
    src, dst = dataset["base"] / "sim_xarm5.zarr", tmp_path / "copy_xarm5.zarr"
    shutil.copytree(src, dst)
    val = lambda names: (tmp_path / "copy_xarm5_val_episodes.json").write_text(json.dumps({"val_episodes": names}))
    run = lambda: subprocess.run([sys.executable, str(CELDA / "check_dataset.py"), str(dst), "--jobs", "2"], capture_output=True, text=True, cwd=REPO)
    val(["episode_1"])
    r = run()
    assert r.returncode == 0 and "READY TO TRAIN" in r.stdout, r.stdout + r.stderr[-800:]
    g = zarr.open_group(str(dst), mode="a")
    was = g["episode_0"]["image"][5]
    now = was.copy()
    now[10, 10, 0] ^= 1
    g["episode_0"]["image"][5] = now
    r = run()
    assert r.returncode == 1 and "is not what was computed: ['image']" in r.stdout
    g["episode_0"]["image"][5] = was
    for e in ("episode_0", "episode_1"):
        g[e].attrs["seed"] = 7
    r = run()
    assert r.returncode == 1 and "both sides" in r.stdout
