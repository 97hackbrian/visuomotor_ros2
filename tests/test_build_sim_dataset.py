"""Del experto al dataset sin abrir el simulador: un episodio numérico pasa por demo_writer.py y build_sim_dataset.py igual que uno grabado.

Comprueba sobre todo la señal de término: con el recolector la garra empieza a cerrar antes de terminar de bajar, y ``done`` tiene que esperar a las dos cosas.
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
CERRADA, APERTURA = 0.7, {"recolector": -0.0061, "tijera_poda": -0.0084}      # rad de la garra cerrada (da igual el valor) y dónde se detiene sobre cada herramienta


def sujecion(tool):
    if tool == "recolector":                                                  # atravesado y rodado 7 grados
        t = np.radians(7)
        return {"xyz_m": [0.55, 0.0, 0.060], "cierre_deg": 0.0, "eje": [0.0, 1.0, 0.0], "mesa_m": E.MESA, "mira": [float(np.sin(t)), 0.0, -float(np.cos(t))],
                "brida_m": 0.176, "brida_cerrada_m": 0.162}
    return {"xyz_m": [0.55, 0.05, 0.030], "cierre_deg": 90.0, "eje": [1.0, 0.0, 0.0], "mesa_m": E.MESA, "mira": None, "brida_m": None, "brida_cerrada_m": None}


def grabar(tmp, i, tool):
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
        cmd, listo = experto.step(cmd, E.metas(s, cmd[4])[0], p)
        orden(cmd, False)
        if listo:
            break
    assert listo
    for _ in range(int(P["antes_de_cerrar_s"] * N.FPS)):
        orden(cmd, False)
    t_cierre, cierre = k / N.FISICA, E.Cierre(cmd, E.metas(s, cmd[4]))
    for _ in range(int((P["cierre_s"] + P["quieto_final_s"]) * N.FPS)):
        orden(cierre.step(garra), True)
    d = tmp / f"episode_{i:05d}"
    d.mkdir()
    n = len(t_img)
    for nombre, v in (("robot", robot), ("orders", orders), ("grasps", grasps), ("t", t_img)):
        np.save(d / f"{nombre}.npy", np.array(v, float))
    np.save(d / "color.npy", np.full((n, 48, 64, 3), 128, np.uint8))
    np.save(d / "depth.npy", np.full((n, 48, 64), 400, np.uint16))
    (d / "meta.json").write_text(json.dumps({
        "episode": d.name, "experto": "campo", "t_cierre": t_cierre, "garra_cerrada_rad": CERRADA, "subio_mm": 40.0, "mundo_sha256": "", "git_commit": "", "parametros": P,
        "camera": {"image_size": 256, "K": [E.FX, 0, E.CX, 0, E.FY, E.CY, 0, 0, 1]}, "robot": {"home3_joints_rad": list(puente.home)},
        "ambiente": {"herramienta": tool, "escenario": "mesa_real", "nivel": 0, "semilla": i, "elevacion_m": 0.0}}))
    return d


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    base = tmp_path_factory.mktemp("sim")
    crudo, paso = base / "crudo", base / "paso"
    crudo.mkdir()
    paso.mkdir()
    tools = ["recolector", "tijera_poda"]
    rutas = "".join(f"{grabar(paso, i, t)}\n" for i, t in enumerate(tools))
    r = subprocess.run([sys.executable, str(CELDA / "demo_writer.py"), str(crudo)], input=rutas, capture_output=True, text=True)
    assert r.stdout.count("ok ") == 2, r.stdout + r.stderr[-1500:]
    dst = base / "sim_xarm5.zarr"
    r = subprocess.run([sys.executable, str(CELDA / "build_sim_dataset.py"), str(dst), str(crudo)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and "EXCLUIDO" not in r.stdout, r.stdout + r.stderr[-2500:]
    g = zarr.open_group(str(dst), mode="r")
    return {t: (g[f"episode_{i}"]["state"][:], g[f"episode_{i}"]["action"][:], dict(g[f"episode_{i}"].attrs)) for i, t in enumerate(tools)}


@pytest.mark.parametrize("tool", ["recolector", "tijera_poda"])
def test_termino_con_la_garra_cerrada_y_el_brazo_quieto(dataset, tool):
    state, action, attrs = dataset[tool]
    done, cierra = int(np.argmax(action[:, 8] > 0.5)), int(np.argmax(action[:, 7] < -0.005))
    assert attrs["tool"] == tool and attrs["validation_verdict"] == "OK"
    assert 0 < cierra < done and np.all(np.diff(action[:, 8]) >= 0) and action[done:, 8].sum() >= 30
    assert np.abs(state[done:, 7] - state[-1, 7]).max() < 2.5e-4                           # la garra ya no se mueve
    assert np.linalg.norm(state[done:, :3] - state[-1, :3], axis=1).max() < 6e-4           # ni el brazo
    assert state[cierra - 1, 7] == pytest.approx(0.0, abs=1e-6)                            # viaja abierta del todo


def test_el_recolector_termina_de_bajar_mientras_cierra(dataset):
    baja = {}
    for tool, (state, action, _) in dataset.items():
        cierra = int(np.argmax(action[:, 7] < -0.005))
        baja[tool] = 1000 * float(np.linalg.norm(state[-1, :3] - state[cierra, :3]))
    assert 12.0 < baja["recolector"] < 15.0
    assert baja["tijera_poda"] < 1.0
