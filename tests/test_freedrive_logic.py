"""Pruebas de la lógica pura del recolector Free-Drive (visuomotor_bringup/freedrive_logic.py), sin ROS.

Ejecutar:  python3 -m pytest tests/test_freedrive_logic.py -q   (compatible con Python 3.8 / pytest 4.6)
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visuomotor_bringup"))
sys.path.insert(0, str(ROOT / "visuomotor_data_collection"))

from visuomotor_bringup import freedrive_logic as fl  # noqa: E402
from visuomotor_bringup.xarm5_interface import from_robot_pose, rpy_to_quat  # noqa: E402

BRIDGE_YAML = ROOT / "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml"
HOME3_POSE = [150.09, 0.0, 750.0, 3.10176, -0.42961, -0.01136]
HOME3_JOINTS = [-0.03414, -0.73289, -1.61376, 1.91852, -0.00825]
PARAMS = {
    "analysis_rate_hz": 20.0, "auto_stop_hold_s": 2.5, "min_hold_s": 2.0, "min_travel_m": 0.10,
    "static_speed_m_s": 0.02, "static_window_s": 0.5, "static_ang_speed_rad_s": 0.05, "speed_warn_m_s": 0.15,
    "joint_warn_margin_rad": 0.25, "robot_gap_problem_s": 0.1, "camera_gap_problem_s": 0.2,
}


# ------------------------------------------------------------------ copias idénticas a vo_episode_logic
def test_copias_identicas_a_vo_episode_logic():
    vo = pytest.importorskip("visuomotor_data_collection.vo_episode_logic")
    rng = np.random.RandomState(3)
    for _ in range(5):
        n = int(rng.randint(30, 200))
        p = np.cumsum(rng.randn(n, 3) * 0.003, axis=0)
        p[n // 2:] = p[n // 2]                                  # tramo final quieto
        for win in (0.3, 0.5):
            assert np.array_equal(fl.smoothed_speeds(p, 20.0, win), vo.smoothed_speeds(p, 20.0, win))
            assert fl.detect_hold_start(p, 20.0, 0.02, win) == vo.detect_hold_start(p, 20.0, 0.02, win)
            assert fl.trailing_static_s(p, 20.0, 0.02, win) == vo.trailing_static_s(p, 20.0, 0.02, win)
        assert fl.max_travel(p) == vo.max_travel(p)
        assert (fl.auto_save_ready(p, 20.0, 0.1, 2.0, 0.0, 0.02, 0.5)
                == vo.auto_save_ready(p, 20.0, 0.1, 2.0, 0.0, 0.02, 0.5))


def test_programa_identico_a_vo_schedule():
    vs = pytest.importorskip("visuomotor_data_collection.vo_schedule")
    for y in (0, 45, -45, 90, -90, 180, -180, 135):
        assert fl.yaw_words(y) == vs.yaw_words(y)


# ------------------------------------------------------------------ pose
def test_conversion_de_pose_igual_al_puente():
    xyz, quat = fl.tcp_from_pose_mm_rad(HOME3_POSE)
    xyz_ref, rpy = from_robot_pose(HOME3_POSE)
    assert np.allclose(xyz, xyz_ref) and np.allclose(quat, rpy_to_quat(*rpy))
    arr = np.array([HOME3_POSE, [200.0, 10.0, 500.0, math.pi, 0.0, 0.5]])
    xs, qs = fl.tcp_arrays(arr)
    assert xs.shape == (2, 3) and qs.shape == (2, 4)
    assert np.allclose(xs[0], xyz) and np.allclose(qs[0], quat)


def test_resample_uniform():
    t = np.array([0.0, 0.1, 0.35, 1.0])
    v = np.stack([t * 2, t * 0 + 1], axis=1)
    tg, vg = fl.resample_uniform(t, v, 10.0)
    assert np.allclose(tg, np.arange(11) / 10.0)
    assert np.allclose(vg[:, 0], 2 * tg) and np.allclose(vg[:, 1], 1.0)


def test_onset_y_velocidad_angular():
    p = np.zeros((50, 3))
    p[20:, 0] = np.arange(30) * 0.002
    assert fl.onset_index(p, 0.01) == 20 + 6
    assert fl.onset_index(np.zeros((10, 3))) is None
    q = np.array([[0, 0, math.sin(a / 2), math.cos(a / 2)] for a in np.linspace(0, 1.0, 21)])
    w = fl.angular_speeds(q, 20.0, 0.5)
    assert np.allclose(w[5:-5], 1.0, atol=1e-6)               # 1 rad en 1 s


# ------------------------------------------------------------------ auto_stop_ready
def _traj(move_s=2.0, hold_s=3.0, rate=100.0, dist=0.2, yaw_during_hold=0.0, start_hold_s=0.0):
    t = np.arange(0, start_hold_s + move_s + hold_s, 1.0 / rate)
    s = np.clip((t - start_hold_s) / move_s, 0.0, 1.0)
    s = 3 * s ** 2 - 2 * s ** 3
    xyz = np.stack([0.15 + dist * s, 0.0 * s, 0.7 - 0.0 * s], axis=1)
    ang = np.where(t > start_hold_s + move_s, yaw_during_hold * (t - start_hold_s - move_s), 0.0)
    quat = np.stack([0 * t, 0 * t, np.sin(ang / 2), np.cos(ang / 2)], axis=1)
    return t, xyz, quat


def test_auto_stop_ready_quietud():
    t, xyz, quat = _traj()
    ok, info = fl.auto_stop_ready(t, xyz, quat, PARAMS)
    assert ok and info["travel_m"] > 0.19 and info["static_s"] >= 2.5
    # aún no lleva 2,5 s quieto
    n = int(np.searchsorted(t, 2.0 + 1.5))
    assert not fl.auto_stop_ready(t[:n], xyz[:n], quat[:n], PARAMS)[0]


def test_auto_stop_no_dispara_con_recorrido_corto_o_inicio_quieto():
    t, xyz, quat = _traj(dist=0.05)
    assert not fl.auto_stop_ready(t, xyz, quat, PARAMS)[0]
    t, xyz, quat = _traj(dist=0.0, move_s=1.0, hold_s=1.0, start_hold_s=4.0)    # quieto desde el inicio
    assert not fl.auto_stop_ready(t, xyz, quat, PARAMS)[0]


def test_auto_stop_exige_giro_quieto():
    t, xyz, quat = _traj(yaw_during_hold=0.5)                 # posición quieta pero gira 0,5 rad/s
    assert not fl.auto_stop_ready(t, xyz, quat, PARAMS)[0]
    t, xyz, quat = _traj(yaw_during_hold=0.0)
    assert fl.auto_stop_ready(t, xyz, quat, PARAMS)[0]


# ------------------------------------------------------------------ límites del puente
def test_load_bridge_limits_contra_yaml_real():
    import yaml
    params = yaml.safe_load(BRIDGE_YAML.read_text())["xarm5_bridge"]["ros__parameters"]
    lim = fl.load_bridge_limits(BRIDGE_YAML)
    w = lim.workspace
    assert (w.x_min, w.x_max, w.y_min, w.y_max, w.z_min, w.z_max) == (
        params["workspace_x_min"], params["workspace_x_max"], params["workspace_y_min"], params["workspace_y_max"],
        params["workspace_z_min"], params["workspace_z_max"])
    assert w.max_radius_xy == params["workspace_max_radius_xy"]
    assert lim.reach.max_reach == params["workspace_max_reach_m"] and lim.reach.min_reach == params["workspace_min_reach_m"]
    assert (lim.pitch_min, lim.pitch_max) == (params["arm_plane_pitch_min"], params["arm_plane_pitch_max"])
    assert (lim.yaw_min, lim.yaw_max) == (params["yaw_min"], params["yaw_max"])
    assert lim.home3_joints == pytest.approx(params["home3_joints_rad"])
    assert lim.home3_joints == pytest.approx(HOME3_JOINTS)
    assert lim.joint_lower == pytest.approx(params["joint_lower_limits_rad"])
    assert lim.joint_margin == params["joint_limit_margin_rad"] and lim.dof == 5
    assert lim.free_drive["heartbeat_timeout_s"] >= 0.0
    assert isinstance(lim.as_dict(), dict)


def test_load_bridge_limits_defaults(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("xarm5_bridge:\n  ros__parameters:\n    dof: 5\n")
    lim = fl.load_bridge_limits(f)
    assert lim.workspace.x_max == 0.55 and lim.free_drive["heartbeat_topic"] == "/xarm5_freedrive/heartbeat"
    assert lim.free_drive["max_duration_s"] == 180.0 and lim.free_drive["enabled"] is False


# ------------------------------------------------------------------ advertencias y QC
@pytest.fixture(scope="module")
def limits():
    return fl.load_bridge_limits(BRIDGE_YAML)


def test_sample_warnings(limits):
    xyz, quat = fl.tcp_from_pose_mm_rad(HOME3_POSE)
    assert fl.sample_warnings(xyz, quat, HOME3_JOINTS, limits, 0.25) == []
    assert "box" in fl.sample_warnings([0.9, 0.0, 0.3], quat, HOME3_JOINTS, limits, 0.25)
    near = list(HOME3_JOINTS)
    near[1] = limits.joint_upper[1] - 0.05
    assert "joint_J2" in fl.sample_warnings(xyz, quat, near, limits, 0.25)
    tilted = rpy_to_quat(math.pi, 1.5, 0.0)
    assert "pitch" in fl.sample_warnings([0.3, 0.0, 0.4], tilted, HOME3_JOINTS, limits, 0.25)


def _episode(limits, n_img_rate=30.0, hold_s=3.0, mode=2, gap_at=None, end_xyz=None, dur_move=2.0):
    t, xyz, quat = _traj(move_s=dur_move, hold_s=hold_s, dist=0.2)
    xyz = xyz.copy()
    if end_xyz is not None:
        xyz[-int(hold_s * 100):] = end_xyz
    n = len(t)
    pose = np.zeros((n, 6))
    pose[:, :3] = xyz * 1000.0
    pose[:, 3] = math.pi
    keep = np.ones(n, bool)
    if gap_at is not None:
        keep[gap_at:gap_at + 20] = False                        # hueco de 0,2 s
    t0 = 1000.0
    ti = np.arange(0, t[-1], 1.0 / n_img_rate)
    return {
        "robot_stamp": (t0 + t)[keep], "robot_recv": (t0 + t)[keep], "robot_pose": pose[keep],
        "robot_joints": np.tile(HOME3_JOINTS, (int(keep.sum()), 1)),
        "robot_mode": np.full(int(keep.sum()), mode, np.int16), "robot_err": np.zeros(int(keep.sum()), np.int16),
        "image_stamp": t0 + ti, "image_recv": t0 + ti, "depth_stamp": t0 + ti, "stop_reason": "auto_hold",
    }


def test_episode_qc_ok(limits):
    qc = fl.episode_qc(_episode(limits), PARAMS, limits)
    assert qc["ok"], qc["problems"]
    m = qc["metrics"]
    assert m["travel_m"] > 0.19 and m["final_static_s"] >= 2.5 and m["n_images"] > 100 and m["duration_s"] > 4.9


def test_episode_qc_problemas(limits):
    rec = _episode(limits)
    rec["stop_reason"] = "timeout"
    assert any("stop_reason" in p for p in fl.episode_qc(rec, PARAMS, limits)["problems"])
    assert any("modo" in p for p in fl.episode_qc(_episode(limits, mode=1), PARAMS, limits)["problems"])
    assert any("hueco del robot" in p for p in fl.episode_qc(_episode(limits, gap_at=250), PARAMS, limits)["problems"])
    assert any("hueco de cámara" in p for p in fl.episode_qc(_episode(limits, n_img_rate=4.0), PARAMS, limits)["problems"])
    assert any("quieto" in p for p in fl.episode_qc(_episode(limits, hold_s=1.0), PARAMS, limits)["problems"])
    assert any("pose final" in p for p in
               fl.episode_qc(_episode(limits, end_xyz=[0.9, 0.0, 0.3]), PARAMS, limits)["problems"])
    short = _episode(limits)
    short["robot_pose"][:, 0] = 150.0                             # sin recorrido
    assert any("recorrido" in p for p in fl.episode_qc(short, PARAMS, limits)["problems"])


def test_episode_qc_advertencias(limits):
    rec = _episode(limits, dur_move=0.5)                         # 0,2 m en 0,5 s: rápido
    qc = fl.episode_qc(rec, PARAMS, limits)
    assert any("velocidad" in w for w in qc["warnings"])
    rec = _episode(limits)
    rec["robot_joints"][:50, 1] = limits.joint_upper[1] - 0.05
    assert any("joint_J2" in w for w in fl.episode_qc(rec, PARAMS, limits)["warnings"])


# ------------------------------------------------------------------ programa
SCHEDULE = "index,cell,yaw_deg,rep,description,platform_cm\n0,5,90,0,a,0\n1,4,180,0,b,5.5\n2,1,0,0,c,0\n3,3,-45,0,d,0\n"


def test_programa(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text(SCHEDULE)
    sch = fl.load_schedule(f)
    assert [e["index"] for e in sch] == [0, 1, 2, 3] and isinstance(sch[0]["cell"], int)
    assert sch[0]["yaw_deg"] == 90.0 and sch[1]["platform_cm"] == 5.5 and sch[1]["description"] == "b"
    assert fl.episode_label(5, 90) == "c5 +90" and fl.episode_label(4, 180) == "c4 180"
    assert fl.episode_label(4, -180) == "c4 180" and fl.episode_label(1, 0) == "c1 0"
    assert fl.episode_label(3, -45) == "c3 -45"
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "episode_0000.json").write_text(json.dumps({"schedule": {"index": 0}}))
    (ds / "episode_0001.json").write_text(json.dumps({"schedule": None}))
    (ds / "episode_0002.json").write_text("{roto")
    assert fl.done_schedule_indices(ds) == {0}
    assert fl.next_schedule_entry(sch, {0}, set())["index"] == 1
    assert fl.next_schedule_entry(sch, {0}, {1})["index"] == 2
    assert fl.next_schedule_entry(sch, {0, 1, 2, 3}, set()) is None


# ------------------------------------------------------------------ archivos
def test_write_episode(tmp_path):
    ds = tmp_path / "ds"
    assert fl.next_episode_index(ds) == 0 and fl.episode_stem(7) == "episode_0007"
    arrays = {"a": np.arange(10, dtype=np.float64), "b": np.zeros((2, 3), np.uint8)}
    npz, sha, size = fl.write_episode(ds, fl.episode_stem(0), arrays, {"x": np.float64(1.5), "dataset": "d"})
    assert npz.exists() and size == npz.stat().st_size
    assert hashlib.sha256(npz.read_bytes()).hexdigest() == sha
    assert (ds / "episode_0000.sha256").read_text() == "%s  episode_0000.npz\n" % sha
    meta = json.loads((ds / "episode_0000.json").read_text())
    assert meta["npz_sha256"] == sha and meta["npz_bytes"] == size and meta["x"] == 1.5
    assert (npz.stat().st_mode & 0o777) == 0o644
    assert list(np.load(str(npz))["a"]) == list(range(10))
    assert not [p for p in ds.iterdir() if p.name.endswith(".tmp")]
    assert fl.next_episode_index(ds) == 1
    fl.write_episode(ds, fl.episode_stem(5), arrays, {})
    assert fl.next_episode_index(ds) == 6
    assert fl.free_disk_gb(tmp_path / "no_existe" / "x") > 0.0


# ------------------------------------------------------------------ bloqueo por dataset
def test_bloqueo_por_dataset(tmp_path):
    ds = tmp_path / "ds"
    fd = fl.acquire_dataset_lock(ds)
    try:
        text = (ds / fl.LOCK_NAME).read_text()
        assert "pid=%d" % os.getpid() in text and "host=" in text and "time=" in text
        with pytest.raises(fl.DatasetLocked) as exc:
            fl.acquire_dataset_lock(ds)                         # segundo intento (otro descriptor): falla
        assert exc.value.pid == os.getpid()
    finally:
        fl.release_dataset_lock(fd)
    assert (ds / fl.LOCK_NAME).exists()                         # no se borra
    fd2 = fl.acquire_dataset_lock(ds)                           # tras soltarlo, vuelve a funcionar
    fl.release_dataset_lock(fd2)


# ------------------------------------------------------------------ código de tiempo de la cámara falsa
def test_timecode_roundtrip():
    cv2 = pytest.importorskip("cv2")
    import importlib.util
    spec = importlib.util.spec_from_file_location("fake_cam", str(ROOT / "tools/xarm5/freedrive/fake_d435i_camera.py"))
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except ImportError:
        pytest.skip("sin rclpy/sensor_msgs")
    rng = np.random.RandomState(0)
    for idx in (0, 1, 255, 12345, 65535):
        img = rng.randint(0, 255, (480, 640, 3)).astype(np.uint8)
        small = cv2.resize(mod.encode_timecode(img, idx), (256, 256), interpolation=cv2.INTER_AREA)
        assert mod.decode_timecode(small) == idx


def test_qc_huecos_por_sellos_y_atraso_solo_advertencia(limits):
    rec = _episode(limits)
    rec["image_recv"] = rec["image_recv"].copy()
    rec["image_recv"][20:] += 0.5                              # el recolector se atrasó, los sellos están completos
    qc = fl.episode_qc(rec, PARAMS, limits)
    assert qc["ok"], qc["problems"]
    assert any("se atrasó" in w for w in qc["warnings"])
    assert qc["metrics"]["max_camera_recv_gap_s"] > 0.4 and qc["metrics"]["max_camera_gap_s"] < 0.1
    assert "max_robot_recv_gap_s" in qc["metrics"] and "max_depth_gap_s" in qc["metrics"]
    rec = _episode(limits)
    rec["depth_stamp"] = np.array([rec["depth_stamp"][0], rec["depth_stamp"][-1]])
    qc = fl.episode_qc(rec, PARAMS, limits)
    assert qc["ok"] and any("profundidad" in w for w in qc["warnings"])


# ---------------------------------------------------------------------------------------------------------------------
# Frenos y entrada al modo libre
# ---------------------------------------------------------------------------------------------------------------------
def test_brakes_ok_y_texto():
    assert fl.brakes_ok(0b11111, 0b11111, 5)
    assert fl.brakes_ok(0b111111, 0b11111, 5)          # bits de más (gripper) no cuentan
    assert not fl.brakes_ok(0b11011, 0b11111, 5)       # freno puesto en J3
    assert not fl.brakes_ok(0b11111, 0b11110, 5)       # motor deshabilitado en J1
    assert not fl.brakes_ok(0, 0, 5)
    assert fl.brakes_problem_text(0b11111, 0b11111, 5, 0) is None
    txt = fl.brakes_problem_text(0b11011, 0b11111, 5, 0)
    assert "freno puesto en la junta 3" in txt and "Engage brakes" in txt and "pulsa B" in txt
    txt = fl.brakes_problem_text(0b11111, 0b11101, 5, 0)
    assert "motor deshabilitado en la junta 2" in txt
    txt = fl.brakes_problem_text(0b11111, 0b11111, 5, 37)      # el error manda sobre los bits
    assert txt.startswith("Error C37") and "Release brakes" in txt


def test_brakes_should_invalidate():
    ok = {"err": 0, "mt_brake": 0b11111, "mt_able": 0b11111}
    assert not fl.brakes_should_invalidate(ok, 0.1, 0.5, 5)
    assert fl.brakes_should_invalidate(None, 0.0, 0.5, 5)
    assert fl.brakes_should_invalidate(ok, 0.6, 0.5, 5)                       # sin datos recientes
    assert fl.brakes_should_invalidate(dict(ok, err=37), 0.1, 0.5, 5)
    assert fl.brakes_should_invalidate(dict(ok, mt_brake=0b10111), 0.1, 0.5, 5)
    assert fl.brakes_should_invalidate(dict(ok, mt_able=0b01111), 0.1, 0.5, 5)


def test_entry_settle_problem():
    ok = {"mode": 2, "err": 0}
    assert fl.entry_settle_problem(ok, 0.01, 0.5) is None
    assert "sin robot_states" in fl.entry_settle_problem(None, 0.0, 0.5)
    assert "sin robot_states" in fl.entry_settle_problem(ok, 0.9, 0.5)
    assert "C37" in fl.entry_settle_problem({"mode": 0, "err": 37}, 0.01, 0.5)
    assert "C12" in fl.entry_settle_problem({"mode": 2, "err": 12}, 0.01, 0.5)


# ---------------------------------------------------------------------------------------------------------------------
# Programa v2 (tipos A/B/C/D1/D2), voz, inicio cerca de HOME3 y quietud (plan de generalización de altura §5)
# ---------------------------------------------------------------------------------------------------------------------
SCHEDULE_V2 = (
    "index,cell,yaw_deg,rep,description,kind,height_class,tool_height_cm,platform_cm,start,tool_motion,block\n"
    "0,5,90,0,x,B,plataforma,15,15,home3_near,none,B15\n"
    "1,7,-45,0,y,D1,plataforma,15,15,previous_end,before_start,B15\n"
    "2,2,0,0,z,C,media,16,,home3_near,none,C-media\n"
    "3,3,180,0,w,D2,media,16,,home3_near,mid_approach,C-media\n"
    "4,1,45,0,v,A,mesa,0,,home3_near,none,A\n")


def test_programa_v2_columnas_voz_y_etiquetas(tmp_path):
    f = tmp_path / "s2.csv"
    f.write_text(SCHEDULE_V2)
    sch = fl.load_schedule(f)
    assert sch[0]["platform_cm"] == 15.0 and sch[0]["tool_height_cm"] == 15.0 and sch[2]["tool_height_cm"] == 16.0
    assert sch[2]["platform_cm"] == "" and sch[1]["start"] == "previous_end"
    assert [fl.entry_kind(e) for e in sch] == ["B", "D1", "C", "D2", "A"]
    assert fl.entry_start_mode(sch[1]) == "previous_end" and fl.entry_start_mode(sch[0]) == "home3"
    assert fl.episode_label_entry(sch[0]) == "B15 c5 +90"
    assert fl.episode_label_entry(sch[1]) == "D1-plataforma c7 -45"
    assert fl.episode_label_entry(sch[2]) == "C-media c2 0"
    assert fl.episode_label_entry(sch[4]) == "A c1 +45"
    assert fl.episode_label_entry({"cell": 4, "yaw_deg": 180.0}) == "c4 180"          # programa v1: igual que antes
    assert fl.entry_announcement(sch[0]) == "Plataforma de quince centímetros, celda cinco, más noventa. Espacio para empezar."
    assert fl.entry_announcement(sch[2]).startswith("Herramienta en la mano, altura media, celda dos, cero.")
    d1 = fl.entry_announcement(sch[1])
    assert d1.startswith("Reaproximación: sin mover el brazo, desplace la herramienta un poco, entre cinco y quince "
                         "centímetros, o gírela a menos cuarenta y cinco, sin sacarla de la vista de la cámara.")
    assert fl.entry_announcement(sch[3]).startswith("Corrección: a mitad de camino, mueva la herramienta.")
    assert fl.entry_announcement(sch[4]).startswith("Herramienta sobre la mesa, celda uno, más cuarenta y cinco.")
    # programa v1: la frase de siempre
    assert fl.entry_announcement({"cell": 4, "yaw_deg": 180.0}) == "Siguiente: celda 4, hojas 180 grados hacia la base. Espacio para empezar."
    assert fl.spanish_number(25) == "veinticinco" and fl.spanish_number(135) == "ciento treinta y cinco"
    assert fl.yaw_spoken(-180) == "ciento ochenta" and fl.yaw_spoken(0) == "cero"


def _dev(xyz, quat):
    home_xyz = np.array([0.15005, -0.00004, 0.75001])
    home_q = rpy_to_quat(3.10176, -0.42961, -0.01136)
    return fl.home3_deviation(HOME3_JOINTS, xyz, quat, HOME3_JOINTS, home_xyz, home_q), home_xyz, home_q


def test_inicio_cerca_de_home3():
    home_xyz = np.array([0.15005, -0.00004, 0.75001])
    home_q = rpy_to_quat(3.10176, -0.42961, -0.01136)

    def rot(deg):                                   # giro de ``deg`` alrededor de z, compuesto con home_q
        h = math.radians(deg) / 2.0
        qz = np.array([0.0, 0.0, math.sin(h), math.cos(h)])
        x1, y1, z1, w1 = qz
        x2, y2, z2, w2 = home_q
        return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                         w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])

    far_j = [v + 0.2 for v in HOME3_JOINTS]
    cases = [(0.03, 5.0, "home3_near"), (0.07, 5.0, None), (0.03, 15.0, None), (0.049, 9.9, "home3_near")]
    for dx, deg, expect in cases:
        dev = fl.home3_deviation(far_j, home_xyz + [dx, 0.0, 0.0], rot(deg), HOME3_JOINTS, home_xyz, home_q)
        assert dev["pos_m"] == pytest.approx(dx, abs=1e-9) and dev["rot_deg"] == pytest.approx(deg, abs=1e-6)
        assert fl.classify_home3_start(dev, "near", 0.03, 0.05, 10.0 + 1e-6) == expect, (dx, deg)
        assert fl.classify_home3_start(dev, "joints", 0.03, 0.05, 10.0 + 1e-6) is None      # modo joints: como hoy
    exact = fl.home3_deviation(HOME3_JOINTS, home_xyz, home_q, HOME3_JOINTS, home_xyz, home_q)
    assert fl.classify_home3_start(exact, "joints", 0.03, 0.05, 10.0) == "home3_exact"
    assert fl.classify_home3_start(exact, "near", 0.03, 0.05, 10.0) == "home3_exact"
    dev = fl.home3_deviation(far_j, home_xyz + [0.07, 0.0, 0.0], rot(5.0), HOME3_JOINTS, home_xyz, home_q)
    assert "a 7.0 cm" in fl.home3_problem_text(dev, "near", 0.03, 0.05, 10.0)
    assert "no está en HOME3" in fl.home3_problem_text(dev, "joints", 0.03, 0.05, 10.0)


def test_home3_del_yaml_del_recolector_coincide_con_la_pose_de_home3():
    import yaml
    cfg = yaml.safe_load((ROOT / "visuomotor_bringup/config/xarm5/xarm5_freedrive_recorder_params.yaml").read_text())
    p = cfg["xarm5_freedrive_recorder"]["ros__parameters"]
    xyz, quat = fl.tcp_from_pose_mm_rad(HOME3_POSE)
    assert np.linalg.norm(np.asarray(p["home3_tcp_xyz_m"]) - xyz) < 0.001
    assert math.degrees(fl.rotation_angle(p["home3_tcp_quat_xyzw"], quat)) < 1.5       # HOME3_POSE es de una medición anterior
    ref = ROOT / "experiments/vio_gt/2026-11-24/home3_tcp.json"                          # la medición de la que salen los valores
    if ref.exists():
        m = json.loads(ref.read_text())
        assert np.linalg.norm(np.asarray(p["home3_tcp_xyz_m"]) - np.asarray(m["xyz"])) < 1e-4
        assert math.degrees(fl.rotation_angle(p["home3_tcp_quat_xyzw"], m["q"])) < 0.1
    assert p["home3_start_mode"] == "joints" and p["reposition_max_s"] > 0


def test_quietud_previa_a_d1():
    t = np.arange(0.0, 2.0, 0.01)
    still = [(float(x), np.array([0.2, 0.0, 0.5])) for x in t]
    assert fl.is_still(still, 2.0, 0.5, 0.02)
    moving = [(float(x), np.array([0.2 + 0.05 * x, 0.0, 0.5])) for x in t]                   # 5 cm/s
    assert not fl.is_still(moving, 2.0, 0.5, 0.02)
    assert not fl.is_still(still[-3:], 2.0, 0.5, 0.02)                                      # muestras que no cubren la ventana
    assert not fl.is_still([], 2.0, 0.5, 0.02)


# ------------------------------------------------------------------ parada automática robusta (2026-12-05)
PARAMS_ROBUST = dict(PARAMS, auto_stop_hold_s=4.0, static_speed_m_s=0.005, static_ang_speed_rad_s=0.02)


def _slow_then_still(slow_s, slow_speed, still_s, rate=100.0, ang_speed=0.0, noise_m=0.0, seed=0):
    """0,2 m de recorrido normal, luego ``slow_s`` s a ``slow_speed`` m/s (y ``ang_speed`` rad/s) y ``still_s`` s quieto."""
    t0, xyz0, _ = _traj(move_s=2.0, hold_s=0.0, rate=rate)
    rng = np.random.RandomState(seed)
    n_s, n_q = int(slow_s * rate), int(still_s * rate)
    t = np.arange(len(t0) + n_s + n_q) / rate
    x = np.concatenate([xyz0[:, 0], xyz0[-1, 0] + slow_speed * np.arange(1, n_s + 1) / rate,
                        np.full(n_q, xyz0[-1, 0] + slow_speed * slow_s)])
    xyz = np.stack([x, np.zeros_like(x), np.full_like(x, 0.7)], axis=1) + rng.randn(len(t), 3) * noise_m
    ang = np.concatenate([np.zeros(len(t0)), ang_speed * np.arange(1, n_s + 1) / rate, np.full(n_q, ang_speed * slow_s)])
    quat = np.stack([0 * t, 0 * t, np.sin(ang / 2), np.cos(ang / 2)], axis=1)
    return t, xyz, quat


def test_auto_stop_robusto_no_dispara_con_acercamiento_lento_de_1_cm_s():
    t, xyz, quat = _slow_then_still(5.0, 0.01, 0.0)
    assert not fl.auto_stop_ready(t, xyz, quat, PARAMS_ROBUST)[0]
    # con los valores viejos (2 cm/s) el mismo acercamiento sí se tomaba por quietud: por eso se cambian
    assert fl.auto_stop_ready(t, xyz, quat, PARAMS)[0]


def test_auto_stop_robusto_no_dispara_con_giro_lento_de_2_grados_s():
    t, xyz, quat = _slow_then_still(5.0, 0.0, 0.0, ang_speed=math.radians(2.0))
    assert not fl.auto_stop_ready(t, xyz, quat, PARAMS_ROBUST)[0]


def test_auto_stop_robusto_dispara_con_quietud_real_de_4_s():
    t, xyz, quat = _slow_then_still(5.0, 0.01, 4.2, noise_m=2e-5)
    assert fl.auto_stop_ready(t, xyz, quat, PARAMS_ROBUST)[0]
    n = int(np.searchsorted(t, t[-1] - 1.5))                    # solo 2,7 s quieto
    assert not fl.auto_stop_ready(t[:n], xyz[:n], quat[:n], PARAMS_ROBUST)[0]


def test_yaml_del_recolector_tiene_los_umbrales_robustos():
    import yaml
    p = yaml.safe_load((ROOT / "visuomotor_bringup/config/xarm5/xarm5_freedrive_recorder_params.yaml").read_text())
    r = p["xarm5_freedrive_recorder"]["ros__parameters"]
    assert (r["static_speed_m_s"], r["static_ang_speed_rad_s"], r["auto_stop_hold_s"], r["min_hold_s"]) == (0.005, 0.02, 4.0, 2.0)
    assert r["undo_confirm_window_s"] == 3.0


# ------------------------------------------------------------------ deshacer ([U][U])
def _fake_episode(d, i, sched_index, label="c5 +90"):
    stem = fl.episode_stem(i)
    (d / (stem + ".npz")).write_bytes(b"npz%d" % i)
    (d / (stem + ".sha256")).write_text("x  %s.npz\n" % stem)
    meta = {"label": label, "schedule": None if sched_index is None else {"index": sched_index, "cell": 5, "yaw_deg": 90.0}}
    (d / (stem + ".json")).write_text(json.dumps(meta))
    return stem


def test_deshacer_marcador_ultimo_no_descartado_y_programa_vuelve(tmp_path):
    for i, k in enumerate((0, 1, 2)):
        _fake_episode(tmp_path, i, k)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert fl.next_episode_index(tmp_path) == 3 and len(fl.episode_jsons(tmp_path)) == 3
    assert fl.done_schedule_indices(tmp_path) == {0, 1, 2}
    last = fl.last_undoable_episode(tmp_path)
    assert last.stem == "episode_0002"
    mk = fl.write_discard_marker(tmp_path, last.stem, "deshecho por el operador ([U][U])", 2, "c5 +90", 1, "abc")
    assert mk.name == "episode_0002.discard.json" and (mk.stat().st_mode & 0o777) == 0o644
    meta = json.loads(mk.read_text())
    assert meta["episode"] == "episode_0002" and meta["schedule_index"] == 2 and meta["label"] == "c5 +90"
    assert meta["reason"] == "deshecho por el operador ([U][U])" and meta["git_commit"] == "abc"
    assert {"utc", "recorder_version"} <= set(meta)
    # nada previo se modificó ni se borró
    assert all((tmp_path / n).read_bytes() == b for n, b in before.items())
    # la entrada 2 vuelve a estar pendiente; el índice de episodio nuevo no se reutiliza
    assert fl.done_schedule_indices(tmp_path) == {0, 1}
    sched = [{"index": k, "cell": 5, "yaw_deg": 90.0} for k in range(4)]
    assert fl.next_schedule_entry(sched, fl.done_schedule_indices(tmp_path))["index"] == 2
    assert fl.next_episode_index(tmp_path) == 3 and len(fl.episode_jsons(tmp_path)) == 3
    # segundo deshacer: el anterior; y un marcador existente no se pisa
    assert fl.last_undoable_episode(tmp_path).stem == "episode_0001"
    with pytest.raises(FileExistsError):
        fl.write_discard_marker(tmp_path, "episode_0002", "x", 2, "", 1, "")
    fl.write_discard_marker(tmp_path, "episode_0001", "x", 1, "", 1, "")
    fl.write_discard_marker(tmp_path, "episode_0000", "x", 0, "", 1, "")
    assert fl.last_undoable_episode(tmp_path) is None


def test_deshacer_funciona_con_episodio_sin_programa(tmp_path):
    _fake_episode(tmp_path, 0, None)
    mk = fl.write_discard_marker(tmp_path, "episode_0000", "r", None, "", 1, "")
    assert json.loads(mk.read_text())["schedule_index"] is None


def test_deshacer_acepta_marcadores_escritos_a_mano_con_campos_extra(tmp_path):
    for i in range(5):
        _fake_episode(tmp_path, i, i)
    for i in (0, 3):
        (tmp_path / ("episode_%04d.discard.json" % i)).write_text(json.dumps({
            "episode": "episode_%04d" % i, "schedule_index": i, "label": "c5 +90", "reason": "r", "utc": "2026-12-05T00:00:00Z",
            "recorder_version": 1, "git_commit": "x", "decided_by": "usuario"}))
    assert fl.done_schedule_indices(tmp_path) == {1, 2, 4}
    sched = [{"index": k, "cell": 5, "yaw_deg": 90.0} for k in range(6)]
    assert fl.next_schedule_entry(sched, fl.done_schedule_indices(tmp_path))["index"] == 0
    assert fl.last_undoable_episode(tmp_path).stem == "episode_0004"
    mk = fl.write_discard_marker(tmp_path, "episode_0004", "r", 4, "", 1, "")
    assert json.loads(mk.read_text())["decided_by"] == "operador"
    assert fl.last_undoable_episode(tmp_path).stem == "episode_0002"


# ------------------------------------------------------------------ aviso en vivo de caja/alcance (2026-12-05)
def test_aviso_en_vivo_home3_con_margen_no_avisa():
    lim = fl.load_bridge_limits(BRIDGE_YAML)
    q = rpy_to_quat(*from_robot_pose(HOME3_POSE)[1])
    home = np.array([0.15009, 0.0, 0.75])                        # sobre x_min y z_max de la caja
    up = home + np.array([0.0, 0.0, 0.01])                       # HOME3 + 1 cm hacia arriba
    for xyz in (home, up):
        assert "box" not in fl.sample_warnings(xyz, q, None, lim, 0.25, reach_margin_m=0.02)
    assert "box" in fl.sample_warnings(home + np.array([0.0, 0.0, 0.05]), q, None, lim, 0.25, reach_margin_m=0.02)
    assert "box" in fl.sample_warnings(up, q, None, lim, 0.25)    # sin margen (control de calidad): igual que antes


def test_voz_corta_de_entrada():
    e = {"index": 0, "cell": 2, "yaw_deg": 180.0, "kind": "A"}
    t = fl.entry_short_spoken(e)
    assert t.startswith("Mesa, celda dos") and "Espacio" not in t
    assert fl.entry_short_spoken(None) == ""


def test_cuadros_esperados_y_perdidos_por_los_sellos():
    t = np.arange(0, 2.0, 1 / 30.0)
    assert fl.expected_frames(t) == (len(t), 0)
    t2 = np.delete(t, [10, 11, 40])                              # tres cuadros perdidos
    assert fl.expected_frames(t2) == (len(t), 3)
