"""Pruebas sin ROS de tools/sim/record_episode_video.py: TCP, elevación del objeto y composición del cuadro."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "sim"))

import record_episode_video as R  # noqa: E402


def test_tcp_sigue_el_eje_z_de_la_brida():
    # identidad: el eje z de la brida es +z
    assert np.allclose(R.tcp_from_pose([0, 0, 0.5], [0, 0, 0, 1], 0.079), [0, 0, 0.579])
    # giro de 180 grados sobre x (garra hacia abajo): el TCP queda debajo de la brida
    tcp = R.tcp_from_pose([0.25, 0.0, 0.40], [1, 0, 0, 0], 0.079)
    assert np.allclose(tcp, [0.25, 0.0, 0.321], atol=1e-9)
    # cuaternión sin normalizar da lo mismo
    assert np.allclose(R.tcp_from_pose([0, 0, 0], [2, 0, 0, 0], 0.1), [0, 0, -0.1], atol=1e-9)


def test_elevacion_del_objeto_y_respawn():
    lt = R.LiftTracker(0.05)
    assert lt.update(np.array([0.3, 0.0, 0.0137])) == 0.0
    assert math.isclose(lt.update(np.array([0.3, 0.001, 0.0937])), 0.08, abs_tol=1e-9)  # levantado casi vertical
    assert lt.respawns == 0
    # salto de x/y: aparece de nuevo, la altura base se reinicia
    assert lt.update(np.array([0.2, -0.1, 0.0137])) == 0.0
    assert lt.respawns == 1


def test_compose_frame_lado_a_lado_mismo_alto():
    ext = np.zeros((480, 640, 3), np.uint8)
    wrist = np.full((720, 1280, 3), 127, np.uint8)
    lines = R.overlay_lines(3.5, 0.0123, 0.08, -0.004, "id_val_007")
    assert lines[0] == "id_val_007" and "12.3 mm" in lines[2] and "8.0 cm" in lines[3]
    fr = R.compose_frame(ext, wrist, lines, height=480)
    assert fr.dtype == np.uint8 and fr.shape[0] == 480
    assert fr.shape[1] == 640 + 4 + 853  # externa + separador + muñeca reescalada a 480 de alto
    assert fr[:, :640].max() == 255  # el texto se dibujó sobre la vista externa
    solo = R.compose_frame(None, wrist, lines, height=480)
    assert solo.shape == (480, 853, 3)


def test_overlay_sin_datos():
    assert "n/d" in R.overlay_lines(0.0, None, None, None)[1]


def test_compose_frame_tamano_constante_con_y_sin_externa():
    wrist = np.full((480, 852, 3), 127, np.uint8)
    ext = np.full((480, 640, 3), 50, np.uint8)
    lines = R.overlay_lines(0.0, None, None, None)
    con = R.compose_frame(ext, wrist, lines, 480, with_external=True, ext_width=640, wrist_width=852)
    sin = R.compose_frame(None, wrist, lines, 480, with_external=True, ext_width=640, wrist_width=852)
    # con otra resolución de la externa el lienzo no cambia
    otra = R.compose_frame(np.zeros((720, 1280, 3), np.uint8), wrist, lines, 480, with_external=True,
                           ext_width=640, wrist_width=852)
    assert con.shape == sin.shape == otra.shape == (480, 640 + 4 + 852, 3)
    assert sin[400:, :640].max() == 0 or sin[:, :640].max() == 255  # panel faltante en negro (solo rótulo/texto)
    solo = R.compose_frame(None, wrist, lines, 480, with_external=False, wrist_width=852)
    assert solo.shape == (480, 852, 3)
    # un panel de muñeca distinto se recorta o rellena al ancho fijo
    assert R.compose_frame(ext, np.zeros((480, 900, 3), np.uint8), lines, 480, with_external=True,
                           ext_width=640, wrist_width=852).shape == con.shape
