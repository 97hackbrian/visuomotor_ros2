#!/usr/bin/env python3
"""La tarea nueva de la celda (acercarse -> cerrar la garra -> terminar) con datos sintéticos, sin entrenar.

Los episodios imitan ``tools/sim/celda_xarm5/build_sim_dataset.py``: estado de 8 D (brida - HOME3, cuaternión, apertura MEDIDA), acción de 9 D
(misma pose, ORDEN del gripper 0 / -0,01 y ``done`` desde que la apertura dejó de cambiar). Comprueba que la cadena de entrenamiento
(``ZarrDataset``, normalización min-max, ``relative_ee``) y la de inferencia (``actions_to_absolute``) tratan la orden de cierre y el término como
dos dimensiones distintas y no les cambian el orden, y que un paso de entrenamiento con 9 D es finito (GPU, si hay).
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import zarr

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "visuomotor_core"), str(REPO / "tools/xarm5"), str(REPO / "visuomotor_bringup")]
from visuomotor_core.models.diffusion_policy import DiffusionPolicy  # noqa: E402  (antes que normalize: import circular)
from visuomotor_core.dataset.normalize import Normalize, Unnormalize  # noqa: E402
from visuomotor_core.dataset.zarr_dataset import ZarrDataset  # noqa: E402

CERRADA, H = -0.01, 16


def episodio(rng, n_aprox=70, quieto=6, cierre=24, final=40, apertura_sujeta=-0.0035):
    """Un episodio: se acerca, espera 0,3 s, cierra (la apertura medida baja hasta donde la herramienta la deja) y queda quieto 2 s."""
    n = n_aprox + quieto + cierre + final
    meta = rng.uniform([-0.1, -0.2, -0.45], [0.2, 0.2, -0.3])
    s = np.clip(np.arange(n) / (n_aprox - 1), 0, 1)
    xyz = (s * s * (3 - 2 * s))[:, None] * meta
    yaw = 0.6 * s * rng.choice([-1, 1])
    quat = np.c_[np.zeros((n, 2)), np.sin(yaw / 2 + np.pi / 2), np.cos(yaw / 2 + np.pi / 2)]
    k_cierre = n_aprox + quieto
    orden = np.where(np.arange(n) >= k_cierre, CERRADA, 0.0)
    medida = np.interp(np.arange(n), [k_cierre, k_cierre + cierre], [0.0, apertura_sujeta])
    quieta = (np.arange(n) > k_cierre + 6) & (np.abs(medida - medida[-1]) < 2e-4)           # build_sim_dataset.py: t > t_cierre + 0,3 s y apertura quieta
    primero = int(np.argmax(quieta))
    done = (np.arange(n) >= primero).astype(np.float32)
    state = np.c_[xyz, quat, medida].astype(np.float32)
    action = np.c_[state[:, :7], orden, done].astype(np.float32)
    img = rng.integers(0, 255, (n, 256, 256, 3), dtype=np.uint8)
    return {"image": img, "state": state, "action": action}, k_cierre, primero


class CierreGarraSintetico(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = str(Path(cls.tmp.name) / "sintetico.zarr")
        g, rng, cls.marcas = zarr.open_group(cls.root, mode="w"), np.random.default_rng(0), []
        for e in range(4):
            arrays, k, p = episodio(rng)
            ep = g.create_group(f"episode_{e}")
            for name, v in arrays.items():
                ep.create_dataset(name, data=v, chunks=(1, *v.shape[1:]))
            cls.marcas.append((k, p, len(arrays["state"])))
        cls.abs = ZarrDataset(cls.root, n_obs_steps=2, h_act=H, action_representation="absolute", proprio_dropout_prob=0.0)
        cls.rel = ZarrDataset(cls.root, n_obs_steps=2, h_act=H, action_representation="relative_ee", proprio_dropout_prob=0.0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ventanas(self, ds):
        return [ds[i] for i in range(len(ds))]

    def test_relative_ee_no_toca_cierre_ni_termino(self):
        for a, r in zip(self.ventanas(self.abs), self.ventanas(self.rel)):
            np.testing.assert_array_equal(a["action"][:, 7:9].numpy(), r["action"][:, 7:9].numpy())

    def test_orden_acercarse_cerrar_terminar(self):
        """En cada ventana: la orden de cierre no vuelve a abrir, el término no se apaga, y no hay término sin cierre."""
        for w in self.ventanas(self.rel):
            g, d = w["action"][:, 7].numpy(), w["action"][:, 8].numpy()
            self.assertTrue((np.diff(g) <= 0).all())
            self.assertTrue((np.diff(d) >= 0).all())
            self.assertTrue((g[d > 0.5] <= CERRADA / 2).all(), "término con la garra sin orden de cierre")

    def test_el_termino_llega_despues_de_cerrar(self):
        """Entre la orden de cierre y el término pasa el tiempo de cerrar: son dos decisiones distintas, no la misma."""
        for k, p, _ in self.marcas:
            self.assertGreaterEqual(p - k, 10)

    def test_copy_padding_final_cerrado_y_terminado(self):
        """La última ventana de cada episodio repite el último cuadro: cerrada y terminada en todo el horizonte (AGENTS.md §5.1)."""
        i0 = 0
        for _, _, n in self.marcas:
            i0 += n - 1                                                  # n_obs_steps = 2: n - 1 ventanas por episodio
            w = self.rel[i0 - 1]
            self.assertTrue(bool(w["action_is_pad"][1:].all()))
            self.assertTrue((w["action"][:, 7].numpy() == CERRADA).all() and (w["action"][:, 8].numpy() == 1.0).all())

    def test_normalizacion_min_max_de_cierre_y_termino(self):
        """Abierta / sin terminar -> extremo -1 y cerrada / terminada -> +1 (o al revés en la garra): las dos dims usan el rango completo."""
        st = self.rel.stats["action"]
        self.assertAlmostEqual(float(st["min"][7]), CERRADA, places=6)
        self.assertAlmostEqual(float(st["max"][7]), 0.0, places=6)
        self.assertEqual((float(st["min"][8]), float(st["max"][8])), (0.0, 1.0))
        shapes, modes = {"action": [9]}, {"action": "min_max"}
        norm, unnorm = Normalize(shapes, modes, self.rel.stats), Unnormalize(shapes, modes, self.rel.stats)
        x = torch.zeros(4, 9)
        x[:, 7] = torch.tensor([0.0, CERRADA, 0.0, CERRADA])
        x[:, 8] = torch.tensor([0.0, 0.0, 1.0, 1.0])
        y = norm({"action": x})["action"]
        np.testing.assert_allclose(y[:, 7].numpy(), [1, -1, 1, -1], atol=1e-5)
        np.testing.assert_allclose(y[:, 8].numpy(), [-1, -1, 1, 1], atol=1e-5)
        np.testing.assert_allclose(unnorm({"action": y})["action"].numpy(), x.numpy(), atol=1e-7)

    def test_inferencia_no_toca_cierre_ni_termino(self):
        """``actions_to_absolute`` (lo que corre en la Jetson) recompone la pose y deja la garra y el término como salen de la red."""
        cfg = types.SimpleNamespace(action_representation="relative_ee", quaternion_hemisphere="qw_positive", quaternion_reference=None)
        stub = types.SimpleNamespace(config=cfg)
        stub._quaternion_reference = lambda like: DiffusionPolicy._quaternion_reference(stub, like)
        acts = torch.randn(2, H, 9)
        acts[..., 3:7] = torch.nn.functional.normalize(acts[..., 3:7], dim=-1)
        state = torch.tensor(self.abs[0]["observation.state"][-1:].numpy()).repeat(2, 1)
        out = DiffusionPolicy.actions_to_absolute(stub, acts, state)
        torch.testing.assert_close(out[..., 7:9], acts[..., 7:9])

    def test_umbral_del_binarizador_es_el_del_puente(self):
        """El evaluador y el puente cierran con el mismo umbral, y es el de ``policy_node``: ese nodo satura la orden antes, y si el suyo fuera menor mandaría él."""
        import yaml
        from visuomotor_bringup.xarm5_interface import GripperBinarizer
        p = yaml.safe_load((REPO / "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml").read_text())["xarm5_bridge"]["ros__parameters"]
        q = yaml.safe_load((REPO / "deploy/jetson/config/jetson_policy_params.yaml").read_text())["policy_node"]["ros__parameters"]
        self.assertEqual(p["gripper_close_threshold"], q["gripper_binary_threshold"])
        self.assertAlmostEqual(p["gripper_close_threshold"] / CERRADA, 0.5, places=6)
        b = GripperBinarizer(p["gripper_close_threshold"], p["gripper_hysteresis"])
        self.assertFalse(b.update(-0.0049))                                  # una duda no la cierra
        self.assertTrue(b.update(-0.0051))
        self.assertTrue(b.update(-0.0020))                                   # y ya cerrada, otra duda no la abre
        self.assertFalse(b.update(-0.0005))

    @unittest.skipUnless(torch.cuda.is_available(), "sin GPU")
    def test_un_paso_de_entrenamiento_con_9d(self):
        """La misma prueba de carga y de un paso que corre build_sim_dataset.py --forward: pérdida finita con acción de 9 D."""
        from verify_training_dataset import training_check
        r = training_check(self.root, [f"episode_{e}" for e in range(4)], True, 8)
        self.assertEqual(r["batch_shapes"]["action"], [8, H, 9])
        self.assertTrue(r["forward_backward"]["finite"])


if __name__ == "__main__":
    unittest.main()
