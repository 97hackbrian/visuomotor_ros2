"""Nube de puntos como ENTRADA de la política (5b; docs/plans/diseno_5b_nube_entrada.md §9, pruebas 1-9).

Todo sintético y en CPU, salvo el grafo frente a eager (CUDA, modelo diminuto, lote 1). La regresión de e125 y v7 (prueba 6)
vive en ``test_state_conditioning_aux.py::RegressionTest`` y debe seguir dando diferencia 0 con la nube apagada.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visuomotor_core"))
sys.path.insert(0, str(ROOT / "tools" / "xarm5"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_state_conditioning_aux import HAS_CUDA, IMG, make_batch, tiny_config, tiny_stats  # noqa: E402
from visuomotor_core.dataset.zarr_dataset import ZarrDataset  # noqa: E402
from visuomotor_core.geometry import pointcloud as pc  # noqa: E402
from visuomotor_core.models.config import DiffusionConfig  # noqa: E402
from visuomotor_core.models.diffusion_policy import DiffusionModel, DiffusionPolicy  # noqa: E402
from visuomotor_core.models.point_cloud_encoder import PointCloudEncoder, points_indicator  # noqa: E402

K640 = [606.76, 0.0, 321.99, 0.0, 606.48, 254.72, 0.0, 0.0, 1.0]
K256 = pc.scale_intrinsics(K640, 640, 480, 256)
N_PTS, MIN_PTS = 128, 16


def params(**kw) -> pc.PointCloudParams:
    base = dict(n_points=N_PTS, min_points=MIN_PTS, z_min_m=0.12, z_max_m=1.0, depth_scale=1.0)
    base.update(kw)
    return pc.PointCloudParams(**base)


def plane_depth(z_m: float, size: int = 256) -> np.ndarray:
    return np.full((size, size), round(z_m * 1000), dtype=np.uint16)


def pc_config(**kw) -> DiffusionConfig:
    base = dict(point_cloud_input=True, point_cloud_n_points=N_PTS, point_cloud_min_points=MIN_PTS,
                point_cloud_hidden_dims=[8, 16, 32], point_cloud_feature_dim=64)
    base.update(kw)
    return tiny_config(**base)


def cloud_batch(cfg: DiffusionConfig, b: int = 4, seed: int = 0, n_valid: int = N_PTS) -> dict:
    """Lote sintético de entrenamiento con nube; ``n_valid`` puntos válidos por cuadro."""
    batch = make_batch(cfg, b=b, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    n = cfg.n_obs_steps
    batch["observation.points"] = torch.rand(b, n, N_PTS, 3, generator=g) * 0.5 + torch.tensor([-0.25, -0.25, 0.2])
    valid = torch.zeros(b, n, N_PTS, dtype=torch.bool)
    valid[..., :n_valid] = True
    batch["observation.points_valid"] = valid
    return batch


# ----------------------------------------------------------------------------------------------------------------------
# 1. Retroproyección
# ----------------------------------------------------------------------------------------------------------------------
class BackprojectionTest(unittest.TestCase):
    def test_plane_gives_known_xyz(self):
        p = params(n_points=65536, min_points=1)
        points, valid = pc.build_cloud_frame(plane_depth(0.5), K256, p, np.random.default_rng(0))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(points[:, 2], 0.5, atol=1e-6)
        fx, fy, cx, cy = pc.intrinsics_from_k9(K256)
        # el píxel del centro óptico cae sobre el eje z (x = y = 0) si la proyección lo reproduce
        u, v = pc.project_points(points, (fx, fy, cx, cy))
        self.assertTrue(np.allclose(u, np.round(u), atol=1e-4) and np.allclose(v, np.round(v), atol=1e-4))
        self.assertEqual(set(np.round(u).astype(int)), set(range(256)))

    def test_roundtrip_depth_to_points_to_pixel(self):
        rng = np.random.default_rng(3)
        depth = rng.integers(300, 900, (256, 256)).astype(np.uint16)
        p = params(n_points=65536, min_points=1, depth_scale=0.986)
        points, valid = pc.build_cloud_frame(depth, K256, p, rng)
        u, v = pc.project_points(points[valid], pc.intrinsics_from_k9(K256))
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        np.testing.assert_allclose(points[valid][:, 2], depth[vi, ui] * 0.001 * 0.986, atol=1e-6)

    def test_range_clips_and_zero_is_invalid(self):
        depth = plane_depth(0.5)
        depth[:64] = 50           # 5 cm: demasiado cerca
        depth[64:128] = 1500      # 1,5 m: piso/pared
        depth[128:140] = 0        # sin dato
        mask = pc.valid_pixel_mask(depth, params())
        self.assertFalse(mask[:140].any())
        self.assertTrue(mask[140:].all())
        # la corrección de escala entra en el recorte: 1010 mm * 0,986 = 0,996 m cabe; 1020 mm * 0,986 = 1,006 m no
        edge = np.array([[1010, 1020]], dtype=np.uint16)
        self.assertEqual(pc.valid_pixel_mask(edge, params(depth_scale=0.986)).tolist(), [[True, False]])


# ----------------------------------------------------------------------------------------------------------------------
# 2. Muestreo
# ----------------------------------------------------------------------------------------------------------------------
class SamplingTest(unittest.TestCase):
    def test_exact_n_mask_padding_indicator(self):
        points, valid = pc.build_cloud_frame(plane_depth(0.5), K256, params(), np.random.default_rng(0))
        self.assertEqual((points.shape, valid.shape), ((N_PTS, 3), (N_PTS,)))
        self.assertEqual(points.dtype, np.float32)
        self.assertTrue(valid.all() and pc.has_cloud(valid, MIN_PTS))
        sparse = np.zeros((256, 256), dtype=np.uint16)
        sparse[10, :5] = 500                                   # 5 válidos < min_points
        points, valid = pc.build_cloud_frame(sparse, K256, params(), np.random.default_rng(0))
        self.assertEqual(int(valid.sum()), 5)
        self.assertFalse(pc.has_cloud(valid, MIN_PTS))
        self.assertTrue((points[~valid] == 0).all())           # relleno en ceros, válidos primero
        self.assertTrue(valid[:5].all() and not valid[5:].any())
        sparse[10, :40] = 500
        _, valid = pc.build_cloud_frame(sparse, K256, params(), np.random.default_rng(0))
        self.assertEqual(int(valid.sum()), 40)
        self.assertTrue(pc.has_cloud(valid, MIN_PTS))

    def test_determinism_by_seed(self):
        depth = np.random.default_rng(1).integers(200, 900, (256, 256)).astype(np.uint16)
        a = pc.build_cloud_frame(depth, K256, params(), pc.frame_rng(7, 3, 11))
        b = pc.build_cloud_frame(depth, K256, params(), pc.frame_rng(7, 3, 11))
        c = pc.build_cloud_frame(depth, K256, params(), pc.frame_rng(7, 3, 12))
        np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.array_equal(a[0], c[0]))
        # sin reposición: ningún píxel se repite
        self.assertEqual(len({tuple(r) for r in a[0]}), N_PTS)


# ----------------------------------------------------------------------------------------------------------------------
# 3. Aumentos
# ----------------------------------------------------------------------------------------------------------------------
class AugmentTest(unittest.TestCase):
    def test_holes_reduce_valid_points(self):
        depth = plane_depth(0.5)
        aug = pc.PointCloudAugment(hole_blocks_max=5, hole_size_px=(32, 32), modality_dropout_p=0.0, frame_dropout_p=0.0,
                                   noise_sigma_ref_m=0.0, scale_jitter=0.0)
        n_valid = []
        for s in range(20):
            holed = pc.add_depth_holes(depth, np.random.default_rng(s), aug)
            n_valid.append(int((holed > 0).sum()))
            self.assertTrue(((holed == 0) | (holed == depth)).all())
        self.assertLess(min(n_valid), 256 * 256)
        self.assertEqual(int((depth > 0).sum()), 256 * 256)            # la original no se modifica

    def test_modality_dropout_gives_indicator_zero(self):
        aug = pc.PointCloudAugment(frame_dropout_p=1.0)
        points, valid = pc.build_cloud_frame(plane_depth(0.5), K256, params(), np.random.default_rng(0), aug)
        self.assertFalse(valid.any() or points.any())
        aug0 = pc.PointCloudAugment(modality_dropout_p=0.0, frame_dropout_p=0.0)
        _, valid = pc.build_cloud_frame(plane_depth(0.5), K256, params(), np.random.default_rng(0), aug0)
        self.assertTrue(valid.all())

    def test_dropout_fractions_per_sample_and_per_frame(self):
        """Por muestra: los 2 cuadros sin nube a la vez (p = 0,15); por cuadro: independiente (p = 0,05)."""
        with tempfile.TemporaryDirectory() as td:
            src = make_depth_dataset(td, lengths=(40,))
            ds = ZarrDataset(src, n_obs_steps=2, h_act=4, point_cloud=params(),
                             point_cloud_augment={"hole_blocks_max": 0, "modality_dropout_p": 0.15, "frame_dropout_p": 0.05})
            np.random.seed(0)
            n = 3000
            empty = np.array([(ds[i % len(ds)]["observation.points_valid"].sum(1) == 0).numpy() for i in range(n)])
            both, any_ = empty.all(1).mean(), empty.any(1).mean()
            # ambos: 0,15 + 0,85 * 0,05^2 = 0,152; alguno: 0,15 + 0,85 * (1 - 0,95^2) = 0,233
            self.assertAlmostEqual(both, 0.152, delta=0.03)
            self.assertAlmostEqual(any_, 0.233, delta=0.03)
            # solo por muestra: nunca queda un solo cuadro sin nube
            only = ZarrDataset(src, n_obs_steps=2, h_act=4, point_cloud=params(),
                               point_cloud_augment={"hole_blocks_max": 0, "modality_dropout_p": 0.3, "frame_dropout_p": 0.0})
            e = np.array([(only[i % len(only)]["observation.points_valid"].sum(1) == 0).numpy() for i in range(600)])
            self.assertTrue((e[:, 0] == e[:, 1]).all())
            self.assertGreater(e[:, 0].mean(), 0.2)

    def test_noise_and_scale_only_when_augmenting(self):
        depth = plane_depth(0.8)
        clean, _ = pc.build_cloud_frame(depth, K256, params(), np.random.default_rng(0))
        np.testing.assert_allclose(clean[:, 2], 0.8, atol=1e-6)
        aug = pc.PointCloudAugment(hole_blocks_max=0, modality_dropout_p=0.0, frame_dropout_p=0.0, scale_jitter=0.0, noise_sigma_ref_m=0.0021)
        noisy, _ = pc.build_cloud_frame(depth, K256, params(), np.random.default_rng(0), aug)
        self.assertGreater(float(noisy[:, 2].std()), 1e-3)             # sigma(0,8 m) = 2,1 mm
        self.assertLess(float(noisy[:, 2].std()), 4e-3)

    def test_dataset_eval_has_no_augment(self):
        with tempfile.TemporaryDirectory() as td:
            src = make_depth_dataset(td)
            ds = ZarrDataset(src, n_obs_steps=2, h_act=4, point_cloud=params(), point_cloud_seed=1)
            a, b = ds[3]["observation.points"], ds[3]["observation.points"]
            self.assertTrue(torch.equal(a, b))                          # evaluación: determinista
            tr = ZarrDataset(src, n_obs_steps=2, h_act=4, point_cloud=params(),
                             point_cloud_augment={"modality_dropout_p": 0.0})
            self.assertFalse(torch.equal(tr[3]["observation.points"], tr[3]["observation.points"]))  # entrenamiento: al azar


# ----------------------------------------------------------------------------------------------------------------------
# 4. Codificador
# ----------------------------------------------------------------------------------------------------------------------
class EncoderTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.enc = PointCloudEncoder([8, 16, 32], 64, MIN_PTS).eval()

    def test_invalid_points_do_not_change_output(self):
        pts = torch.rand(3, N_PTS, 3)
        valid = torch.zeros(3, N_PTS, dtype=torch.bool)
        valid[:, :60] = True
        out = self.enc(pts, valid)
        pts2 = pts.clone()
        pts2[:, 60:] = torch.randn(3, N_PTS - 60, 3) * 100
        self.assertTrue(torch.equal(out, self.enc(pts2, valid)))

    def test_no_cloud_gives_zero_and_is_finite_in_backward(self):
        pts = torch.rand(2, N_PTS, 3, requires_grad=True)
        valid = torch.zeros(2, N_PTS, dtype=torch.bool)
        valid[1, :MIN_PTS - 1] = True                                    # por debajo de min_points: también sin nube
        out = self.enc(pts, valid)
        self.assertTrue((out == 0).all())
        out.sum().backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.enc.parameters()))

    def test_permutation_invariant(self):
        pts = torch.rand(2, N_PTS, 3)
        valid = torch.rand(2, N_PTS) > 0.3
        perm = torch.randperm(N_PTS)
        torch.testing.assert_close(self.enc(pts, valid), self.enc(pts[:, perm], valid[:, perm]), rtol=0, atol=1e-6)

    def test_indicator_matches_numpy_rule(self):
        valid = torch.rand(5, N_PTS) > 0.9
        np.testing.assert_array_equal(points_indicator(valid, MIN_PTS).numpy(), pc.has_cloud(valid.numpy(), MIN_PTS))

    def test_parameter_count_default_is_small(self):
        n = sum(p.numel() for p in PointCloudEncoder().parameters())
        self.assertTrue(40_000 < n < 70_000, n)


# ----------------------------------------------------------------------------------------------------------------------
# 5. Condición del modelo
# ----------------------------------------------------------------------------------------------------------------------
class ConditionTest(unittest.TestCase):
    def test_cond_dim_each_combination(self):
        table = {"full": (144, 274), "none": (128, 258), "dropout": (146, 276)}
        for mode, (off, on) in table.items():
            m_off = DiffusionModel(tiny_config(state_conditioning=mode))
            m_on = DiffusionModel(pc_config(state_conditioning=mode))
            self.assertEqual((m_off.global_cond_dim, m_on.global_cond_dim), (off, on), mode)
            cfg = pc_config(state_conditioning=mode)
            b = cloud_batch(cfg)
            feats = torch.rand(4, 2, 64)
            pf, pi = m_on.encode_points(b["observation.points"], b["observation.points_valid"])
            cond = m_on.build_global_cond(feats, b["observation.state"], pf, pi)
            self.assertEqual(tuple(cond.shape), (4, on), mode)
            # el bloque de la nube va AL FINAL: el prefijo es la condición sin nube
            ref = m_off.build_global_cond(feats, b["observation.state"]) if mode != "dropout" else None
            if ref is not None:
                self.assertTrue(torch.equal(cond[:, :off], ref))
            self.assertTrue(torch.equal(cond[:, -2:], pi))

    def test_off_model_has_no_new_parameters_and_ignores_points(self):
        m = DiffusionModel(tiny_config())
        self.assertIsNone(m.point_encoder)
        self.assertFalse(any("point" in k for k in m.state_dict()))
        with self.assertRaises(ValueError):
            DiffusionModel(pc_config()).build_global_cond(torch.rand(4, 2, 64), torch.rand(4, 2, 8))

    def test_forward_backward_and_sampling(self):
        cfg = pc_config(state_conditioning="dropout")
        m = DiffusionModel(cfg).train()
        b = cloud_batch(cfg)
        loss = m.compute_loss(b)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(m.point_encoder.proj.weight.grad.abs().sum()), 0.0)
        m.eval()
        inp = {k: b[k] for k in ("observation.image", "observation.state", "observation.points", "observation.points_valid")}
        with torch.no_grad():
            acts = m.generate_actions(inp, return_full_horizon=True)
        self.assertEqual(tuple(acts.shape), (4, cfg.horizon - cfg.n_obs_steps + 1, 9))

    def test_policy_queues_select_action_and_missing_cloud(self):
        cfg = pc_config()
        policy = DiffusionPolicy(cfg, dataset_stats=tiny_stats(cfg)).eval()
        obs = {"observation.image": torch.rand(1, 3, IMG, IMG), "observation.state": torch.randn(1, 8),
               "observation.points": torch.rand(1, N_PTS, 3), "observation.points_valid": torch.ones(1, N_PTS, dtype=torch.bool)}
        self.assertEqual(tuple(policy.select_action(obs).shape), (1, 9))
        self.assertEqual(len(policy._queues["observation.points"]), cfg.n_obs_steps)
        with self.assertRaises(KeyError):
            policy.select_action({k: v for k, v in obs.items() if "points" not in k})
        chunk_in = {"observation.image": torch.rand(2, 2, 3, IMG, IMG), "observation.state": torch.randn(2, 2, 8),
                    "observation.points": torch.rand(2, 2, N_PTS, 3),
                    "observation.points_valid": torch.ones(2, 2, N_PTS, dtype=torch.bool)}
        self.assertEqual(policy.predict_chunk(chunk_in).shape[0], 2)
        with self.assertRaises(KeyError):
            policy.predict_chunk({k: v for k, v in chunk_in.items() if "points" not in k})
        # un modelo SIN nube ignora las claves extra y no crea colas nuevas
        plain = DiffusionPolicy(tiny_config(), dataset_stats=tiny_stats(tiny_config())).eval()
        self.assertNotIn("observation.points", plain._queues)
        plain.select_action(obs)


@unittest.skipUnless(HAS_CUDA, "requiere CUDA")
class CudaGraphCloudTest(unittest.TestCase):
    def test_graph_equals_eager_with_cloud(self):
        cfg = pc_config(state_conditioning="dropout")
        m = DiffusionModel(cfg).cuda().eval()
        b = {k: v.cuda() for k, v in cloud_batch(cfg, b=1).items()}
        inp = {k: b[k] for k in ("observation.image", "observation.state", "observation.points", "observation.points_valid")}
        torch.manual_seed(5)
        eager = m.generate_actions(inp, return_full_horizon=True)
        self.assertTrue(m.enable_cuda_graph(batch_size=1))
        torch.manual_seed(5)
        graph = m.generate_actions(inp, return_full_horizon=True)
        torch.testing.assert_close(graph, eager, rtol=0, atol=1e-5)
        # otro número de puntos -> se vuelve a capturar y sigue igual al modo normal
        small = dict(inp, **{"observation.points": inp["observation.points"][:, :, :64],
                             "observation.points_valid": inp["observation.points_valid"][:, :, :64]})
        torch.manual_seed(5)
        graph64 = m.generate_actions(small, return_full_horizon=True)
        self.assertEqual(m._cuda_graph["n_points"], 64)
        m.disable_cuda_graph()
        torch.manual_seed(5)
        torch.testing.assert_close(graph64, m.generate_actions(small, return_full_horizon=True), rtol=0, atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
# 7. Config
# ----------------------------------------------------------------------------------------------------------------------
class ConfigTest(unittest.TestCase):
    def test_old_config_has_no_cloud_and_defaults_match_design(self):
        old = {"input_shapes": {"observation.image": [3, 256, 256], "observation.state": [8]},
               "output_shapes": {"action": [9]}, "n_obs_steps": 2, "horizon": 16}
        cfg = DiffusionConfig(**old)
        self.assertFalse(cfg.point_cloud_input)
        self.assertEqual((cfg.point_cloud_n_points, cfg.point_cloud_min_points), (1024, 64))
        self.assertEqual((cfg.point_cloud_z_range_m, cfg.point_cloud_depth_scale), ([0.12, 1.0], 0.986))
        self.assertEqual((cfg.point_cloud_feature_dim, cfg.point_cloud_hidden_dims), (64, [64, 128, 256]))
        for d in (ROOT / "deploy" / "jetson" / "model", ROOT / "deploy" / "jetson" / "model_v7"):
            if (d / "config.json").exists():
                self.assertFalse(DiffusionConfig(**json.loads((d / "config.json").read_text())).point_cloud_input)

    def test_validation(self):
        for bad in (dict(point_cloud_z_range_m=[1.0, 0.1]), dict(point_cloud_min_points=0),
                    dict(point_cloud_min_points=N_PTS + 1), dict(point_cloud_hidden_dims=[]),
                    dict(point_cloud_depth_scale=0.0)):
            with self.assertRaises(ValueError, msg=str(bad)):
                pc_config(**bad)

    def test_save_and_load_keeps_cloud(self):
        cfg = pc_config(state_conditioning="dropout", point_cloud_z_range_m=[0.2, 0.9])
        policy = DiffusionPolicy(cfg, dataset_stats=tiny_stats(cfg))
        with tempfile.TemporaryDirectory() as td:
            policy.save_pretrained(td)
            saved = json.loads((Path(td) / "config.json").read_text())
            self.assertTrue(saved["point_cloud_input"])
            self.assertEqual(saved["point_cloud_z_range_m"], [0.2, 0.9])
            loaded = DiffusionPolicy.from_pretrained(td)
        self.assertTrue(loaded.config.point_cloud_input)
        self.assertEqual(loaded.config.point_cloud_hidden_dims, [8, 16, 32])
        a, b = policy.state_dict(), loaded.state_dict()
        self.assertEqual(set(a), set(b))
        self.assertTrue(any(k.startswith("diffusion.point_encoder.") for k in a))
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]), k)
        self.assertEqual(pc.PointCloudParams.from_config(loaded.config).z_max_m, 0.9)


# ----------------------------------------------------------------------------------------------------------------------
# 8. Dataset
# ----------------------------------------------------------------------------------------------------------------------
def make_depth_dataset(td: str, lengths=(7, 9), with_depth: bool = True, size_depth: int = 256) -> str:
    path = str(Path(td) / "ds.zarr")
    root = zarr.open_group(path, mode="w")
    rng = np.random.default_rng(0)
    for e, t_len in enumerate(lengths):
        g = root.create_group(f"episode_{e}")
        g.create_dataset("image", data=rng.integers(0, 255, (t_len, 256, 256, 3), dtype=np.uint8), chunks=(1, 256, 256, 3))
        g.create_dataset("state", data=rng.normal(size=(t_len, 8)).astype(np.float32))
        g.create_dataset("action", data=rng.normal(size=(t_len, 9)).astype(np.float32))
        if with_depth:
            depth = rng.integers(200, 900, (t_len, size_depth, size_depth)).astype(np.uint16)
            g.create_dataset("depth", data=depth, chunks=(1, size_depth, size_depth))
            g.attrs["camera_K_256"] = K256
    return path


class DatasetCloudTest(unittest.TestCase):
    def test_keys_shapes_and_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            src = make_depth_dataset(td)
            ds = ZarrDataset(src, n_obs_steps=2, h_act=4, point_cloud=dict(n_points=N_PTS, min_points=MIN_PTS),
                             proprio_dropout_prob=0.0)
            it = ds[3]
            self.assertEqual(tuple(it["observation.points"].shape), (2, N_PTS, 3))
            self.assertEqual(it["observation.points"].dtype, torch.float32)
            self.assertEqual(tuple(it["observation.points_valid"].shape), (2, N_PTS))
            self.assertEqual(it["observation.points_valid"].dtype, torch.bool)
            self.assertTrue(it["observation.points_valid"].all())
            name, fi = ds.frames[3]
            expect = pc.build_cloud_frame(np.asarray(zarr.open_group(src, mode="r")[name]["depth"][fi]), K256,
                                          ds.point_cloud, pc.frame_rng(0, int(name.split("_")[-1]), fi))
            np.testing.assert_array_equal(it["observation.points"][1].numpy(), expect[0])
            batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, num_workers=0)))
            self.assertEqual(tuple(batch["observation.points"].shape), (4, 2, N_PTS, 3))
            self.assertFalse(any("points" in k for k in ZarrDataset(src, n_obs_steps=2, h_act=4)[0]))   # sin nube: no cambia

    def test_clear_error_without_depth(self):
        with tempfile.TemporaryDirectory() as td:
            src = make_depth_dataset(td, with_depth=False)
            with self.assertRaisesRegex(ValueError, "depth"):
                ZarrDataset(src, n_obs_steps=2, h_act=4, point_cloud=dict(n_points=N_PTS))
            (Path(td) / "small").mkdir()
            bad = make_depth_dataset(str(Path(td) / "small"), size_depth=64)
            with self.assertRaisesRegex(ValueError, "256"):
                ZarrDataset(bad, n_obs_steps=2, h_act=4, point_cloud=dict(n_points=N_PTS))


# ----------------------------------------------------------------------------------------------------------------------
# 9. Paridad entrenamiento / robot
# ----------------------------------------------------------------------------------------------------------------------
class ParityTest(unittest.TestCase):
    def test_k256_matches_the_dataset_builder_convention(self):
        import combined_dataset_lib as L
        np.testing.assert_allclose(pc.scale_intrinsics(K640, 640, 480, 256), L.k256_from_k640(K640, 640, 480, 256))
        ref = Path(ROOT / "datasets" / "demonstrations_real_v8v9fd_xarm5_2026-12-06.zarr")
        if ref.exists():
            g = zarr.open_group(str(ref), mode="r")
            ep = g[sorted(g.group_keys())[0]]
            np.testing.assert_allclose(pc.scale_intrinsics(ep.attrs["camera_K_640"], 640, 480, 256),
                                       ep.attrs["camera_K_256"], rtol=1e-9)

    def test_same_640x480_depth_same_cloud_by_dataset_and_node_paths(self):
        import cv2
        rng = np.random.default_rng(0)
        depth640 = rng.integers(150, 950, (480, 640)).astype(np.uint16)
        depth640[100:200, 300:400] = 0
        # ruta del armado del dataset (build_combined_training_set.py): cv2.resize(INTER_NEAREST) y guardado en zarr
        built = cv2.resize(depth640, (256, 256), interpolation=cv2.INTER_NEAREST)
        np.testing.assert_array_equal(pc.resize_depth(depth640, 256), built)
        p = params(n_points=1024, min_points=64, depth_scale=0.986)
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "ds.zarr")
            g = zarr.open_group(path, mode="w").create_group("episode_0")
            g.create_dataset("image", data=np.zeros((2, 256, 256, 3), np.uint8))
            g.create_dataset("state", data=np.zeros((2, 8), np.float32))
            g.create_dataset("action", data=np.zeros((2, 9), np.float32))
            g.create_dataset("depth", data=np.stack([built, built]))
            g.attrs["camera_K_256"] = pc.scale_intrinsics(K640, 640, 480, 256)
            ds = ZarrDataset(path, n_obs_steps=2, h_act=2, point_cloud=p, point_cloud_seed=5, proprio_dropout_prob=0.0)
            from_dataset = ds[0]["observation.points"][1].numpy()
        # ruta del robot: profundidad 640x480 del tópico -> resize_depth -> misma función, misma semilla
        from_node = pc.build_cloud_frame(pc.resize_depth(depth640), pc.scale_intrinsics(K640, 640, 480, 256), p,
                                         pc.frame_rng(5, 0, 1))[0]
        np.testing.assert_array_equal(from_dataset, from_node)


if __name__ == "__main__":
    unittest.main()
