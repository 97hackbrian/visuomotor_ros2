"""Fase F0 del modelo: condicionamiento por el estado (full / none / dropout) y pérdida auxiliar de geometría.

* Regresión exacta del modelo desplegado (e125) y de v7 contra ``tests/fixtures/e125_reference.npz`` (generado ANTES de
  los cambios con ``tests/fixtures/make_e125_reference.py``); requiere CUDA, los modelos y la copia congelada de v8.
* El resto usa un modelo diminuto sintético (CPU; la parte CUDA se omite sin GPU).
"""

import importlib.util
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

from visuomotor_core.dataset.zarr_dataset import ZarrDataset, aux_normalization_stats  # noqa: E402
from visuomotor_core.models.config import DiffusionConfig  # noqa: E402
from visuomotor_core.models.dppo_adapter import DPPOPolicyAdapter  # noqa: E402
from visuomotor_core.models.diffusion_policy import DiffusionModel, DiffusionPolicy  # noqa: E402

REF = ROOT / "tests" / "fixtures" / "e125_reference.npz"
GEN = ROOT / "tests" / "fixtures" / "make_e125_reference.py"
E125 = ROOT / "deploy" / "jetson" / "model"
V7 = ROOT / "deploy" / "jetson" / "model_v7"
DATASET = ROOT / "datasets" / "demonstrations_real_v8_xarm5_2026-11-27.zarr"
HAS_CUDA = torch.cuda.is_available()

IMG, CROP = 64, 56          # imagen y recorte diminutos para los modelos sintéticos
N_PTS, N_FG = 24, 12


def tiny_config(**kw) -> DiffusionConfig:
    base = dict(
        input_shapes={"observation.image": [3, IMG, IMG], "observation.state": [8]},
        output_shapes={"action": [9]}, crop_shape=(CROP, CROP), down_dims=(16, 32, 64), n_groups=8,
        diffusion_step_embed_dim=16, num_inference_steps=3, horizon=16, n_action_steps=3)
    base.update(kw)
    return DiffusionConfig(**base)


def tiny_stats(cfg: DiffusionConfig) -> dict:
    s = cfg.input_shapes["observation.state"][0]
    a = cfg.output_shapes["action"][0]
    return {"observation.image": {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.5)},
            "observation.state": {"mean": torch.zeros(s), "std": torch.ones(s), "min": -torch.ones(s),
                                  "max": torch.ones(s)},
            "action": {"mean": torch.zeros(a), "std": torch.ones(a), "min": -torch.ones(a), "max": torch.ones(a)}}


def make_batch(cfg: DiffusionConfig, b: int = 4, aux: bool = False, seed: int = 0, uv_inside_crop: bool = False) -> dict:
    g = torch.Generator().manual_seed(seed)
    n = cfg.n_obs_steps
    batch = {"observation.image": torch.rand(b, n, 3, IMG, IMG, generator=g),
             "observation.state": torch.randn(b, n, 8, generator=g),
             "action": torch.randn(b, cfg.horizon, 9, generator=g).clamp(-1, 1),
             "action_is_pad": torch.zeros(b, cfg.horizon, dtype=torch.bool)}
    if aux:
        lo, hi = ((IMG - CROP) // 2 + 1, (IMG + CROP) // 2 - 1) if uv_inside_crop else (0, IMG)
        for tag, k in (("", N_PTS), ("fg_", N_FG)):
            batch[f"aux.{tag}points"] = torch.rand(b, n, k, 3, generator=g) * 0.4
            batch[f"aux.{'points_uv' if tag == '' else 'fg_uv'}"] = torch.randint(lo, hi, (b, n, k, 2), generator=g)
            batch[f"aux.{'points_valid' if tag == '' else 'fg_valid'}"] = torch.ones(b, n, k, dtype=torch.bool)
    return batch


def aux_config(**kw) -> DiffusionConfig:
    base = dict(aux_geometry=True, aux_points=N_PTS, aux_fg_points=N_FG, aux_hidden_dim=32, aux_min_valid_points=4,
                aux_points_mean=[0.2, 0.2, 0.2], aux_points_std=[0.1, 0.1, 0.1])
    base.update(kw)
    return tiny_config(**base)


def finite_grads(model: torch.nn.Module) -> bool:
    gs = [p.grad for p in model.parameters() if p.grad is not None]
    return len(gs) > 0 and all(torch.isfinite(g).all() for g in gs)


# ------------------------------------------------------------------------------------------------------------------
# 1. Regresión contra el npz
# ------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(HAS_CUDA and REF.exists() and (E125 / "model.safetensors").exists()
                     and (V7 / "model.safetensors").exists() and DATASET.exists(),
                     "requiere CUDA, e125, v7, el npz de referencia y la copia congelada de v8")
class RegressionTest(unittest.TestCase):
    maxdiff: dict = {}

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("make_e125_reference", GEN)
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        ref = np.load(REF)
        inp = {k[3:]: ref[k] for k in ref.files if k.startswith("in_")}
        cls.ref = ref
        cls.new = gen.compute_outputs(inp, str(DATASET), str(E125), str(V7), torch.device("cuda"))

    def test_outputs_identical_to_reference(self):
        for k, v in self.new.items():
            r = self.ref[k]
            d = float(np.abs(np.asarray(v, dtype=np.float64) - np.asarray(r, dtype=np.float64)).max())
            self.maxdiff[k] = d
            if k == "b_e125_grad_norm":      # atomics de los gradientes de convolución: ruido ~1e-8 entre corridas
                self.assertLessEqual(d / abs(float(r)), 1e-6, k)
            else:
                self.assertLessEqual(d, 1e-6, k)
        print("\nDIFERENCIAS MAX. DE LA REGRESION:", json.dumps(self.maxdiff, indent=1))


# ------------------------------------------------------------------------------------------------------------------
# 2-3. Formas, dimensión de la condición, dropout
# ------------------------------------------------------------------------------------------------------------------
class ConditioningTest(unittest.TestCase):
    def test_cond_dim_and_forward_backward(self):
        for mode, dim in (("full", 144), ("none", 128), ("dropout", 146)):
            cfg = tiny_config(state_conditioning=mode)
            m = DiffusionModel(cfg)
            self.assertEqual(m.global_cond_dim, dim, mode)
            b = make_batch(cfg)
            feats = torch.rand(4, 2, 64)
            self.assertEqual(tuple(m.build_global_cond(feats, b["observation.state"]).shape), (4, dim), mode)
            m.train()
            loss = m.compute_loss(b)
            self.assertTrue(torch.isfinite(loss), mode)
            loss.backward()
            self.assertTrue(finite_grads(m), mode)
            m.eval()
            with torch.no_grad():
                acts = m.generate_actions({"observation.image": b["observation.image"],
                                           "observation.state": b["observation.state"]}, return_full_horizon=True)
            self.assertEqual(tuple(acts.shape), (4, 15, 9))
            self.assertTrue(torch.isfinite(acts).all())

    def test_full_is_historic_order(self):
        m = DiffusionModel(tiny_config())
        f, s = torch.rand(3, 2, 64), torch.randn(3, 2, 8)
        expected = torch.cat([f.flatten(1), s.flatten(1)], dim=-1)
        self.assertTrue(torch.equal(m.build_global_cond(f, s), expected))

    def test_dropout_only_in_training_and_fraction(self):
        cfg = tiny_config(state_conditioning="dropout", state_dropout_dims=[2], state_dropout_p=0.5)
        m = DiffusionModel(cfg)
        b, n = 4000, 2
        f, s = torch.rand(b, n, 64), torch.randn(b, n, 8) + 3.0
        torch.manual_seed(0)
        m.train()
        c = m.build_global_cond(f, s)
        ind = c[:, -n:]
        st = c[:, 128:128 + 16].view(b, n, 8)
        self.assertEqual(set(ind.unique().tolist()), {0.0, 1.0})
        self.assertEqual(ind[:, 0].tolist(), ind[:, 1].tolist())            # el mismo para los n cuadros
        masked = ind[:, 0] == 0
        self.assertAlmostEqual(masked.float().mean().item(), 0.5, delta=0.04)
        self.assertTrue((st[masked][:, :, 2] == 0).all())                   # la z pasa a la media (0 normalizado)
        self.assertTrue(torch.equal(st[masked][:, :, [0, 1, 3, 4, 5, 6, 7]], s[masked][:, :, [0, 1, 3, 4, 5, 6, 7]]))
        self.assertTrue(torch.equal(st[~masked], s[~masked]))
        # evaluación: sin cambios e indicador 1
        m.eval()
        c = m.build_global_cond(f, s)
        self.assertTrue((c[:, -n:] == 1).all())
        self.assertTrue(torch.equal(c[:, 128:144], s.flatten(1)))
        # máscara en inferencia: todas enmascaradas, indicador 0
        m.state_mask_at_inference = True
        c = m.build_global_cond(f, s)
        self.assertTrue((c[:, -n:] == 0).all())
        self.assertTrue((c[:, 128:144].view(b, n, 8)[:, :, 2] == 0).all())
        self.assertTrue(torch.equal(c[:, 128:144].view(b, n, 8)[:, :, 0], s[:, :, 0]))

    def test_state_mask_buffer_not_in_state_dict(self):
        sd = DiffusionModel(tiny_config(state_conditioning="dropout")).state_dict()
        self.assertFalse(any(k.startswith(("state_keep_mask", "aux_")) for k in sd))
        # un checkpoint 'full' no gana claves por esta fase
        full = set(DiffusionModel(tiny_config()).state_dict())
        self.assertFalse(any("aux" in k or "mask" in k for k in full))

    def test_config_validation(self):
        for bad in (dict(state_conditioning="x"), dict(aux_frames="x"), dict(state_dropout_p=1.5),
                    dict(state_conditioning="dropout", state_dropout_dims=[99]),
                    dict(aux_points_mean=[0.0, 0.0])):
            with self.assertRaises(ValueError, msg=str(bad)):
                tiny_config(**bad)


# ------------------------------------------------------------------------------------------------------------------
# 4. CUDA Graph
# ------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(HAS_CUDA, "requiere CUDA")
class CudaGraphModesTest(unittest.TestCase):
    def _check(self, cfg, mask=None):
        m = DiffusionModel(cfg).cuda().eval()
        if mask is not None:
            m.state_mask_at_inference = mask
        b = {k: v.cuda() for k, v in make_batch(cfg, b=2).items()}
        inp = {"observation.image": b["observation.image"], "observation.state": b["observation.state"]}
        torch.manual_seed(5)
        eager = m.generate_actions(inp, return_full_horizon=True)
        self.assertTrue(m.enable_cuda_graph(batch_size=2))
        torch.manual_seed(5)
        graph = m.generate_actions(inp, return_full_horizon=True)
        torch.testing.assert_close(graph, eager, rtol=0, atol=1e-5)
        return m, inp

    def test_graph_equals_eager_each_mode(self):
        for mode in ("full", "none", "dropout"):
            self._check(tiny_config(state_conditioning=mode))
        self._check(tiny_config(state_conditioning="dropout"), mask=True)

    def test_graph_recaptured_when_mask_changes(self):
        cfg = tiny_config(state_conditioning="dropout")
        m, inp = self._check(cfg)
        first = m._cuda_graph
        torch.manual_seed(5)
        unmasked = m.generate_actions(inp, return_full_horizon=True)
        m.state_mask_at_inference = True
        torch.manual_seed(5)
        masked_graph = m.generate_actions(inp, return_full_horizon=True)
        self.assertIsNot(m._cuda_graph, first)
        self.assertTrue(m._cuda_graph["mask"])
        m.disable_cuda_graph()
        torch.manual_seed(5)
        masked_eager = m.generate_actions(inp, return_full_horizon=True)
        torch.testing.assert_close(masked_graph, masked_eager, rtol=0, atol=1e-5)
        self.assertGreater((masked_graph - unmasked).abs().max().item(), 1e-6)


# ------------------------------------------------------------------------------------------------------------------
# 5. Chamfer sintético
# ------------------------------------------------------------------------------------------------------------------
class ChamferTest(unittest.TestCase):
    def setUp(self):
        self.m = DiffusionModel(aux_config())
        self.mean, self.std = torch.zeros(3), torch.ones(3)

    def chamfer(self, pred, tgt, ok):
        return self.m._chamfer_terms(pred, tgt, ok, self.mean, self.std, with_mm=True)

    @staticmethod
    def spread(n=10, spacing=10.0):
        pts = torch.zeros(1, n, 3)
        pts[0, :, 0] = torch.arange(n) * spacing
        return pts

    def test_equal_sets_zero(self):
        t = self.spread()
        loss, frac, mm = self.chamfer(t.clone(), t, torch.ones(1, 10, dtype=torch.bool))
        self.assertLess(loss.item(), 1e-10)
        self.assertEqual(frac.item(), 1.0)
        self.assertLess(mm.item(), 1e-3)

    def test_known_shift(self):
        t = self.spread()
        pred = t + torch.tensor([0.1, 0.0, 0.0])
        loss, _, mm = self.chamfer(pred, t, torch.ones(1, 10, dtype=torch.bool))
        self.assertAlmostEqual(loss.item(), 2 * 0.01, places=6)            # 0.1^2 en cada sentido, sumados
        self.assertAlmostEqual(mm.item(), 100.0, places=2)                 # 0.1 m = 100 mm

    def test_invalid_garbage_changes_nothing(self):
        t = self.spread()
        pred = t + torch.tensor([0.0, 0.1, 0.0])
        ok = torch.ones(1, 10, dtype=torch.bool)
        base, _, _ = self.chamfer(pred, t, ok)
        garbage = torch.cat([t, pred[:, :5] + 1e-4, torch.full((1, 4, 3), 123.0)], dim=1)   # basura justo sobre la predicción
        ok_g = torch.cat([ok, torch.zeros(1, 9, dtype=torch.bool)], dim=1)
        with_garbage, _, _ = self.chamfer(pred, garbage, ok_g)
        self.assertAlmostEqual(base.item(), with_garbage.item(), places=8)

    def test_frames_below_minimum_excluded(self):
        t = self.spread().repeat(3, 1, 1)
        pred = t + torch.tensor([0.1, 0.0, 0.0])
        ok = torch.ones(3, 10, dtype=torch.bool)
        ok[1, 3:] = False                      # 3 válidos < aux_min_valid_points (4): excluido
        pred[1] += 5.0                         # y con error enorme: no debe contar
        loss, frac, _ = self.chamfer(pred, t, ok)
        self.assertAlmostEqual(loss.item(), 0.02, places=6)
        self.assertAlmostEqual(frac.item(), 2 / 3, places=6)
        none_ok = torch.zeros(3, 10, dtype=torch.bool)
        pred.requires_grad_(True)
        loss0, frac0, _ = self.chamfer(pred, t, none_ok)
        self.assertEqual(loss0.item(), 0.0)
        self.assertEqual(frac0.item(), 0.0)
        loss0.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())


# ------------------------------------------------------------------------------------------------------------------
# 6. Alineación del recorte
# ------------------------------------------------------------------------------------------------------------------
class CropAlignmentTest(unittest.TestCase):
    def _marker_position(self, enc, u, v):
        x = torch.zeros(1, 3, IMG, IMG)
        x[0, :, v, u] = 1.0
        captured = {}
        h = enc.backbone.register_forward_pre_hook(lambda mod, args: captured.setdefault("x", args[0]))
        _, (i, j) = enc(x, return_crop_offset=True)
        h.remove()
        return captured["x"], i, j

    def test_marker_lands_at_v_minus_i_u_minus_j(self):
        enc = DiffusionModel(tiny_config()).rgb_encoder
        for training in (False, True):
            enc.train(training)
            torch.manual_seed(3)
            for _ in range(6):
                u, v = 30, 25
                crop, i, j = self._marker_position(enc, u, v)
                self.assertEqual(tuple(crop.shape[-2:]), (CROP, CROP))
                inside = (i <= v < i + CROP) and (j <= u < j + CROP)
                if inside:
                    pos = (crop[0, 0] == 1).nonzero()
                    self.assertEqual(pos.tolist(), [[v - i, u - j]])
                else:
                    self.assertEqual(crop.sum().item(), 0.0)
            if not training:
                self.assertEqual((i, j), (int(round((IMG - CROP) / 2)),) * 2)

    def test_random_crop_identical_to_torchvision(self):
        import torchvision
        enc = DiffusionModel(tiny_config()).rgb_encoder.train()
        x = torch.rand(2, 3, IMG, IMG)
        for seed in range(5):
            torch.manual_seed(seed)
            ref = torchvision.transforms.RandomCrop((CROP, CROP))(x)
            torch.manual_seed(seed)
            captured = {}
            h = enc.backbone.register_forward_pre_hook(lambda mod, args: captured.setdefault("x", args[0]))
            enc(x)
            h.remove()
            self.assertTrue(torch.equal(captured["x"], ref))

    def test_points_outside_crop_masked(self):
        m = DiffusionModel(aux_config()).eval()
        b_in = make_batch(m.config, aux=True, uv_inside_crop=True)
        b_out = make_batch(m.config, aux=True)
        for k in ("aux.points_uv", "aux.fg_uv"):
            b_out[k] = torch.full_like(b_out[k], 0)          # (0, 0) queda fuera del recorte (offset de 4 px)
        m.compute_loss(b_in)
        self.assertEqual(m.last_loss_terms["aux_frac_full"].item(), 1.0)
        m.compute_loss(b_out)
        self.assertEqual(m.last_loss_terms["aux_frac_full"].item(), 0.0)
        self.assertEqual(m.last_loss_terms["aux_full"].item(), 0.0)


# ------------------------------------------------------------------------------------------------------------------
# Pérdida auxiliar en el modelo
# ------------------------------------------------------------------------------------------------------------------
class AuxLossTest(unittest.TestCase):
    def test_total_loss_terms_and_gradients(self):
        cfg = aux_config(state_conditioning="none")
        m = DiffusionModel(cfg).train()
        b = make_batch(cfg, aux=True, uv_inside_crop=True)
        m.compute_aux_metrics = True
        torch.manual_seed(1)
        loss = m.compute_loss(b)
        t = m.last_loss_terms
        w = m.aux_loss_weight.item()
        expected = t["loss_diffusion"] + w * (cfg.aux_lambda_full * t["aux_full"] + cfg.aux_lambda_fg * t["aux_fg"])
        torch.testing.assert_close(loss.detach(), expected, rtol=1e-5, atol=1e-6)
        for k in ("aux_nn_mm_full", "aux_nn_mm_fg", "aux_frac_full", "aux_frac_fg"):
            self.assertIn(k, t)
        self.assertGreater(t["aux_nn_mm_full"].item(), 0)
        loss.backward()
        self.assertTrue(finite_grads(m))
        self.assertGreater(sum(p.grad.abs().sum() for p in m.aux_decoder.parameters()).item(), 0)
        self.assertEqual(m.aux_decoder.trunk[0].in_features, m.rgb_encoder.feature_dim)   # entra Z, no el estado
        # w = 0: el aporte desaparece
        m.zero_grad()
        m.aux_loss_weight.fill_(0.0)
        torch.manual_seed(1)
        l0 = m.compute_loss(b)
        torch.testing.assert_close(l0.detach(), m.last_loss_terms["loss_diffusion"], rtol=1e-6, atol=1e-7)

    def test_chunking_does_not_change_loss_or_gradients(self):
        res = []
        for chunk in (1, 3, 100):
            cfg = aux_config(state_conditioning="none", aux_chunk_frames=chunk)
            torch.manual_seed(0)
            m = DiffusionModel(cfg).train()
            b = make_batch(cfg, aux=True, uv_inside_crop=True, b=5)
            torch.manual_seed(1)
            loss = m.compute_loss(b)
            loss.backward()
            res.append((loss.detach(), m.aux_decoder.head_full.weight.grad.clone(), m.rgb_encoder.out.weight.grad.clone()))
        for r in res[1:]:
            for x, y in zip(res[0], r):
                torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-6)

    def test_batch_without_aux_keys_is_plain_diffusion(self):
        cfg = aux_config()
        m = DiffusionModel(cfg).train()
        b = make_batch(cfg, aux=False)
        torch.manual_seed(2)
        loss = m.compute_loss(b)
        self.assertEqual(set(m.last_loss_terms), {"loss_diffusion"})
        torch.testing.assert_close(loss.detach(), m.last_loss_terms["loss_diffusion"])

    def test_aux_frames_current(self):
        for frames, expected in (("all", 0.5), ("current", 1.0)):
            cfg = aux_config(aux_frames=frames)
            m = DiffusionModel(cfg).eval()
            b = make_batch(cfg, aux=True, uv_inside_crop=True)
            b["aux.points_valid"][:, 0] = False             # el cuadro anterior sin objetivos
            b["aux.fg_valid"][:, 0] = False
            m.compute_loss(b)
            self.assertAlmostEqual(m.last_loss_terms["aux_frac_full"].item(), expected, places=6, msg=frames)

    def test_no_fg_head(self):
        cfg = aux_config(aux_fg_points=0)
        m = DiffusionModel(cfg).train()
        loss = m.compute_loss(make_batch(cfg, aux=True, uv_inside_crop=True))
        self.assertNotIn("aux_fg", m.last_loss_terms)
        self.assertTrue(torch.isfinite(loss))

    def test_decoder_never_runs_in_inference(self):
        cfg = aux_config(state_conditioning="dropout")
        policy = DiffusionPolicy(cfg, dataset_stats=tiny_stats(cfg)).eval()

        def boom(*a, **k):
            raise AssertionError("el decodificador auxiliar corrió en inferencia")
        policy.diffusion.aux_decoder.register_forward_hook(boom)
        b = make_batch(cfg, b=1)
        torch.manual_seed(0)
        policy.predict_chunk({"observation.image": b["observation.image"], "observation.state": b["observation.state"]})
        policy.reset()
        for t in range(3):
            policy.select_action({"observation.image": b["observation.image"][:, 0],
                                  "observation.state": b["observation.state"][:, 0]})
        if HAS_CUDA:
            p = policy.cuda()
            self.assertTrue(p.enable_cuda_graph(batch_size=1))
            p.predict_chunk({"observation.image": b["observation.image"].cuda(),
                             "observation.state": b["observation.state"].cuda()})

    def test_policy_forward_passes_aux_keys_through(self):
        cfg = aux_config()
        policy = DiffusionPolicy(cfg, dataset_stats=tiny_stats(cfg)).train()
        b = make_batch(cfg, aux=True, uv_inside_crop=True)
        out = policy.forward(b)
        self.assertIn("aux_full", out["loss_terms"])
        self.assertEqual(out["loss"].dim(), 0)
        n = policy.normalize_inputs(dict(b))
        n = policy.normalize_targets(n)
        for k in b:
            if k.startswith("aux."):
                self.assertTrue(torch.equal(n[k], b[k]), k)


# ------------------------------------------------------------------------------------------------------------------
# 7. Config viejo / guardar y cargar
# ------------------------------------------------------------------------------------------------------------------
class ConfigCompatTest(unittest.TestCase):
    def test_old_config_loads_as_full(self):
        old = {"input_shapes": {"observation.image": [3, 256, 256], "observation.state": [8]},
               "output_shapes": {"action": [9]}, "n_obs_steps": 2, "horizon": 16}
        cfg = DiffusionConfig(**old)
        self.assertEqual(cfg.state_conditioning, "full")
        self.assertFalse(cfg.aux_geometry)
        self.assertFalse(cfg.state_mask_at_inference)
        if (E125 / "config.json").exists():
            for d in (E125, V7):
                cfg = DiffusionConfig(**json.loads((d / "config.json").read_text()))
                self.assertEqual(cfg.state_conditioning, "full", d)
                self.assertFalse(cfg.aux_geometry, d)

    def test_save_and_load_with_aux_decoder(self):
        cfg = aux_config(state_conditioning="dropout", state_dropout_dims=[2, 3], state_dropout_p=0.3)
        policy = DiffusionPolicy(cfg, dataset_stats=tiny_stats(cfg))
        with tempfile.TemporaryDirectory() as td:
            policy.save_pretrained(td)
            saved = json.loads((Path(td) / "config.json").read_text())
            self.assertEqual(saved["state_conditioning"], "dropout")
            self.assertEqual(saved["state_dropout_dims"], [2, 3])
            self.assertTrue(saved["aux_geometry"])
            self.assertEqual(saved["aux_points_mean"], [0.2, 0.2, 0.2])
            loaded = DiffusionPolicy.from_pretrained(td)
        self.assertEqual(loaded.config.state_conditioning, "dropout")
        self.assertEqual(loaded.config.state_dropout_dims, [2, 3])
        self.assertAlmostEqual(loaded.config.state_dropout_p, 0.3)
        self.assertEqual(loaded.config.aux_points_std, [0.1, 0.1, 0.1])
        self.assertIsNotNone(loaded.diffusion.aux_decoder)
        a, b = policy.state_dict(), loaded.state_dict()
        self.assertEqual(set(a), set(b))
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]), k)
        self.assertIn("diffusion.aux_decoder.head_full.weight", a)


# ------------------------------------------------------------------------------------------------------------------
# 8. Dataset con sidecar sintético
# ------------------------------------------------------------------------------------------------------------------
def make_source_and_sidecar(td: str, lengths=(7, 9), t_mismatch=False, stamp_shift=0.0):
    src_p, aux_p = str(Path(td) / "src.zarr"), str(Path(td) / "geom.zarr")
    src, aux = zarr.open_group(src_p, mode="w"), zarr.open_group(aux_p, mode="w")
    rng = np.random.default_rng(0)
    fp, sums = [], {}
    for e, T in enumerate(lengths):
        g = src.create_group(f"episode_{e}")
        g.create_dataset("image", data=rng.integers(0, 255, (T, 256, 256, 3), dtype=np.uint8), chunks=(1, 256, 256, 3))
        g.create_dataset("state", data=rng.normal(size=(T, 8)).astype(np.float32))
        g.create_dataset("action", data=rng.normal(size=(T, 9)).astype(np.float32))
        stamps = 1000.0 * e + np.arange(T) * 0.05
        g.create_dataset("image_stamp", data=stamps)
        a = aux.create_group(f"episode_{e}")
        Ta = T + 1 if (t_mismatch and e == 1) else T
        pts = rng.uniform(0.0, 0.5, (Ta, 40, 3)).astype(np.float32)
        a.create_dataset("points", data=pts, chunks=(1, 40, 3))
        a.create_dataset("points_uv", data=rng.integers(0, 256, (Ta, 40, 2), dtype=np.uint8), chunks=(1, 40, 2))
        valid = rng.random((Ta, 40)) > 0.2
        a.create_dataset("points_valid", data=valid, chunks=(1, 40))
        fgp = rng.uniform(0.0, 0.5, (Ta, 16, 3)).astype(np.float32)
        a.create_dataset("fg_points", data=fgp, chunks=(1, 16, 3))
        a.create_dataset("fg_uv", data=rng.integers(0, 256, (Ta, 16, 2), dtype=np.uint8), chunks=(1, 16, 2))
        fgv = rng.random((Ta, 16)) > 0.3
        a.create_dataset("fg_valid", data=fgv, chunks=(1, 16))
        pv, fv = pts[valid].astype(np.float64), fgp[fgv].astype(np.float64)
        a.attrs.update({"full_sum": pv.sum(0).tolist(), "full_sumsq": (pv ** 2).sum(0).tolist(), "full_count": len(pv),
                        "fg_sum": fv.sum(0).tolist(), "fg_sumsq": (fv ** 2).sum(0).tolist(), "fg_count": len(fv)})
        sums[e] = (pv, fv)
        fp.append({"episode": f"episode_{e}", "T": T,
                   "first_last_image_stamp": [float(stamps[0]) + (stamp_shift if e == 0 else 0.0), float(stamps[-1])]})
    aux.attrs.update({"fingerprint": fp, "fps_order": "greedy"})
    return src_p, aux_p, sums


class DatasetSidecarTest(unittest.TestCase):
    def test_keys_shapes_and_values(self):
        with tempfile.TemporaryDirectory() as td:
            src, aux, _ = make_source_and_sidecar(td)
            ds = ZarrDataset(src, n_obs_steps=2, h_act=4, aux_root=aux, aux_points=32, aux_fg_points=8,
                             proprio_dropout_prob=0.0)
            it = ds[3]
            self.assertEqual(tuple(it["aux.points"].shape), (2, 32, 3))
            self.assertEqual(it["aux.points"].dtype, torch.float32)
            self.assertEqual(tuple(it["aux.points_uv"].shape), (2, 32, 2))
            self.assertEqual(it["aux.points_uv"].dtype, torch.int64)
            self.assertEqual(tuple(it["aux.points_valid"].shape), (2, 32))
            self.assertEqual(it["aux.points_valid"].dtype, torch.bool)
            self.assertEqual(tuple(it["aux.fg_points"].shape), (2, 8, 3))
            self.assertEqual(tuple(it["aux.fg_uv"].shape), (2, 8, 2))
            self.assertEqual(tuple(it["aux.fg_valid"].shape), (2, 8))
            # alineado con los cuadros de observación [t - 1, t]
            name, fi = ds.frames[3]
            sc = zarr.open_group(aux, mode="r")[name]
            np.testing.assert_array_equal(it["aux.points"].numpy(), np.asarray(sc["points"][fi - 1:fi + 1, :32]))
            # sin límites (None): todos los puntos del sidecar
            ds_all = ZarrDataset(src, n_obs_steps=2, h_act=4, aux_root=aux, proprio_dropout_prob=0.0)
            self.assertEqual(tuple(ds_all[0]["aux.points"].shape), (2, 40, 3))
            self.assertEqual(tuple(ds_all[0]["aux.fg_points"].shape), (2, 16, 3))
            # sin aux_root el dataset no cambia
            self.assertFalse(any(k.startswith("aux.") for k in ZarrDataset(src, n_obs_steps=2, h_act=4)[0]))

    def test_dataloader_collates_aux(self):
        with tempfile.TemporaryDirectory() as td:
            src, aux, _ = make_source_and_sidecar(td)
            ds = ZarrDataset(src, n_obs_steps=2, h_act=4, aux_root=aux, aux_points=16, aux_fg_points=8)
            batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, num_workers=0)))
            self.assertEqual(tuple(batch["aux.points"].shape), (4, 2, 16, 3))
            self.assertEqual(tuple(batch["aux.fg_valid"].shape), (4, 2, 8))

    def test_fingerprint_mismatch_raises(self):
        for kw in (dict(t_mismatch=True), dict(stamp_shift=0.5)):
            with tempfile.TemporaryDirectory() as td:
                src, aux, _ = make_source_and_sidecar(td, **kw)
                with self.assertRaisesRegex(ValueError, "NO corresponde|cuadros"):
                    ZarrDataset(src, n_obs_steps=2, h_act=4, aux_root=aux)

    def test_image_size_must_be_256(self):
        with tempfile.TemporaryDirectory() as td:
            src, aux, _ = make_source_and_sidecar(td)
            with self.assertRaisesRegex(ValueError, "256"):
                ZarrDataset(src, n_obs_steps=2, h_act=4, aux_root=aux, image_size=128)

    def test_sidecar_is_read_only(self):
        with tempfile.TemporaryDirectory() as td:
            src, aux, _ = make_source_and_sidecar(td)
            ds = ZarrDataset(src, n_obs_steps=2, h_act=4, aux_root=aux)
            with self.assertRaises(Exception):
                ds.aux["episode_0"]["points"][0, 0, 0] = 1.0

    def test_normalization_stats_exact_per_partition(self):
        with tempfile.TemporaryDirectory() as td:
            src, aux, sums = make_source_and_sidecar(td)
            for eps, ids in ((None, [0, 1]), (["episode_1"], [1])):
                st = aux_normalization_stats(aux, eps)
                pv = np.concatenate([sums[i][0] for i in ids])
                fv = np.concatenate([sums[i][1] for i in ids])
                np.testing.assert_allclose(st["full"]["mean"], pv.mean(0), rtol=1e-9)
                np.testing.assert_allclose(st["full"]["std"], pv.std(0), rtol=1e-6)
                np.testing.assert_allclose(st["fg"]["mean"], fv.mean(0), rtol=1e-9)
                np.testing.assert_allclose(st["fg"]["std"], fv.std(0), rtol=1e-6)
                self.assertEqual(st["full"]["count"], len(pv))


# ------------------------------------------------------------------------------------------------------------------
# 9. dppo_adapter
# ------------------------------------------------------------------------------------------------------------------
class DppoAdapterTest(unittest.TestCase):
    def test_same_condition_as_model(self):
        for mode, dim in (("full", 144), ("none", 128), ("dropout", 146)):
            cfg = tiny_config(state_conditioning=mode)
            m = DiffusionModel(cfg).eval()
            b = make_batch(cfg)
            with torch.no_grad():
                got = DPPOPolicyAdapter._build_global_cond(None, m, b)
                feats = m.rgb_encoder(b["observation.image"].flatten(0, 1)).view(4, 2, -1)
                ref = m.build_global_cond(feats, b["observation.state"])
            self.assertEqual(got.shape[-1], dim)
            self.assertTrue(torch.equal(got, ref), mode)
            if mode == "full":     # el orden histórico: [imagen, estado]
                self.assertTrue(torch.equal(got, torch.cat([feats.flatten(1), b["observation.state"].flatten(1)], -1)))


if __name__ == "__main__":
    unittest.main()
