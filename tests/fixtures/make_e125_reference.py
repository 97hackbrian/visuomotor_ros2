#!/usr/bin/env python3
"""Genera ``tests/fixtures/e125_reference.npz``: salidas de REFERENCIA del código de modelo, para la regresión.

Se corre ANTES de tocar ``diffusion_policy.py`` (PASO 0 del encargo F0) con el modelo desplegado (e125) y el v7, en la GPU.
Después de los cambios, ``tests/test_state_conditioning_aux.py`` compara contra este npz (diferencia máx. <= 1e-6).

Entradas: dos episodios de validación de la copia congelada de v8, 4 ventanas cada uno, armadas con ``ZarrDataset``
(``relative_ee``, sin dropout propioceptivo ni jitter). Guarda las entradas (imagen uint8, estado y acción crudos) y:
  (a)  ``generate_actions`` en eval y eager (horizonte completo), con ruido de semilla fija.
  (b)  ``compute_loss`` en modo train (recorte aleatorio + ruido, semilla fija) y la norma de gradiente.
  (c)  20 pasos de ``select_action`` con el ensamble temporal (parámetros de ``jetson_policy_params.yaml``); las
       imágenes se releen de la fuente por ``c_in_frames`` (el npz debe pesar < 2 MB).
  (d)  lo mismo que (a) con el CUDA Graph.
  (e)  ``DPPOPolicyAdapter._build_global_cond`` (eval y train con semilla) para un lote.
  v7: solo (a).

Uso (contenedor):
    python3 tests/fixtures/make_e125_reference.py [--out tests/fixtures/e125_reference.npz]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "visuomotor_core"))

from visuomotor_core.dataset.zarr_dataset import ZarrDataset  # noqa: E402
from visuomotor_core.models.dppo_adapter import DPPOPolicyAdapter  # noqa: E402
from visuomotor_core.models.diffusion_policy import DiffusionPolicy  # noqa: E402

DATASET = "datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr"
EPISODES = ("episode_7", "episode_17")
WINDOWS_PER_EPISODE = 4
DDIM_STEPS = 5          # los de jetson_policy_params.yaml
N_ACTION_STEPS = 3
TE_K = 0.0
SEED_A, SEED_B, SEED_C, SEED_D, SEED_E = 1234, 4321, 7, 1234, 99
SELECT_STEPS = 20
SELECT_START_FRAME = 60


def build_inputs(dataset_path: str):
    """Ventanas reales: dict de arrays numpy (imagen uint8 [B,2,3,H,W], estado, acción)."""
    rows = []
    for ep in EPISODES:
        ds = ZarrDataset(dataset_path, n_obs_steps=2, h_act=16, episodes=[ep], action_representation="relative_ee",
                         proprio_dropout_prob=0.0, color_jitter=None)
        n = len(ds)
        for i in np.linspace(0, n - 1, WINDOWS_PER_EPISODE).astype(int):
            rows.append(ds[int(i)])
    return {
        "image_u8": np.stack([np.round(r["observation.image"].numpy() * 255.0).astype(np.uint8) for r in rows]),
        "state": np.stack([r["observation.state"].numpy() for r in rows]),
        "action": np.stack([r["action"].numpy() for r in rows]),
        "action_is_pad": np.stack([r["action_is_pad"].numpy() for r in rows]),
    }


def to_batch(inp, device):
    # Las imágenes conservan la disposición en memoria del pipeline real (HWC por cuadro, vista permutada a [B,n,C,H,W]):
    # cuDNN usa núcleos NHWC y el resultado cambia ~1e-3 respecto a la disposición contigua (NCHW).
    img = torch.from_numpy(np.ascontiguousarray(inp["image_u8"].transpose(0, 1, 3, 4, 2))).permute(0, 1, 4, 2, 3)
    return {"observation.image": img.to(device).float() / 255.0,
            "observation.state": torch.from_numpy(inp["state"]).to(device),
            "action": torch.from_numpy(inp["action"]).to(device),
            "action_is_pad": torch.from_numpy(inp["action_is_pad"]).to(device)}


def load(path, device):
    p = DiffusionPolicy.from_pretrained(path)
    p.diffusion.num_inference_steps = DDIM_STEPS
    return p.to(device).eval()


def gen_actions(policy, batch):
    nb = policy.normalize_inputs(dict(batch))
    nb["observation.image"] = nb[policy.input_image_key]
    with torch.no_grad():
        return policy.diffusion.generate_actions(
            {"observation.image": nb["observation.image"], "observation.state": nb["observation.state"]},
            return_full_horizon=True)


def compute_outputs(inp, dataset_path, e125_path, v7_path, device):
    """Salidas (a)-(e) y v7 (a) del código ACTUAL para las entradas ``inp``; las usa también la prueba de regresión."""
    return _compute_outputs(inp, dataset_path, e125_path, v7_path, device)


def _compute_outputs(inp, dataset_path, e125_path, v7_path, device):
    batch = to_batch(inp, device)
    out = {}

    policy = load(e125_path, device)
    # (a) eager, eval
    torch.manual_seed(SEED_A)
    out["a_e125_generate_full"] = gen_actions(policy, batch).float().cpu().numpy()
    torch.manual_seed(SEED_A)
    with torch.no_grad():
        out["a_e125_predict_chunk"] = policy.predict_chunk(dict(batch)).float().cpu().numpy()

    # (b) compute_loss en modo train (recorte aleatorio + ruido) y norma del gradiente
    policy.train()
    torch.manual_seed(SEED_B)
    loss = policy.forward(dict(batch))["loss"]
    loss.backward()
    gnorm = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in policy.parameters() if p.grad is not None))
    out["b_e125_loss"] = np.array(loss.item(), dtype=np.float64)
    out["b_e125_grad_norm"] = np.array(gnorm.item(), dtype=np.float64)
    policy.zero_grad(set_to_none=True)
    policy.eval()

    # (c) select_action con ensamble temporal: 20 pasos consecutivos del episodio 7 (cuadros releídos de la fuente)
    g = __import__("zarr").open_group(dataset_path, mode="r")[EPISODES[0]]
    frames = np.arange(SELECT_START_FRAME, SELECT_START_FRAME + SELECT_STEPS)
    sel_img = np.asarray(g["image"][frames[0]:frames[-1] + 1])
    sel_state = np.asarray(g["state"][frames[0]:frames[-1] + 1], dtype=np.float32)
    out["c_in_frames"], out["c_in_state"] = frames, sel_state
    policy.config.n_action_steps = N_ACTION_STEPS
    policy.config.use_temporal_ensemble = True
    policy.config.temporal_ensemble_k = TE_K
    policy.reset()
    torch.manual_seed(SEED_C)
    acts = []
    with torch.no_grad():
        for t in range(SELECT_STEPS):
            img = torch.from_numpy(sel_img[t]).to(device).float().permute(2, 0, 1)[None] / 255.0
            obs = {"observation.image": img, "observation.state": torch.from_numpy(sel_state[t])[None].to(device)}
            acts.append(policy.select_action(obs).squeeze(0).float().cpu().numpy())
    out["c_e125_select_action"] = np.stack(acts)
    policy.config.use_temporal_ensemble = False
    policy.config.n_action_steps = 8
    policy.reset()

    # (d) lo mismo que (a) con el CUDA Graph
    assert policy.enable_cuda_graph(batch_size=batch["observation.state"].shape[0])
    torch.manual_seed(SEED_D)
    out["d_e125_generate_graph"] = gen_actions(policy, batch).float().cpu().numpy()
    policy.diffusion.disable_cuda_graph()

    # (e) condición global del adaptador DPPO (eval y train con semilla); el método no usa `self`
    nb = policy.normalize_inputs(dict(batch))
    nb["observation.image"] = nb[policy.input_image_key]
    with torch.no_grad():
        policy.eval()
        out["e_e125_global_cond_eval"] = DPPOPolicyAdapter._build_global_cond(None, policy.diffusion, nb).float().cpu().numpy()
        policy.train()
        torch.manual_seed(SEED_E)
        out["e_e125_global_cond_train"] = DPPOPolicyAdapter._build_global_cond(None, policy.diffusion, nb).float().cpu().numpy()
    del policy
    torch.cuda.empty_cache()

    # v7: solo (a)
    p7 = load(v7_path, device)
    torch.manual_seed(SEED_A)
    out["a_v7_generate_full"] = gen_actions(p7, batch).float().cpu().numpy()
    del p7
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "tests/fixtures/e125_reference.npz"))
    ap.add_argument("--dataset", default=str(ROOT / DATASET))
    ap.add_argument("--e125", default=str(ROOT / "deploy/jetson/model"))
    ap.add_argument("--v7", default=str(ROOT / "deploy/jetson/model_v7"))
    a = ap.parse_args()
    device = torch.device("cuda")
    inp = build_inputs(a.dataset)
    out = {f"in_{k}": v for k, v in inp.items()}
    out["meta_ddim_steps"] = np.array(DDIM_STEPS)
    out.update(compute_outputs(inp, a.dataset, a.e125, a.v7, device))
    np.savez_compressed(a.out, **out)
    size = Path(a.out).stat().st_size / 1e6
    print(f"guardado {a.out} ({size:.2f} MB), claves: {sorted(out)}")


if __name__ == "__main__":
    main()
