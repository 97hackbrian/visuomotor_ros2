"""Sensibilidad de la base al brillo: lazo abierto sobre cuadros de v7 con ganancia por canal (la diferencia medida
entre la sim y v7: x1,18/1,16/1,12) frente a los cuadros originales. Error del xyz predicho (16 pasos) contra las
acciones grabadas, por fase (lejos / cerca del cierre de la pinza)."""
import sys
import numpy as np, torch, zarr
from pathlib import Path
from visuomotor_core.models.dppo_adapter import DPPOConfig, DPPOPolicyAdapter
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
ad = DPPOPolicyAdapter(pretrained_path=Path("/ros/visuomotor_core/outputs/train_500_dataV7_fixed"), critic_type="vit", device=dev,
                       dppo_config=DPPOConfig(denoising_steps=10, ft_denoising_steps=10, eta=0.0, act_steps=8))
ad.eval()
z = zarr.open(sys.argv[1], "r")
gains = {"orig": np.array([1.0, 1.0, 1.0]), "sim_like": np.array([1.18, 1.16, 1.12]), "dark": np.array([0.85, 0.86, 0.89])}
res = {k: {"far": [], "near": [], "grip": []} for k in gains}
for ep in z.group_keys():
    S, A, IM = np.asarray(z[ep]["state"]), np.asarray(z[ep]["action"]), z[ep]["image"]
    close = np.where(A[:, 7] <= -0.005)[0]; tc = int(close[0]) if len(close) else len(A)
    for t in range(1, len(A) - 16, 20):
        if t > tc + 40: break
        raw = np.asarray(IM[t]).astype(np.float32); raw = raw if raw.shape[-1] == 3 else raw.transpose(1, 2, 0)
        raw = raw / 255.0 if raw.max() > 1.5 else raw
        for k, g in gains.items():
            img = np.clip(raw * g, 0, 1).transpose(2, 0, 1)
            obs = {"observation.state": torch.tensor(np.stack([S[t - 1], S[t]]))[None].float().to(dev),
                   "observation.image": torch.tensor(np.stack([img, img]))[None].float().to(dev)}
            with torch.no_grad():
                gen = torch.Generator(device=dev); gen.manual_seed(1)
                pr = ad.sample_actions_with_chain(ad.encode_obs(obs), deterministic=True, generator=gen)["actions_full"][0].cpu().numpy()
            ref = A[t - 1: t + 15]
            e = float(np.linalg.norm(pr[:, :3] - ref[:, :3], axis=-1).mean() * 1000)
            res[k]["near" if abs(t - tc) <= 60 else "far"].append(e)
            # pinza: ¿acierta el estado (abierta/cerrada) de los 8 pasos ejecutados?
            res[k]["grip"].append(float(np.mean((pr[:8, 7] <= -0.005) == (ref[:8, 7] <= -0.005))))
for k in gains:
    f, n, g = (np.array(res[k][x]) for x in ("far", "near", "grip"))
    print(f"{k:9s} xyz err mm lejos p50 {np.median(f):5.1f} p90 {np.percentile(f, 90):5.1f} (n={len(f)}) | cerca del cierre p50 {np.median(n):5.1f} p90 {np.percentile(n, 90):5.1f} (n={len(n)}) | pinza acierto {g.mean():.3f}")
