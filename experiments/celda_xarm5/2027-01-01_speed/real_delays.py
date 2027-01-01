"""Delays of the real chain, from the recorded trials: policy command -> smoother -> bridge -> measured flange."""
import glob, json, sys
import numpy as np
rows = []
def at(s, t):
    return np.stack([np.interp(t, s[:, 0], s[:, k]) for k in (1, 2, 3)], 1)
def lag(a, b, grid=np.arange(0, 0.9, 0.005)):
    """How long b takes to do what a says, while it moves (s)."""
    t = np.arange(max(a[0, 0], b[0, 0]) + 1.0, min(a[-1, 0], b[-1, 0]) - 0.05, 0.05)
    B = at(b, t); v = np.linalg.norm(np.gradient(B, t, axis=0), axis=1); m = v > 0.015
    if m.sum() < 40: return np.nan
    e = [np.linalg.norm((at(a, t - g) - B)[m], axis=1).mean() for g in grid]
    return grid[int(np.argmin(e))]
for f in sorted(glob.glob("2026-1*/trial_*/timeseries.npz")):
    d = np.load(f, allow_pickle=True)
    if not {"tcp", "target_raw", "target", "preview"} <= set(d.files): continue
    tcp, raw, tgt, pre = (np.asarray(d[k], float) for k in ("tcp", "target_raw", "target", "preview"))
    if min(map(len, (tcp, raw, tgt, pre))) < 60: continue
    c = f.replace("timeseries.npz", "run_config.json")
    try: cfg = json.load(open(c)); vmax = cfg["xarm5_bridge"]["max_linear_speed_m_s"]; n = cfg["policy_node"]["n_action_steps"]; k = cfg["policy_node"]["temporal_ensemble_k"]
    except Exception: vmax, n, k = np.nan, 0, 0
    m = raw[:, 0] > 0.3; dt = np.diff(raw[m, 0])
    t = np.arange(tcp[0, 0] + 1, tcp[-1, 0], 0.05); P = at(tcp, t); v = np.linalg.norm(P[4:] - P[:-4], axis=1) / 0.2
    lead = np.linalg.norm(at(raw, t) - P, axis=1)[2:-2]
    rows.append((f.split("/")[0], f.split("/")[1][-3:], vmax, n, k, lag(raw, tgt), lag(tgt, pre), lag(pre, tcp), lag(raw, tcp), 1000 * np.median(dt), 1000 * np.percentile(dt, 95), 1000 * np.median(v[v > 0.015]), 1000 * np.percentile(v, 95), 1000 * np.median(lead[v > 0.015])))
print("dia trial | puente m/s n k | suavizador  puente  brazo  total (ms) | periodo mediana p95 (ms) | velocidad mediana p95 (mm/s) | adelanto de la orden (mm)")
for r in rows:
    print(r[0][5:], r[1], f"| {r[2]:.2f} {r[3]} {r[4]:.1f} |", " ".join(f"{1000 * x:5.0f}" for x in r[5:9]), f"| {r[9]:.0f} {r[10]:.0f} | {r[11]:.0f} {r[12]:.0f} | {r[13]:.1f}")
A = np.array([[x if isinstance(x, (int, float)) else np.nan for x in r[2:]] for r in rows], float)
for v in np.unique(A[~np.isnan(A[:, 0]), 0]):
    q = A[A[:, 0] == v]
    print(f"puente a {v:.2f} m/s, {len(q)} ensayos, medianas: suavizador {1000*np.nanmedian(q[:,3]):.0f} | puente {1000*np.nanmedian(q[:,4]):.0f} | brazo {1000*np.nanmedian(q[:,5]):.0f} | total {1000*np.nanmedian(q[:,6]):.0f} ms | periodo {np.nanmedian(q[:,7]):.0f}, p95 {np.nanmedian(q[:,8]):.0f} ms | velocidad {np.nanmedian(q[:,9]):.0f}, p95 {np.nanmedian(q[:,10]):.0f} mm/s")
