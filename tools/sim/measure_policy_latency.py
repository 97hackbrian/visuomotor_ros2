#!/usr/bin/env python3
"""Latencia de pared de una inferencia de la política (lote 1), por la misma ruta que eval_policies_sim.py.

Carga el modelo con ``load_models`` (DPPOPolicyAdapter, FP32 estricto) y mide ``act_macro`` (codificar la
observación + todos los pasos DDIM + copia a CPU) con una observación sintética del tamaño correcto. Pensado para
correr mientras las simulaciones ocupan la GPU: la cifra incluye la contención. Imprime una línea JSON.

Uso: python3 tools/sim/measure_policy_latency.py --model /ros/visuomotor_core/outputs/train_500_dataV7_fixed --n 200
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.sim.eval_policies_sim import act_macro, load_models, synthetic_obs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--duration', type=float, default=0.0,
                    help='si > 0, mide durante estos segundos (al menos --n inferencias)')
    ap.add_argument('--denoising-steps', type=int, default=10)
    ap.add_argument('--n-action-steps', type=int, default=8)
    ap.add_argument('--label', default='')
    args = ap.parse_args()
    import torch
    m = load_models([('base', args.model)], 1.0, args.denoising_steps, args.n_action_steps)[0]
    obs = synthetic_obs(m.adapter.policy_config.n_obs_steps)
    for i in range(args.warmup):
        act_macro(m, obs, 0, 'lat', i)
    lat = []
    t_end = time.time() + args.duration
    i = 0
    while i < args.n or time.time() < t_end:
        i += 1
        torch.cuda.synchronize()
        t = time.perf_counter()
        act_macro(m, obs, 0, 'lat', i)  # termina con .cpu(): sincroniza
        lat.append((time.perf_counter() - t) * 1e3)
    lat = np.array(lat)
    print(json.dumps({'label': args.label, 'pid': os.getpid(), 'n': len(lat),
                      'denoising_steps': args.denoising_steps,
                      'p50_ms': round(float(np.percentile(lat, 50)), 2),
                      'p90_ms': round(float(np.percentile(lat, 90)), 2),
                      'p99_ms': round(float(np.percentile(lat, 99)), 2),
                      'mean_ms': round(float(lat.mean()), 2),
                      'max_ms': round(float(lat.max()), 2),
                      'gpu_mem_peak_mb': round(torch.cuda.max_memory_allocated() / 2**20, 1)}))


if __name__ == '__main__':
    main()
