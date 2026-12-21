#!/usr/bin/env python3
"""Compara los valores que reporta informe_final_visuomotor_cd.tex con los que salen de los CSV versionados.

Lee el summary.json recién calculado por tools/sim/analyze_rl_eval.py (ruta como argumento), precision_metrics.json y
data_decisions_sensitivity.json. Termina con código distinto de cero si algún valor difiere del informe.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
summary = json.load(open(Path(sys.argv[1]) / "summary.json"))
prec = json.load(open(HERE / "precision_metrics.json"))
sens = json.load(open(HERE / "data_decisions_sensitivity.json"))

fails = []


def chk(name, got, want, tol=0.0):
    ok = abs(got - want) <= tol
    print(f"{'OK ' if ok else 'ERR'} {name}: {got!r} (informe {want!r})")
    if not ok:
        fails.append(name)


b, r = "base_clipxy1.8", "rl_clipxy1.8"
pm = summary["per_model"]
chk("ID base éxitos", pm[b]["id"]["success"]["k"], 30)
chk("ID DPPO éxitos", pm[r]["id"]["success"]["k"], 46)
chk("OOD-cerca base éxitos", pm[b]["ood_near"]["success"]["k"], 2)
chk("OOD-cerca base n", pm[b]["ood_near"]["success"]["n"], 98)
chk("OOD-cerca DPPO éxitos", pm[r]["ood_near"]["success"]["k"], 2)
chk("OOD-lejos base éxitos", pm[b]["ood_far"]["success"]["k"], 0)
chk("OOD-lejos DPPO éxitos", pm[r]["ood_far"]["success"]["k"], 0)
pa = summary["paired"][r]["id"]
chk("ID discordantes DPPO", pa["table"]["only_model"], 22)
chk("ID discordantes base", pa["table"]["only_ref"], 6)
chk("ID diferencia (pp)", round(100 * pa["delta"], 1), 16.0)
chk("ID IC inferior (pp)", round(100 * pa["delta_lo"], 1), 6.0)
chk("ID IC superior (pp)", round(100 * pa["delta_hi"], 1), 25.5)
chk("ID McNemar p", round(pa["p_mcnemar"], 3), 0.004)
chk("ID Holm p", round(pa["p_holm"], 3), 0.011)
pid = prec["id"]
chk("precisión ID mediana base (mm)", round(pid["min_dist_mm_q25_50_75"]["base"][1], 1), 27.9)
chk("precisión ID mediana DPPO (mm)", round(pid["min_dist_mm_q25_50_75"]["rl"][1], 1), 15.0)
chk("precisión ID < 3 cm base", pid["frac_below_30mm"]["base"], 54)
chk("precisión ID < 3 cm DPPO", pid["frac_below_30mm"]["rl"], 73)
chk("precisión ID Hodges-Lehmann (mm)", round(pid["paired_diff_mm_rl_minus_base"]["hodges_lehmann"], 1), -9.9)
for alt in ["A_principal", "B_timeouts_de_la_base_como_fracaso", "C_sin_repetir_instancia_42",
            "D_sin_los_29_de_la_instancia_42"]:
    chk(f"{alt}: ID Holm p", round(sens[alt]["id"]["p_holm"], 3), 0.011)
chk("C: OOD-lejos éxitos DPPO", sens["C_sin_repetir_instancia_42"]["ood_far"]["dppo"], 1)
chk("D: OOD-lejos pares", sens["D_sin_los_29_de_la_instancia_42"]["ood_far"]["pares"], 71)
chk("E: ID éxitos base", sens["E_sin_poses_con_vecino_de_entrenamiento"]["id"]["base"], 25)
chk("E: ID éxitos DPPO", sens["E_sin_poses_con_vecino_de_entrenamiento"]["id"]["dppo"], 42)
chk("E: ID Holm p", round(sens["E_sin_poses_con_vecino_de_entrenamiento"]["id"]["p_holm"], 4), 0.0015)
g = json.load(open(HERE.parents[1] / "eval_2x2_val/stats_2x2.json"))["cells"]
for k, ok_, n_ in [("base_now", 9, 30), ("rl_now", 12, 30), ("base_v7", 25, 30), ("rl_v7", 23, 29)]:
    chk(f"2x2 {k} éxitos", g[k]["successes"], ok_)
    chk(f"2x2 {k} pares válidos", g[k]["n_valid"], n_)
print("TODO COINCIDE" if not fails else f"DIFERENCIAS: {fails}")
sys.exit(1 if fails else 0)
