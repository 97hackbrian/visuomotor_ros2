#!/usr/bin/env python3
"""Comprueba los valores de informe_final_visuomotor_cd.tex que no cubre check_reported_values.py.

Cubre la potencia de McNemar (cálculo exacto), el entrenamiento con DPPO (training_summary.json recién calculado por
tools/sim/summarize_rl_training.py y rl_iterations.csv), las evaluaciones en las poses de validación (base, lazo de
octubre, escena reconstruida, iteración 80 y muestreo estocástico), los detalles de la base en prueba y los análisis
secundarios de la evaluación final (tiempo, regresión logística). Solo lee archivos versionados.

Uso (desde la raíz del repositorio): python3 check_other_values.py <dir_del_analisis> <dir_del_resumen_de_entrenamiento>
Termina con código distinto de cero si algún valor difiere del informe.
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

from scipy.stats import binom

RL = Path("experiments/rl_sim_v2")
summary = json.load(open(Path(sys.argv[1]) / "summary.json"))
train = json.load(open(Path(sys.argv[2]) / "training_summary.json"))
fails = []


def chk(name, got, want, tol=0.0):
    ok = abs(got - want) <= tol
    print(f"{'OK ' if ok else 'ERR'} {name}: {got!r} (informe {want!r})")
    if not ok:
        fails.append(name)


def rows(path):
    return list(csv.DictReader(open(path)))


def valid(path):
    """Episodios válidos por pose (excluye fallas de infraestructura y poses inválidas, como el análisis).

    Acepta una lista de CSV: los posteriores reemplazan a los anteriores (repetición de un episodio perdido)."""
    out = {}
    for p in (path if isinstance(path, (list, tuple)) else [path]):
        out.update({r["pose_id"]: r for r in rows(p) if r["outcome"] not in ("sim_timeout", "spawn_invalid")})
    return out


def mcnemar_p(k, n):
    if n == 0:
        return 1.0
    return min(1.0, 2 * min(binom.cdf(k, n, 0.5), binom.sf(k - 1, n, 0.5)))


def paired(a_path, b_path):
    """Pares discordantes (solo a, solo b) y p de McNemar exacto sobre las poses válidas en ambos."""
    a, b = valid(a_path), valid(b_path)
    common = sorted(set(a) & set(b))
    a_only = sum(a[p]["success"] == "1" and b[p]["success"] != "1" for p in common)
    b_only = sum(b[p]["success"] == "1" and a[p]["success"] != "1" for p in common)
    return len(common), a_only, b_only, mcnemar_p(min(a_only, b_only), a_only + b_only)


def n_success(path):
    return sum(r["success"] == "1" for r in valid(path).values())


# --- Potencia de McNemar exacto (sección de análisis estadístico) -----------------------------------------------------
def power(n, psi, delta, alpha):
    q = (psi + delta) / 2 / psi
    total = 0.0
    for nd in range(n + 1):
        w = binom.pmf(nd, n, psi)
        if w < 1e-14:
            continue
        total += w * sum(binom.pmf(k, nd, q) for k in range(nd + 1) if mcnemar_p(k, nd) <= alpha)
    return total


a3 = 0.05 / 3
chk("potencia d=20 pp, 30 % discord.", round(power(100, 0.30, 0.20, a3), 2), 0.91)
chk("potencia d=20 pp, 20 % discord.", round(power(100, 0.20, 0.20, a3), 2), 1.00)
chk("potencia d=15 pp, 30 % discord.", round(power(100, 0.30, 0.15, a3), 2), 0.59)
chk("potencia d=15 pp, 20 % discord.", round(power(100, 0.20, 0.15, a3), 2), 0.84)
chk("potencia d=10 pp, 30 % discord.", round(power(100, 0.30, 0.10, a3), 2), 0.23)
chk("potencia d=10 pp, 20 % discord.", round(power(100, 0.20, 0.10, a3), 2), 0.35)
chk("potencia 300 pares d=10 pp, 30 %", round(power(300, 0.30, 0.10, 0.05), 2), 0.87)
chk("potencia 300 pares d=10 pp, 20 %", round(power(300, 0.20, 0.10, 0.05), 2), 0.97)

# --- Entrenamiento con DPPO ------------------------------------------------------------------------------------------
ep = train["episodes"]
chk("entrenamiento: episodios", ep["total"], 431)
chk("entrenamiento: éxitos", ep["successes"], 110)
chk("entrenamiento: IC Wilson inf. (%)", round(100 * ep["lo"], 1), 21.6)
chk("entrenamiento: IC Wilson sup. (%)", round(100 * ep["hi"], 1), 29.8)
for tier, (k, n) in {"id": (97, 242), "ood_near": (3, 60), "ood_far": (0, 85), "margin": (10, 44)}.items():
    chk(f"entrenamiento: {tier} éxitos", ep["by_tier"][tier]["successes"], k)
    chk(f"entrenamiento: {tier} episodios", ep["by_tier"][tier]["n"], n)
fl = ep["first_vs_last"]
chk("entrenamiento: ID primer quinto", fl["id"]["first"]["k"], 14)
chk("entrenamiento: ID último quinto", fl["id"]["last"]["k"], 22)
chk("entrenamiento: OOD-cerca, éxitos en sus últimos 12", fl["ood_near"]["last"]["k"], 3)
chk("entrenamiento: KL mediana (x1e-5)", round(train["kl"]["median_mean_post_warmup"] * 1e5, 1), 2.7)
chk("entrenamiento: paradas por KL", train["kl"]["frac_iters_kl_early_stop"], 0.0)
chk("entrenamiento: varianza explicada, mediana últimas 20", round(train["explained_variance"]["median_last"], 2), 0.82)
chk("entrenamiento: pasos de control", train["env_steps_total"], 838358)
chk("entrenamiento: horas simuladas", round(train["sim_time_total_s"] / 3600, 1), 11.6)
chk("entrenamiento: iteraciones", train["iterations_completed"], 233)
chk("entrenamiento: reanudaciones", train["n_resumes"], 0)
chk("entrenamiento: s por iteración (mediana)", round(train["wall_per_iteration_s"]["median"]), 345)
it = [r for r in rows(RL / "train_dppo_v7_sim_v2/train_logs/rl_iterations.csv") if int(r["iteration"]) > 5]
cf = [float(r["clipfrac_mean"]) for r in it]
chk("entrenamiento: clipfrac mediana primeras 20", round(st.median(cf[:20]), 2), 0.35)
chk("entrenamiento: clipfrac mediana últimas 20", round(st.median(cf[-20:]), 2), 0.40)
ev_neg = [float(r["explained_variance"]) <= 0 for r in it]
run, longest = 0, 0
for neg in ev_neg:
    run = run + 1 if neg else 0
    longest = max(longest, run)
chk("entrenamiento: iteraciones con varianza explicada <= 0", sum(ev_neg), 17)
chk("entrenamiento: máximo de iteraciones seguidas <= 0", longest, 2)
rej = open(RL / "train_dppo_v7_sim_v2/train_logs/spawn_check_rejections.txt").read().splitlines()
chk("entrenamiento: poses rechazadas", len(rej), 7)
chk("entrenamiento: rechazos por inclinación", sum("(tilted)" in r for r in rej), 5)
chk("entrenamiento: rechazos por elevación", sum("(raised)" in r for r in rej), 1)
chk("entrenamiento: rechazos por caída", sum("(fell)" in r for r in rej), 1)
chk("entrenamiento: rechazos en episodios terminados (CSV)",
    sum(int(r["spawn_rejections"] or 0) for r in rows(RL / "train_dppo_v7_sim_v2/train_logs/rl_episodes.csv")), 6)

# --- Base en las poses de validación ---------------------------------------------------------------------------------
# La corrida del 17 perdió un episodio por falla de la simulación (id_val_000) y lo repitió en eval_episodes_rerun.csv.
base_val = [RL / "equivalence/2026-12-17/eval_episodes.csv", RL / "equivalence/2026-12-17/eval_episodes_rerun.csv"]
bv = list(valid(base_val).values())
ok = [r for r in bv if r["success"] == "1"]
ko = [r for r in bv if r["success"] != "1"]
t_ok = sorted(float(r["time_to_success_s"]) for r in ok)
chk("validación base: éxitos", len(ok), 8)
chk("validación base: tiempo mínimo (s)", round(t_ok[0]), 11)
chk("validación base: tiempo mediano (s)", round(st.median(t_ok)), 37)
chk("validación base: tiempo máximo (s)", round(t_ok[-1]), 78)
chk("validación base: fracasos por límite de tiempo", sum(r["outcome"] == "time_limit" for r in ko), 22)
chk("validación base: elevación máxima en fracasos (cm)", round(100 * max(float(r["max_lift_m"]) for r in ko), 1), 1.3)
md = sorted(1000 * float(r["min_dist_tcp_obj_m"]) for r in ko)
q = st.quantiles(md, n=4)
chk("validación base: distancia mínima mediana en fracasos (mm)", round(st.median(md)), 60)
chk("validación base: cuartil 1 (mm)", round(q[0]), 34, tol=1)
chk("validación base: cuartil 3 (mm)", round(q[2]), 85, tol=1)

octo = RL / "gui_october_check/2026-12-18/eval_episodes.csv"
n, a_only, b_only, p = paired(base_val, octo)
chk("lazo de octubre: éxitos", n_success(octo), 2)
chk("lazo de octubre: discordantes a favor del entorno corregido", a_only, 6)
chk("lazo de octubre: discordantes a favor del lazo de octubre", b_only, 0)
chk("lazo de octubre: p McNemar", round(p, 3), 0.031)

v7b = RL / "diagnostics/2026-12-18_scene_v7layout/eval_episodes.csv"
n, a_only, b_only, p = paired(v7b, base_val)
chk("escena reconstruida, base: éxitos", n_success(v7b), 25)
chk("escena reconstruida frente a corrida del 17: discordantes", a_only, 17)
chk("escena reconstruida frente a corrida del 17: en contra", b_only, 0)
chk("escena reconstruida frente a corrida del 17: p (x1e-5)", round(p * 1e5, 1), 1.5)
v7, cur = valid(v7b), valid(base_val)
both = [p_ for p_ in v7 if v7[p_]["success"] == "1" and cur.get(p_, {}).get("success") == "1"]
tv7 = [float(v7[p_]["time_to_success_s"]) for p_ in both]
tcur = [float(cur[p_]["time_to_success_s"]) for p_ in both]
chk("escena reconstruida: poses resueltas en ambas", len(both), 8)
chk("escena reconstruida: mediana de tiempo, actual (s)", round(st.median(tcur)), 37)
chk("escena reconstruida: mediana de tiempo, reconstruida (s)", round(st.median(tv7)), 21)
chk("escena reconstruida: poses más rápidas", sum(a < b for a, b in zip(tv7, tcur)), 6)
f7 = [r for r in v7.values() if r["success"] != "1"]
chk("escena reconstruida: fracasos", len(f7), 5)
chk("escena reconstruida: fracasos que levantaron el objeto", sum(r["lifted"] == "1" for r in f7), 2)
chk("escena reconstruida: distancia mínima máxima en fracasos (mm)",
    round(1000 * max(float(r["min_dist_tcp_obj_m"]) for r in f7)), 60, tol=1)

base_now = RL / "eval_2x2_val/base_now/eval_episodes.csv"
n, a_only, b_only, p = paired(base_now, base_val)
chk("escena actual repetida frente a la corrida del 17: discordantes", a_only + b_only, 5)
chk("escena actual repetida frente a la corrida del 17: p", round(p, 2), 1.0)

i80 = RL / "eval_iter80"
for name, a_path, b_path, k_a, k_b, d_a, d_b, p_want, nd in [
        ("iteración 80, escena actual", i80 / "iter80_now/eval_episodes.csv", base_now, 6, 9, 0, 3, 0.25, 2),
        ("iteración 80, escena reconstruida", i80 / "iter80_v7layout/eval_episodes.csv", v7b, 18, 25, 0, 7, 0.016, 3),
        ("iteración 80, muestreo estocástico", i80 / "iter80_now_stoch/eval_episodes.csv",
         i80 / "base_now_stoch/eval_episodes.csv", 7, 7, 3, 3, 1.0, 2)]:
    n, a_only, b_only, p = paired(a_path, b_path)
    chk(f"{name}: éxitos DPPO", n_success(a_path), k_a)
    chk(f"{name}: éxitos base", n_success(b_path), k_b)
    chk(f"{name}: discordantes a favor de DPPO", a_only, d_a)
    chk(f"{name}: discordantes a favor de la base", b_only, d_b)
    chk(f"{name}: p McNemar", round(p, nd), p_want)

# --- Base en las poses de prueba y análisis secundarios de la evaluación final --------------------------------------
bt = [r for r in rows(RL / "eval_v1/base_test/eval_episodes.csv") if r["outcome"] not in ("sim_timeout", "spawn_invalid")]
id_ok = sorted(float(r["time_to_success_s"]) for r in bt if r["tier"] == "id" and r["success"] == "1")
chk("prueba base: tiempo mínimo ID (s)", round(id_ok[0]), 15)
chk("prueba base: tiempo mediano ID (s)", round(st.median(id_ok)), 26)
chk("prueba base: tiempo máximo ID (s)", round(id_ok[-1]), 116)
id_ko = [r for r in bt if r["tier"] == "id" and r["success"] != "1"]
chk("prueba base: fracasos ID por límite de tiempo", sum(r["outcome"] == "time_limit" for r in id_ko), 69)
chk("prueba base: fracasos ID con objeto caído", sum(r["outcome"] == "dropped" for r in id_ko), 1)
chk("prueba base: fracasos ID que levantaron >= 8 cm", sum(r["lifted"] == "1" for r in id_ko), 3)
for tier, want in {"id": 39, "ood_near": 67, "ood_far": 104}.items():
    d = [1000 * float(r["min_dist_tcp_obj_m"]) for r in bt if r["tier"] == tier and r["success"] != "1"]
    chk(f"prueba base: distancia mínima mediana en fracasos, {tier} (mm)", round(st.median(d)), want)

tm = summary["time"]["rl_clipxy1.8"]["id"]
chk("tiempo: pares con éxito en ambos", tm["n_pairs_both_success"], 24)
chk("tiempo: Hodges-Lehmann (s)", round(tm["hl_diff_s"], 1), -1.6)
chk("tiempo: IC inf. (s)", round(tm["hl_lo"], 1), -13.5)
chk("tiempo: IC sup. (s)", round(tm["hl_hi"], 1), 1.7)
chk("tiempo: Wilcoxon p", round(tm["p_wilcoxon"], 2), 0.42)
chk("tiempo: log-rank p", round(tm["p_logrank"], 3), 0.019)
chk("tiempo: log-rank p con Holm", round(tm["p_logrank_holm"], 3), 0.058)
for model, (orr, coef, lo, hi) in {"base_clipxy1.8": (0.008, -4.80, -6.47, -3.13),
                                   "rl_clipxy1.8": (0.006, -5.15, -6.62, -3.69)}.items():
    lg = summary["ood"][model]["logistic"]
    chk(f"logística {model}: unidad (m)", summary["ood"][model]["logistic_unit_m"], 0.1)
    chk(f"logística {model}: razón de momios", round(lg["odds_ratio"], 3), orr)
    chk(f"logística {model}: coeficiente", round(lg["coef"], 2), coef)
    chk(f"logística {model}: IC inf.", round(lg["ci_lo"], 2), lo)
    chk(f"logística {model}: IC sup.", round(lg["ci_hi"], 2), hi)

print("TODO COINCIDE" if not fails else f"{len(fails)} VALORES NO COINCIDEN: {fails}")
sys.exit(1 if fails else 0)
