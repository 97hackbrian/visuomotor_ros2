# Resumen estadístico de la evaluación en simulación

- Condiciones (host, n_sim_instances) por modelo: `base_clipxy1.8` (robot_dev, 3); `rl_clipxy1.8` (robot_dev, 3).
- Conjunto de poses: rl_sim_v2_eval_v1; partición: `test`.
- Referencia: `base_clipxy1.8`. Modelos: `base_clipxy1.8`, `rl_clipxy1.8`.
- Archivos: base_test/eval_episodes.csv, rl_test/eval_episodes.csv.
- Filas duplicadas descartadas (misma pose, modelo y semilla; se conserva la última): 0.
- Episodios `sim_timeout` (fallas de infraestructura, excluidos del análisis): `base_clipxy1.8` 2, `rl_clipxy1.8` 1.
- Episodios `spawn_invalid` (objeto caído o inclinado tras el respawn, excluidos del análisis; la pose sale del pareo): `base_clipxy1.8` 0, `rl_clipxy1.8` 17.
- IC al 95 %. Tasas con intervalo de Wilson; diferencias pareadas con Newcombe (método 10); p de McNemar exacto con corrección de Holm sobre modelos × tiers (el global es una familia propia). Tiempo límite de censura: 120.9 s.

## 1. Tasas por modelo y tier

Cierre = `is_clamped` del entorno: se activa también al cerrar la pinza en el aire, lejos del objeto. No es una tasa de agarre: para el contacto, ver la elevación (>= 8 cm) y `min_dist_tcp_obj_m`.

| Modelo | Tier | n | Éxito % [IC] | Cierre % [IC] | Elevación % [IC] |
|---|---|---:|---|---|---|
| base_clipxy1.8 | id | 100 | 30.0 [21.9; 39.6] | 67.0 [57.3; 75.4] | 33.0 [24.6; 42.7] |
| base_clipxy1.8 | ood_near | 98 | 2.0 [0.6; 7.1] | 35.7 [26.9; 45.6] | 2.0 [0.6; 7.1] |
| base_clipxy1.8 | ood_far | 100 | 0.0 [0.0; 3.7] | 28.0 [20.1; 37.5] | 0.0 [0.0; 3.7] |
| base_clipxy1.8 | global | 298 | 10.7 [7.7; 14.8] | 43.6 [38.1; 49.3] | 11.7 [8.6; 15.9] |
| rl_clipxy1.8 | id | 100 | 46.0 [36.6; 55.7] | 75.0 [65.7; 82.5] | 47.0 [37.5; 56.7] |
| rl_clipxy1.8 | ood_near | 100 | 2.0 [0.6; 7.0] | 37.0 [28.2; 46.8] | 4.0 [1.6; 9.8] |
| rl_clipxy1.8 | ood_far | 82 | 1.2 [0.2; 6.6] | 34.1 [24.8; 44.9] | 4.9 [1.9; 11.9] |
| rl_clipxy1.8 | global | 282 | 17.4 [13.4; 22.2] | 49.6 [43.9; 55.4] | 19.5 [15.3; 24.5] |

### Desglose de outcomes (conteo)

| Modelo | Tier | success | dropped | out_of_workspace | time_limit |
|---|---|---:|---:|---:|---:|
| base_clipxy1.8 | id | 30 | 1 | 0 | 69 |
| base_clipxy1.8 | ood_near | 2 | 0 | 0 | 96 |
| base_clipxy1.8 | ood_far | 0 | 0 | 0 | 100 |
| base_clipxy1.8 | global | 32 | 1 | 0 | 265 |
| rl_clipxy1.8 | id | 46 | 1 | 0 | 53 |
| rl_clipxy1.8 | ood_near | 2 | 1 | 0 | 97 |
| rl_clipxy1.8 | ood_far | 1 | 10 | 0 | 71 |
| rl_clipxy1.8 | global | 49 | 12 | 0 | 221 |

## 2. Comparación pareada con `base_clipxy1.8`

| Modelo | Tier | Pares | Ambos | Solo modelo | Solo ref. | Ninguno | Δ pp [IC] | p McNemar | p Holm | Poses fuera por sim_timeout | Lectura |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| rl_clipxy1.8 | id | 100 | 24 | 22 | 6 | 48 | 16.0 [6.0; 25.5] | 0.004 | 0.011 | 0 | diferencia en la tasa de éxito: +16.0 pp (IC 95 % +6.0 a +25.5) |
| rl_clipxy1.8 | ood_near | 98 | 0 | 2 | 2 | 94 | 0.0 [-5.3; 5.3] | 1.000 | 1.000 | 2 | sin evidencia de diferencia: +0.0 pp (IC 95 % -5.3 a +5.3) |
| rl_clipxy1.8 | ood_far | 82 | 0 | 1 | 0 | 81 | 1.2 [-3.4; 6.6] | 1.000 | 1.000 | 18 | sin evidencia de diferencia: +1.2 pp (IC 95 % -3.4 a +6.6) |
| rl_clipxy1.8 | global | 280 | 24 | 25 | 8 | 223 | 6.1 [2.1; 10.2] | 0.005 | 0.005 | 20 | diferencia en la tasa de éxito: +6.1 pp (IC 95 % +2.1 a +10.2) |

## 3. Tiempo hasta el éxito

Kaplan-Meier con las fallas censuradas en el límite; mediana con IC de Brookmeyer-Crowley ("–" si la curva no cruza 0,5). Δ = modelo − referencia en poses con éxito de ambos (Hodges-Lehmann, IC por inversión del test de rangos con signo).

| Modelo | Tier | n | Éxitos | Mediana KM s [IC] | p log-rank | p Holm | Pares | Δ HL s [IC] | p Wilcoxon | p Holm | Lectura |
|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---|
| base_clipxy1.8 | id | 100 | 30 | – – | – | – | – | – | – | – | referencia |
| base_clipxy1.8 | ood_near | 98 | 2 | – – | – | – | – | – | – | – | referencia |
| base_clipxy1.8 | ood_far | 100 | 0 | – – | – | – | – | – | – | – | referencia |
| base_clipxy1.8 | global | 298 | 32 | – – | – | – | – | – | – | – | referencia |
| rl_clipxy1.8 | id | 100 | 46 | – – | 0.019 | 0.058 | 24 | -1.58 [-13.52; 1.68] | 0.422 | 0.422 | sin evidencia de diferencia |
| rl_clipxy1.8 | ood_near | 100 | 2 | – – | 0.984 | 0.984 | 0 | – – | – | – | sin evidencia de diferencia |
| rl_clipxy1.8 | ood_far | 82 | 1 | – – | 0.269 | 0.539 | 0 | – – | – | – | sin evidencia de diferencia |
| rl_clipxy1.8 | global | 282 | 49 | – – | 0.020 | 0.020 | 24 | -1.58 [-13.52; 1.68] | 0.422 | 0.422 | sin evidencia de diferencia |

## 4. Éxito vs. distancia fuera de la cobertura (`ood_dist_m`)

**base_clipxy1.8**

| Intervalo (m) | n | Éxito % [IC] |
|---|---:|---|
| (−∞; 0] | 100 | 30.0 [21.9; 39.6] |
| (0; 0.05] | 148 | 1.4 [0.4; 4.8] |
| (0.05; 0.1] | 50 | 0.0 [0.0; 7.1] |

Regresión logística (por 0.1 m): coeficiente -4.802 [-6.472; -3.133], razón de momios 0.01, p = <0.001, n = 298.

**rl_clipxy1.8**

| Intervalo (m) | n | Éxito % [IC] |
|---|---:|---|
| (−∞; 0] | 100 | 46.0 [36.6; 55.7] |
| (0; 0.05] | 132 | 1.5 [0.4; 5.4] |
| (0.05; 0.1] | 40 | 0.0 [0.0; 8.8] |
| (0.1; 0.2] | 1 | 0.0 [0.0; 79.3] |
| (0.2; ∞] | 9 | 11.1 [2.0; 43.5] |

Regresión logística (por 0.1 m): coeficiente -3.308 [-4.465; -2.151], razón de momios 0.04, p = <0.001, n = 282.

## 5. Señal de término

| Modelo | Éxitos | Con done al éxito % [IC] | false_done mediana [IQR] | p90 |
|---|---:|---|---|---:|
| base_clipxy1.8 | 32 | 0.0 [0.0; 10.7] | 0.0 [0.0; 0.0] | 0.0 |
| rl_clipxy1.8 | 49 | 2.0 [0.4; 10.7] | 0.0 [0.0; 0.0] | 0.0 |

## 6. Métricas descriptivas (mediana [IQR], p90)

| Modelo | Tier | sim_time_s | path_length_m | min_dist_tcp_obj_m |
|---|---|---|---|---|
| base_clipxy1.8 | id | 120.1 [59.4; 120.2], p90 120.4 | 1.287 [0.929; 1.819], p90 2.362 | 0.0279 [0.0097; 0.0617], p90 0.1042 |
| base_clipxy1.8 | ood_near | 120.2 [120.1; 120.2], p90 120.4 | 1.491 [1.095; 2.208], p90 3.138 | 0.0662 [0.0400; 0.0892], p90 0.1047 |
| base_clipxy1.8 | ood_far | 120.2 [120.1; 120.4], p90 120.5 | 1.292 [0.958; 1.623], p90 2.324 | 0.1045 [0.0914; 0.1239], p90 0.1339 |
| base_clipxy1.8 | global | 120.2 [120.0; 120.3], p90 120.5 | 1.365 [0.955; 1.833], p90 2.574 | 0.0792 [0.0328; 0.1025], p90 0.1232 |
| rl_clipxy1.8 | id | 120.0 [27.5; 120.1], p90 120.4 | 1.105 [0.799; 1.578], p90 2.406 | 0.0150 [0.0059; 0.0322], p90 0.0679 |
| rl_clipxy1.8 | ood_near | 120.1 [120.0; 120.2], p90 120.4 | 1.454 [1.070; 1.958], p90 2.872 | 0.0609 [0.0362; 0.0885], p90 0.0970 |
| rl_clipxy1.8 | ood_far | 120.1 [120.0; 120.2], p90 120.3 | 1.450 [1.004; 2.518], p90 13.554 | 0.1049 [0.0906; 0.1284], p90 0.1637 |
| rl_clipxy1.8 | global | 120.1 [120.0; 120.2], p90 120.4 | 1.394 [0.940; 1.941], p90 3.005 | 0.0615 [0.0211; 0.0968], p90 0.1245 |
