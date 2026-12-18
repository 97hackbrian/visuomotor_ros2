# Resumen estadístico de la evaluación en simulación

- Condiciones (host, n_sim_instances) por modelo: `base_clipxy1.8` (robot_dev, 3).
- Conjunto de poses: rl_sim_v2_eval_v1; partición: `test`.
- Referencia: `base_clipxy1.8`. Modelos: `base_clipxy1.8`.
- Archivos: base_test/eval_episodes.csv.
- Filas duplicadas descartadas (misma pose, modelo y semilla; se conserva la última): 0.
- Episodios `sim_timeout` (fallas de infraestructura, excluidos del análisis): `base_clipxy1.8` 2.
- Episodios `spawn_invalid` (objeto caído o inclinado tras el respawn, excluidos del análisis; la pose sale del pareo): `base_clipxy1.8` 0.
- IC al 95 %. Tasas con intervalo de Wilson; diferencias pareadas con Newcombe (método 10); p de McNemar exacto con corrección de Holm sobre modelos × tiers (el global es una familia propia). Tiempo límite de censura: 120.8 s.

## 1. Tasas por modelo y tier

Cierre = `is_clamped` del entorno: se activa también al cerrar la pinza en el aire, lejos del objeto. No es una tasa de agarre: para el contacto, ver la elevación (>= 8 cm) y `min_dist_tcp_obj_m`.

| Modelo | Tier | n | Éxito % [IC] | Cierre % [IC] | Elevación % [IC] |
|---|---|---:|---|---|---|
| base_clipxy1.8 | id | 100 | 30.0 [21.9; 39.6] | 67.0 [57.3; 75.4] | 33.0 [24.6; 42.7] |
| base_clipxy1.8 | ood_near | 98 | 2.0 [0.6; 7.1] | 35.7 [26.9; 45.6] | 2.0 [0.6; 7.1] |
| base_clipxy1.8 | ood_far | 100 | 0.0 [0.0; 3.7] | 28.0 [20.1; 37.5] | 0.0 [0.0; 3.7] |
| base_clipxy1.8 | global | 298 | 10.7 [7.7; 14.8] | 43.6 [38.1; 49.3] | 11.7 [8.6; 15.9] |

### Desglose de outcomes (conteo)

| Modelo | Tier | success | dropped | out_of_workspace | time_limit |
|---|---|---:|---:|---:|---:|
| base_clipxy1.8 | id | 30 | 1 | 0 | 69 |
| base_clipxy1.8 | ood_near | 2 | 0 | 0 | 96 |
| base_clipxy1.8 | ood_far | 0 | 0 | 0 | 100 |
| base_clipxy1.8 | global | 32 | 1 | 0 | 265 |

## 2. Comparación pareada con `base_clipxy1.8`

| Modelo | Tier | Pares | Ambos | Solo modelo | Solo ref. | Ninguno | Δ pp [IC] | p McNemar | p Holm | Poses fuera por sim_timeout | Lectura |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|

## 3. Tiempo hasta el éxito

Kaplan-Meier con las fallas censuradas en el límite; mediana con IC de Brookmeyer-Crowley ("–" si la curva no cruza 0,5). Δ = modelo − referencia en poses con éxito de ambos (Hodges-Lehmann, IC por inversión del test de rangos con signo).

| Modelo | Tier | n | Éxitos | Mediana KM s [IC] | p log-rank | p Holm | Pares | Δ HL s [IC] | p Wilcoxon | p Holm | Lectura |
|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---|
| base_clipxy1.8 | id | 100 | 30 | – – | – | – | – | – | – | – | referencia |
| base_clipxy1.8 | ood_near | 98 | 2 | – – | – | – | – | – | – | – | referencia |
| base_clipxy1.8 | ood_far | 100 | 0 | – – | – | – | – | – | – | – | referencia |
| base_clipxy1.8 | global | 298 | 32 | – – | – | – | – | – | – | – | referencia |

## 4. Éxito vs. distancia fuera de la cobertura (`ood_dist_m`)

**base_clipxy1.8**

| Intervalo (m) | n | Éxito % [IC] |
|---|---:|---|
| (−∞; 0] | 100 | 30.0 [21.9; 39.6] |
| (0; 0.05] | 148 | 1.4 [0.4; 4.8] |
| (0.05; 0.1] | 50 | 0.0 [0.0; 7.1] |

Regresión logística (por 0.1 m): coeficiente -4.802 [-6.472; -3.133], razón de momios 0.01, p = <0.001, n = 298.

## 5. Señal de término

| Modelo | Éxitos | Con done al éxito % [IC] | false_done mediana [IQR] | p90 |
|---|---:|---|---|---:|
| base_clipxy1.8 | 32 | 0.0 [0.0; 10.7] | 0.0 [0.0; 0.0] | 0.0 |

## 6. Métricas descriptivas (mediana [IQR], p90)

| Modelo | Tier | sim_time_s | path_length_m | min_dist_tcp_obj_m |
|---|---|---|---|---|
| base_clipxy1.8 | id | 120.1 [59.4; 120.2], p90 120.4 | 1.287 [0.929; 1.819], p90 2.362 | 0.0279 [0.0097; 0.0617], p90 0.1042 |
| base_clipxy1.8 | ood_near | 120.2 [120.1; 120.2], p90 120.4 | 1.491 [1.095; 2.208], p90 3.138 | 0.0662 [0.0400; 0.0892], p90 0.1047 |
| base_clipxy1.8 | ood_far | 120.2 [120.1; 120.4], p90 120.5 | 1.292 [0.958; 1.623], p90 2.324 | 0.1045 [0.0914; 0.1239], p90 0.1339 |
| base_clipxy1.8 | global | 120.2 [120.0; 120.3], p90 120.5 | 1.365 [0.955; 1.833], p90 2.574 | 0.0792 [0.0328; 0.1025], p90 0.1232 |
