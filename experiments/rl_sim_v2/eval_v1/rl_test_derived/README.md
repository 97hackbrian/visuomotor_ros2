# rl_test sin el fallo de infraestructura de la instancia 42 (sensibilidad)

Derivado de `../rl_test/eval_episodes.csv` (sha256 8f8c489e17ff…, sin modificar).
Quita los 29 episodios de ood_far de la instancia 42 desde el primer `spawn_invalid (fell)` (ood_far_test_016,
2026-12-20 00:41:18Z) hasta el final (ood_far_test_115), sin mirar el resultado de cada uno.

Evidencia del fallo (física de la instancia rota, no la política):
- 17 `spawn_invalid` (fell, dz ≈ −0,39 m);
- 10 `dropped` en menos de 5 s, con elevación de hasta 1,04 m y la pinza a ≥ 9 cm del objeto;
- 1 `sim_timeout`;
- un `success` (115) con la pinza a 131 mm como mínimo del objeto.
Antes de 016 y en las instancias 43 y 44 no hay anomalías. En la base, las 29 poses dieron `time_limit` normal.

## `eval_episodes_d42_rerun_merged.csv` (análisis principal)

Las mismas 29 filas, reemplazadas por su repetición en 3 instancias nuevas (`../rl_test_rerun_d42/`, 2026-12-20
03:23–04:46 -03): mismos argumentos que `eval_final_test.env` salvo `--poses` (solo esas 29), mismo modelo
(`3a10c5ed…`) y semilla. Las 29 dieron `time_limit` sin anomalías; el `success` de 115 era espurio. Lo aprobó el
usuario antes de ver el resultado de la repetición. El análisis con exclusión (archivo de arriba) queda como sensibilidad.
