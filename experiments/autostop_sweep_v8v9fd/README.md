# Barrido offline del auto-stop (umbral × paciencia) de T4, T6 y T5

> **Alcance.** Todo es **offline** (*teacher forcing*, reproducción de la ruta de la Jetson en las 48 demos de prueba, 3 semillas del ruido de la difusión). **Nada se probó en el robot**: el xArm5 y la Jetson estuvieron apagados. Un umbral distinto de `0,60 × 5` (el de `deploy/jetson/config/jetson_policy_params.yaml`, que no se tocó) **se valida en el robot antes de adoptarlo**.

## Qué se hizo

- 24 reproducciones con `tools/xarm5/replay_policy_offline.py --save-traces` (mismo dataset `..._2026-12-06b.zarr`, mismas 48 demos y mismos `--params` que `experiments/replay_v8v9fd_T4_T5_T6`): T4 y T6 en e40/e70/e150, T5 en e40/e150, semillas 0–2. Los checkpoints se extrajeron de los `.tar` del WD (`runs/`) y las trazas quedan en `visuomotor_core/outputs/autostop_sweep_v8v9fd/` (fuera de git).
- `tools/xarm5/sweep_autostop_from_traces.py` (numpy + matplotlib, sin GPU ni rutas fijas) evalúa la grilla umbral 0,30–0,80 (paso 0,05) × paciencia {1, 2, 3, 5, 8, 10} con la misma lógica que `replay_policy_offline.py`.
- **Verificación**: las 24 trazas coinciden **exacto** con su `replay_report.json` (`autostop_step` de cada demo con 0,60 × 5, `autostop_rate`, `premature_stops` y los 16 puntos de `autostop_sweep`). En e40, las fallas con 0,60 × 5 son idénticas a la tabla del README previo en las 9 combinaciones (diferencia 0).
- **Selección sin sesgo**: leave-one-out (LOO) por demo (se elige con 47 demos y se evalúa en la que queda fuera), solo con paciencia ≥ 3. Criterio: menos fallas (media de 3 semillas), luego menor error de parada mediano, luego menor p90. Falla = sin parar + prematura (> 1 s antes del done de la demo). Las **tardías no cuentan como falla**, por eso se informan aparte.

## Fallas sobre 48 demos (media de 3 semillas [rango])

| Modelo y época | 0,60 × 5 | LOO (p ≥ 3), honesto | Elegido con las 48 demos *(optimista)* |
|---|---|---|---|
| T4 e40 | 10,7 [10–11] | 11,3 [11–12] | 0,75 × 10 → 9,7 [9–10] |
| T4 e70 | 11,7 [11–12] | 12,0 [12–12] | 0,80 × 10 → 9,7 [9–10] |
| T4 e150 | 13,3 [13–14] | 12,3 [12–13] | 0,80 × 10 → 10,3 [10–11] |
| T6 e40 | 12,0 [11–13] | **10,3 [10–11]** | 0,70 × 10 → 10,0 [9–11] |
| T6 e70 | 12,7 [12–14] | 13,0 [12–14] | 0,80 × 8 → 10,7 [10–12] |
| T6 e150 | 13,3 [13–14] | 12,0 [11–13] | 0,65 × 10 → 11,3 [11–12] |
| T5 e40 | 12,7 [11–15] | 13,7 [13–14] | 0,40 × 10 → 11,3 [11–12] |
| T5 e150 | 13,0 [13–13] | 14,7 [14–15] | 0,60 × 10 → 12,7 [12–13] |

Por semilla (0 / 1 / 2): T6 e40 pasa de `11 / 12 / 13` (0,60 × 5) a `11 / 10 / 10` (LOO); T4 e40 de `10 / 11 / 11` a `11 / 12 / 11`; T5 e40 de `12 / 11 / 15` a `14 / 13 / 14`. Figura con todos los mapas de calor: `autostop_sweep_heatmaps.png` (marco azul = 0,60 × 5; verde = óptimo con las 48 demos; la línea punteada separa paciencia < 3).

## Respuestas

**(a) ¿e40 gana por el modelo o por el umbral?** Por el modelo. Con cada época calibrada por separado y medida con LOO, e40 sigue siendo la mejor en los tres modelos: T4 11,3 (e70 12,0; e150 12,3), T6 10,3 (e70 13,0; e150 12,0) y T5 13,7 (e150 14,7). Subir el umbral (0,65–0,80) y la paciencia (8–10) ayuda a las épocas tardías (T4 e150 baja de 13,3 a 12,3; T6 e150 de 13,3 a 12,0), pero no alcanza a e40. En T4 la diferencia e40–e70–e150 (11,3 / 12,0 / 12,3) cae dentro del rango entre semillas, así que ahí el orden de épocas no es concluyente; en T6 sí lo es (10,3 frente a 12,0–13,0).

**(b) ¿Cambia el orden entre modelos con su umbral calibrado?** Sí, pero la diferencia es pequeña.
- Con 0,60 × 5: T4 10,7 < T6 12,0 < T5 12,7 (rangos que se solapan, T6 y T5 casi empatados).
- Calibrado, mejor época por modelo con LOO: **T6 10,3 [10–11] < T4 11,3 [11–12] < T5 13,7 [13–14]**. T6 pasa a T4 por ~1 falla, y los rangos se tocan en 11: no es una ventaja establecida. T5 queda claramente último (su rango no toca el de T6).
- La selección conjunta de (época, umbral, paciencia) por modelo es **inestable** en T4: en los pliegues alterna entre e40 (23) y e70 (21), y el LOO conjunto empeora a 14,0 [13–15], peor que el de e40 sola. Señal de que con 48 demos y esa grilla hay sobreajuste de la selección. En T6 es estable (47 de 48 pliegues eligen e40, 0,70 × 10; LOO 10,3) y en T5 también (43 de 48: e40, 0,40 × 10).

**Recomendación para el robot (a validar allí).**
- **T6 e40 con 0,70 × 10**: única mejora respaldada por LOO. Frente a 0,60 × 5 baja de 12,0 a 10,3 fallas (−1,7; las 3 semillas por debajo o igual a su 0,60 × 5), y el error de parada donde para baja de 16,4 a 13,1 mm (mediana) y de 31,9 a 24,4 mm (p90). **Costo**: cambia prematuras por demos sin parar (prematuras 7–8 → 3–5; sin parar 4–6 → 5–7) y sube las tardías (3–7 → 6–9); paciencia 10 agrega 0,25 s frente a la paciencia 5 (5 pasos más a 20 Hz). En el robot, una demo sin parar es la falla más cara (la política sigue bajando; el piso del vigilante es obligatorio), así que esta mejora **no es gratuita** y hay que probarla.
- **T4 y T5: no recomiendo cambiar.** Su LOO calibrado (T4 11,3; T5 13,7) es **peor** que 0,60 × 5 (10,7 y 12,7). La mejora que muestra la elección con las 48 demos (T4 9,7; T5 11,3) es optimismo de selección.
- Con 48 demos (23 v8, 20 v9, 5 Free-Drive) y 3 semillas, diferencias de 1 falla están dentro del ruido. Por fuente, T6 e40 0,70 × 10 concentra sus fallas en v8 (5–7) frente a v9 (2–3) y Free-Drive (1–2).

**Revisión (2026-12-12, portátil).** Este barrido no alcanza para comparar modelos ni para cambiar umbrales en el robot.
- **"T6 pasa a T4" no es una comparación justa.** Compara a T6 con la calibración que lo mejora frente a T4 con una que
  lo empeora. Con el mismo 0,60 × 5, T4 (10,7) va por delante de T6 (12,0).
- **Calibrar con 48 demos es inestable.** El mismo script, sobre las trazas de T1 y T3 e35 (13/13 trazas verificadas
  exactas), da de 0,60 × 5 a LOO:
  - T1: 9,7 → 9,3;
  - T3: 10,3 → 13,3.
- **En v8, T6 con 0,70 × 10 sube las demos sin parar** de 3/3/5 a 6/4/5.
- **La campaña del robot usa 0,60 × 5 para todos** (`docs/plans/plan_evaluacion_robot_real.md`). Detalle: conocimiento
  23 §10.

## Archivos

- `summary.json`: grilla por (modelo, época, semilla) en total y por fuente (`fd` 5, `v8` 23, `v9` 20), y la selección LOO por época y por modelo.
- `autostop_sweep_heatmaps.png`: fallas medias (umbral × paciencia) por modelo y época.
- Script: `tools/xarm5/sweep_autostop_from_traces.py` (`--trace MODELO:EPOCA:SEMILLA=carpeta`, `--dataset`, `--out-dir`).
- Trazas (24 reproducciones, 120 archivos, 189 MB, fuera de git): `visuomotor_core/outputs/autostop_sweep_v8v9fd/`; copia verificada en `/mnt/wdc/backup_bc/train_dec_v1/runs/autostop_sweep_v8v9fd_traces.tar` (`SHA256=OK`, `COMPARE=OK`, 197 836 800 B).
