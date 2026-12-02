# Resultados del modelo v8 (época 125): análisis y figuras para divulgar

- **Modelo:** época 125 de `train_real_v8x5_relative_ee_e400`, entrenado con la copia congelada
  `demonstrations_real_v8_xarm5_2026-11-27`.
  - 207 demos de entrenamiento y 23 de validación, partidas por episodio.
  - La elección se explica en `.agents/knowledge/20_v8_training.md` §6–8.
- **Estado:** verificado offline y en simulación ROS 2, y evaluado en el xArm5 físico el 2026-11-30 (v8: 8/8 en la condición estándar, 8/10 contando todos los intentos; detalle en `experiments/xarm5_real_trials/2026-11-30/NOTES.md`).
- **Figuras:** en inglés, en PDF vectorial y en PNG a 300 DPI.
  - Quedan en local, porque el `.gitignore` excluye `*.pdf` y `*.png`, igual que las demás figuras del repo.
  - Se rehacen con los comandos de abajo.
- **Cifras:** todas versionadas en `results.json`.

Regenerar (contenedor; las corridas están en `visuomotor_core/outputs/`, fuera de git):

```bash
R=visuomotor_core/outputs/train_real_v8x5_relative_ee_e400; DS=datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr
# 1. Ruta de la Jetson offline con trayectorias (y otras semillas), y el modelo de referencia sobre las mismas demos
python3 tools/xarm5/replay_policy_offline.py --checkpoint $R/checkpoints/epoch_125 --dataset $DS --episodes val --out-dir $R/replay_e125 --save-traces
python3 tools/xarm5/replay_policy_offline.py --checkpoint $R/checkpoints/epoch_125 --dataset $DS --episodes val --out-dir $R/replay_e125_s1 --seed 1 --save-traces
python3 tools/xarm5/replay_policy_offline.py --checkpoint deploy/jetson/model_v7 --dataset $DS --episodes <lista de val> --out-dir $R/replay_v7_on_v8val --save-traces
# 2. Análisis y figuras (~1 min en GPU; --replot rehace solo las figuras desde la caché)
python3 tools/xarm5/analyze_policy_results.py --run-dir $R --epoch 125 \
    --diagnostics $R/baseline_diagnostics_e50 $R/baseline_diagnostics_e100-400 \
    --replay $R/replay_e125 --replay-seeds $R/replay_e125_s1 $R/replay_e125_s2 \
    --reference-checkpoint deploy/jetson/model_v7 --reference-replay $R/replay_v7_on_v8val \
    --reference-label "Deployed v7 model" --out-dir experiments/v8_policy_results
```

## Qué figuras usar

Los trabajos de `bio/` (UMI, DP3, Diffusion Policy, cosecha de pimientos y de tomates) muestran casi siempre lo mismo:
- cómo se recolectan los datos y con qué precisión;
- qué cubren;
- cómo se elige el modelo;
- qué aporta frente a líneas base y ablaciones;
- la tasa de éxito real por condición.

Para este trabajo:

| # | Qué cuenta | Figura | Análogo en `bio/` |
|---|---|---|---|
| 1 | La tarea y su variedad (posición y orientación de la herramienta) | `deploy_package/home3_reference_view.png` de la corrida (existente) | UMI, Fig. 8a: estados iniciales superpuestos |
| 2 | Precisión de las poses de los datos (DROID-SLAM contra el robot) | `experiments/vio_gt/2026-11-24/runs/*/vio_vs_robot_droid_rgbd_ft1.png` y tablas del conocimiento 18. Falta una figura resumen entre corridas | UMI, Fig. 12: precisión del SLAM |
| 3 | Cobertura de celdas × orientaciones y alcance del brazo | `datasets/evaluations_real_v8_xarm5/fig5_coverage_cells_orientations.png` y `fig_xarm5_workspace_vs_demos.png` (existentes) | DP3, Fig. 3: generalización espacial |
| 4 | Por qué esta época | **`fig1_checkpoint_selection`** | DP3, Fig. 5 (curvas de aprendizaje); DP discute lo difícil de elegir el checkpoint |
| 5 | Dónde aporta el aprendizaje frente a la cinemática | **`fig2_event_aligned_errors`** | Líneas base de DP y DP3 |
| 6 | Usa la visión, reconoce la llegada y supera al modelo anterior | **`fig3_vision_and_termination`** | DP3, Tabla IV: ablación de la representación visual |
| 7 | Resultado en la ruta de despliegue, por dificultad | **`fig4_deployed_path_outcomes`** | Pimientos, Fig. 9 (dificultad); UMI explica sus fallos por límites articulares |
| 8 | Informe completo del modelo (material suplementario) | `final_report/final_model_report.png` de la corrida (existente) | — |
| — | **Falta: tasa de éxito en el robot por categoría y latencia en la Jetson** | Requiere la Jetson | Tabla central de UMI, DP, DP3 y pimientos; Consistency Policy, Tabla III |

**Para una presentación corta:**
- la 1;
- el panel c de la 4;
- el panel b de la 6;
- el panel a de la 7;
- la tasa de éxito real, cuando exista.

## Figuras nuevas: leyendas para el artículo y lectura

### Fig. 1, `fig1_checkpoint_selection`

> **Checkpoint selection on held-out demonstrations.** (a) Denoising loss on the training demonstrations (epoch
> mean) and on the held-out ones. The held-out loss reaches its minimum near epoch 10 and rises about eightfold by
> epoch 400 while the training loss keeps falling. (b) Final displacement error at 0.75 s on held-out windows for the
> policy and for the policy fed images from another demonstration, against constant-velocity and hold-pose
> extrapolation. (c) Termination F1 of the done flag, and fraction of windows starting from rest whose predicted
> direction lies within 25.8° (cos > 0.9) of the demonstrated one. The selected checkpoint (epoch 125, dashed)
> maximizes termination F1. Later epochs lower the displacement error by only 0.4 mm while both decision metrics
> degrade.

**Lectura:** más épocas memorizaron las demos de entrenamiento. La época se elige por las decisiones, no por la
pérdida ni por la última época.

### Fig. 2, `fig2_event_aligned_errors`

> **Where the learned policy beats kinematic extrapolation.** Final displacement error at 0.75 s for every held-out
> window, aligned (a) to the demonstrated motion onset and (b) to the demonstrated arrival. Values are averaged per
> demonstration in 0.25-s bins; the shading is the 95% bootstrap CI over 23 demonstrations, and inference uses 5 DDIM
> steps as on the robot.
>
> - The policy is the only predictor that anticipates the movement in the last 0.5 s before it starts: 16 mm, against
>   21 mm for constant velocity and 25 mm for hold.
> - While the hand is still at rest, it already predicts some motion.
> - During smooth motion and after arrival, constant-velocity extrapolation is more accurate (about 11–13 mm against
>   about 22 mm mid-motion).
> - Images from another demonstration roughly double the policy error throughout.

**Lectura:** explica por qué la política pierde contra la velocidad constante en los promedios. Con demos suaves,
extrapolar a mitad del movimiento es fácil. El aprendizaje aporta donde la cinemática no puede, que es arrancar hacia
la herramienta, y la visión se usa todo el tiempo.

### Fig. 3, `fig3_vision_and_termination`

> **Vision and termination.**
>
> **(a) Where to go from rest.** The bars show the fraction of held-out windows that start from rest whose predicted
> displacement lies within 25.8° of the demonstrated one.
> - The windows start at a speed below 1 cm/s and have at least 1 cm of demonstrated motion within the horizon: 221
>   windows from 23 demonstrations.
> - The error bars are 95% bootstrap CIs over demonstrations.
> - The selected policy reaches 50% [36, 67], more than twice the mean training direction (22%). With images from
>   another demonstration it drops to 13%. The previously deployed v7 model reaches 40% [28, 56].
>
> **(b) When to stop.** The done flag is predicted on the deployed inference path (offline replay with temporal
> ensembling and three executed steps per inference) and aligned to the demonstrated arrival.
> - Within arm reach, the selected policy crosses the auto-stop threshold about 0.1 s after arrival.
> - For demonstrations ending beyond the arm's reach (n = 5) it does not.
> - Neither does the v7 model, on average, on the same 18 reachable demonstrations.

**Lectura:** la política mira la imagen para decidir hacia dónde ir y cuándo parar. El modelo desplegado (v7) no
reconoce la llegada en las escenas nuevas, que fue su fallo en el robot con la herramienta girada.

### Fig. 4, `fig4_deployed_path_outcomes`

> **Outcomes on the deployed inference path.** Offline replay of the Jetson pipeline, with auto-stop at a done flag
> of 0.6 for 5 consecutive steps.
>
> - **(a) Paths.** Commanded and demonstrated TCP paths in the robot base frame, seen from above. The plot also shows
>   the table cells of the collection schedule, the bridge safety box and the 0.70-m radius; markers show where each
>   episode stopped.
> - **(b, c) Errors at the stop.** (b) Distance between the stop and the demonstrated goal, and (c) orientation error
>   at the stop. Results are grouped by tool orientation for demonstrations within the arm's reach, and separately for
>   those flagged as ending beyond it.
>
> Within reach, the policy stopped in 18 of 18 demonstrations:
> - one stop came more than 1 s early;
> - the distance from the stop to the goal had a median of 17.9 mm, a p90 of 32.6 mm and a maximum of 38.9 mm;
> - all rotated tools stopped (±90°: 4/4; 180°: 3/3), with median orientation errors of 1.4–1.7° per group.
>
> Beyond reach, it never stopped on time.

**Lectura:** los fallos se concentran donde el brazo no alcanza la vista final, igual que en UMI los fallos por
límites articulares. La herramienta girada, que hizo fallar a v7 en el robot, funciona offline.

## Cifras clave

**Mismas 18 demos de validación dentro del alcance, ruta de la Jetson** (auto-stop 0,6 × 5):

| | Paran | Prematuras (> 1 s) | Nunca paran | Parada → meta: mediana / p90 / máx (mm) |
|---|---|---|---|---|
| v8, época 125, semilla 0 | 18/18 | 1 | 0 | 17,9 / 32,6 / 38,9 |
| v8, época 125, semilla 1 | 18/18 | 2 | 0 | 14,6 / 29,1 / 50,6 |
| v8, época 125, semilla 2 | 18/18 | 1 | 0 | 15,7 / 31,0 / 43,9 |
| v7 desplegado (época 200) | 7/18 | 0 | 11 (0/4 a ±90°) | 7,0 / 23,0 / 33,1 (solo las 7 que paran) |

**Por ventana, en las 23 demos de validación** (IC del 95 %, bootstrap por demo):

| | Dirección desde el reposo correcta | F1 del done |
|---|---|---|
| v8, época 125 | 50 % [36–67] | 0,76 [0,61–0,86] |
| v8 con imágenes de otra demo | 13 % [10–17] | — |
| v7 desplegado | 40 % [28–56] | 0,26 [0,08–0,42] |
| Dirección media del entrenamiento | 22 % [9–34] | — |

**Otras cifras:**
- **Lazo cerrado ROS 2 simulado:** `episode_7`, `episode_87` (celda 9, 90°) y `episode_137` (180°). En los tres, 0
  rechazos del puente, auto-stop y 20 Hz.
  - Recorre el 72 %, 67 % y 83 % del desplazamiento de la demo: la prueba reproduce el video a la velocidad de la demo
    con el puente a 0,05 m/s.
  - v7 daba 76–87 % y llegó en el robot. Es una prueba de integración y de dirección, no de llegada.
- **Suavidad de los comandos:** el p95 del paso entre comandos es de 6,0 mm (12 cm/s), contra 4,3 mm de la demo. Lo
  absorben el suavizador de 1,5 Hz y el límite de velocidad del puente.

## Cautelas

- **Teacher forcing:** la reproducción toma las imágenes de la demo, así que no responden a lo que hace la política. El
  éxito en lazo cerrado solo se mide en el robot.
- **Pocas demos:** son 23 de validación y los intervalos son anchos. Una demo de 18 no basta para distinguir épocas
  vecinas.
- **Comparación con v7, solo en decisiones:** v7 se entrenó con la extrínseca cámara-TCP vieja (traslación 0) y con
  otra definición del done, así que sus errores de posición no son comparables.
  - Que nunca pare no depende de eso: cada demo termina con ~2,5 s de quietud sobre la herramienta.
- **Partición sistemática:** la validación toma un episodio de cada 10, y la cobertura por combinación queda desigual.
  Por ejemplo, la celda 1 a −45° tiene 1 demo de entrenamiento y 3 de validación. Una de ellas es la parada prematura
  que se repite en todas las épocas (`episode_207`).
