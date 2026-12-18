# Diseño 2×2 en validación: modelo (base, DPPO) × escena (actual, disposición de v7)

Pre-registrado el 2026-12-18, antes de tener resultados; lo aprobó el usuario ese día.

**Pregunta.** ¿La mejora de DPPO, si la hay, es aprender mejor la tarea o adaptarse a la escena nueva? Después de
grabar v7, el robot se trasladó dentro de la escena (conocimiento 25; informe, `sec:escena`): cambiaron el fondo y la
luz sobre la mesa. DPPO se entrena en la escena actual.

**Celdas** (portátil, RTX 4060, una instancia; mismas 30 poses ID de validación de `eval_poses/v1`, semilla 0,
determinista, 8 pasos ejecutados, recorte x,y 1,8, `max_episode_steps` 2400; `RENDER_PROFILE=gui`,
`CAMERA_RESOLUTION=native`, entorno v2 de `rl_training_params.yaml`):

| Celda | Modelo | Escena | Carpeta |
|---|---|---|---|
| base · actual | `train_500_dataV7_fixed` | `new_world_3.usda` | `base_now/` (repetición con el código de hoy; la del 2026-12-17 dio 8/30) |
| base · v7 | `train_500_dataV7_fixed` | `new_world_3_v7layout.usda` | `../diagnostics/2026-12-18_scene_v7layout/` |
| DPPO · actual | `dppo_v7_sim_v2/last` | `new_world_3.usda` | `rl_now/` |
| DPPO · v7 | `dppo_v7_sim_v2/last` | `new_world_3_v7layout.usda` | `rl_v7layout/` |

El modelo DPPO es la última iteración (`last/`), la misma que la evaluación final en `practicas-Disc`. Llega por
croc con `SHA256SUMS` (`config.json`, `model.safetensors`, `README.md`, `run_config.json`; sin `rl_state.pt`).

**Validez de la escena reconstruida.** Se acepta si la vista en HOME recupera el fondo de v7 (la reja arriba a la
derecha) y acerca la luminancia a la de v7 (`fig_scene_rebuilt`, `stats_rebuilt.json`). Si no, la columna "v7" no se
reporta como escena de v7.

**Análisis.** Éxitos por celda con IC de Wilson. Tres contrastes pareados por pose, McNemar exacto bilateral con Holm:
(1) escena en la base (base·v7 vs base·actual); (2) DPPO en la escena actual (DPPO·actual vs base·actual); (3) DPPO en
la escena de v7 (DPPO·v7 vs base·v7). La interacción, (2) − (3), solo se describe: con 30 poses no hay potencia para
probarla. Son poses de validación y un solo equipo: no reemplazan a la evaluación final en el conjunto de prueba.

**Lectura prevista.**
- (1) positivo: el cambio de escena explica parte de los fallos de la base.
- (2) positivo y (3) nulo: la ganancia de DPPO es sobre todo adaptación a la escena nueva.
- (2) y (3) positivos: DPPO mejora la tarea y no solo la adaptación.
- (2) nulo: sin evidencia de mejora en validación.
Con 30 pares solo se detectan diferencias grandes; un resultado nulo no prueba ausencia de efecto.

**Ejecución.** `run_2x2.sh` (tmux `x2_runner`): espera a que termine la celda base·v7, corre base·actual, espera
`model_ready.txt` (ruta del modelo DPPO en el contenedor, se escribe tras verificar el SHA256) y corre DPPO·actual y
DPPO·v7. Para saltar DPPO·v7 (escena no válida): `touch skip_rl_v7layout`.
