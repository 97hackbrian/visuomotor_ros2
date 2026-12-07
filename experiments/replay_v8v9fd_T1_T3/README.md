# Reproducción offline de T1 y T3 en las 48 demos de prueba (ruta de la Jetson)

Dataset: `datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr` (v9 corregida). Demos: la lista de validación de T1 y T3 (`_2026-12-06_val_episodes.json`): 23 v8 (las mismas de la validación de e125), 20 v9 y 5 Free-Drive. Parámetros: `deploy/jetson/config/jetson_policy_params.yaml` (auto-stop 0,60 x 5). Observación de la demo (*teacher forcing*): mide comandos y parada, no el error compuesto del lazo cerrado.

## Criterio (fijado antes de ver los resultados)

para la época ganadora de cada modelo (fijado ANTES de ver los resultados):
  1. menos fallas en la ruta de la Jetson = demos sin parada + paradas prematuras (> 1 s antes del done de la demo);
  2. menor error de parada mediano (posición comandada al parar frente al final de la demo) en las 48 demos;
  3. desempate (< 1 mm): menor p90 del error de parada y, después, menor error de comando medio.
Se informan además: paradas tardías (> 1 s después), por fuente (v8 = las mismas 23 de validación de e125, v9, fd) y
por clase de altura de la herramienta sobre la mesa base, con IC bootstrap al 95 % por demo de la mediana.

## Resultados (48 demos; error de parada: mediana [IC 95 % bootstrap])

| Modelo y época | Fallas | Tardías (> 1 s) | Error de parada (mm) | p90 (mm) | Error de comando (mm) | Validación: ADE / FDE / F1 |
|---|---|---|---|---|---|---|
| T1 e35 **(ganadora)** | 9 (2 sin parar, 7 prematuras) | 8 | 17.8 [13.8-19.5] | 32.8 | 9.5 | 9.52 / 16.47 / 0.802 |
| T1 e50 | 13 (5 sin parar, 8 prematuras) | 6 | 18.0 [10.1-18.8] | 33.4 | 9.5 | 9.35 / 16.19 / 0.800 |
| T1 e65 | 13 (5 sin parar, 8 prematuras) | 7 | 14.8 [11.2-19.2] | 32.5 | 9.5 | 9.28 / 16.07 / 0.802 |
| T1 e80 | 13 (5 sin parar, 8 prematuras) | 7 | 13.7 [9.7-19.1] | 29.1 | 9.6 | 9.25 / 16.03 / 0.800 |
| T3 e35 **(ganadora)** | 10 (3 sin parar, 7 prematuras) | 6 | 14.1 [9.1-19.4] | 28.0 | 9.4 | 9.50 / 16.42 / 0.804 |
| T3 e65 | 12 (4 sin parar, 8 prematuras) | 5 | 13.5 [9.1-20.0] | 31.4 | 9.5 | 9.23 / 16.00 / 0.803 |
| T3 e100 | 13 (4 sin parar, 9 prematuras) | 7 | 14.7 [9.1-20.6] | 30.7 | 9.5 | 9.13 / 15.85 / 0.789 |
| T3 e130 | 12 (4 sin parar, 8 prematuras) | 7 | 17.3 [9.9-20.3] | 29.2 | 9.5 | 9.05 / 15.75 / 0.788 |
| T3 e180 | 13 (5 sin parar, 8 prematuras) | 5 | 13.6 [9.3-19.9] | 29.5 | 9.5 | 9.06 / 15.80 / 0.784 |
| e125 (v8, desplegado) | 18 (10 sin parar, 8 prematuras) | 4 | 17.0 [11.1-20.3] | 34.2 | 10.7 | - |

## Por fuente (ganadoras y e125): fallas / tardías / error de parada mediano (mm)

| Grupo (n) | T1 e35 | T3 e35 | e125 (v8, desplegado) |
|---|---|---|---|
| fd (5) | 3 / 0 / 19.2 | 3 / 1 / 19.3 | 4 / 0 / 36.4 |
| v8 (23) | 4 / 5 / 16.4 | 4 / 5 / 9.9 | 6 / 4 / 17.8 |
| v9 (20) | 2 / 3 / 17.9 | 3 / 0 / 15.9 | 8 / 0 / 10.5 |

## Por clase de altura de la herramienta (ganadoras y e125): fallas / tardías / error de parada mediano (mm)

| Grupo (n) | T1 e35 | T3 e35 | e125 (v8, desplegado) |
|---|---|---|---|
| alta (>20) (15) | 2 / 2 / 17.8 | 3 / 1 / 17.4 | 6 / 0 / 12.0 |
| baja (4-12) (4) | 0 / 0 / 18.6 | 0 / 0 / 14.9 | 1 / 0 / 19.8 |
| media (12-20) (5) | 2 / 1 / 20.3 | 2 / 0 / 17.4 | 4 / 0 / 9.1 |
| mesa (<4 cm) (24) | 5 / 5 / 17.0 | 5 / 5 / 10.9 | 7 / 4 / 17.9 |

## Época ganadora con 3 semillas del ruido de la difusión

| Modelo, época y semilla | Sin parar (v9) | Prematuras | Tardías | Error de parada si para: mediana / p90 (mm) |
|---|---|---|---|---|
| T1 e35 s0 | 2 (0) | 7 | 8 | 17.9 / 33.0 |
| T1 e35 s1 | 2 (0) | 7 | 8 | 16.4 / 37.1 |
| T1 e35 s2 | 2 (0) | 9 | 8 | 18.0 / 30.9 |
| T3 e35 s0 | 3 (1) | 7 | 6 | 16.7 / 28.4 |
| T3 e35 s1 | 3 (1) | 6 | 5 | 13.9 / 30.9 |
| T3 e35 s2 | 4 (1) | 8 | 6 | 17.9 / 29.9 |

## Mapa por demo (N sin parar, P prematura, L tardía; número = error de parada en mm)

| Demo | Fuente | Altura (cm) | T1 e35 | T1 e50 | T1 e65 | T1 e80 | T3 e35 | T3 e65 | T3 e100 | T3 e130 | T3 e180 | e125 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| episode_7 | v8 | 1 | L 6 | L 6 | L 5 | L 5 | L 6 | L 5 | L 4 | L 6 | L 5 | L 6 |
| episode_27 | v8 | 2 | N 6 | N 7 | N 7 | N 6 | N 7 | N 9 | N 11 | N 12 | N 13 | N 9 |
| episode_47 | v8 | 1 | N 3 | N 3 | N 3 | N 3 | N 6 | N 6 | N 5 | N 4 | N 5 | N 5 |
| episode_67 | v8 | 2 | L 4 | L 3 | L 4 | L 4 | L 4 | L 4 | L 6 | L 7 | L 6 | L 3 |
| episode_107 | v8 | 2 | P 32 | P 32 | P 32 | P 22 | P 32 | P 32 | P 31 | P 32 | P 31 | P 33 |
| episode_117 | v8 | 2 | P 55 | P 52 | P 50 | P 51 | P 50 | P 53 | P 51 | P 51 | P 51 | P 53 |
| episode_127 | v8 | 2 | . 32 | P 40 | P 40 | P 39 | . 27 | P 37 | P 37 | P 40 | P 38 | . 32 |
| episode_137 | v8 | 2 | L 5 | L 4 | L 6 | N 10 | L 5 | L 4 | L 4 | L 6 | N 5 | L 12 |
| episode_157 | v8 | 1 | L 10 | N 10 | N 11 | N 11 | L 8 | N 11 | N 11 | N 10 | N 10 | N 12 |
| episode_167 | v8 | 1 | L 4 | L 3 | L 4 | L 5 | L 8 | L 6 | L 6 | L 5 | L 6 | L 5 |
| episode_197 | v8 | 2 | . 15 | L 7 | L 12 | L 8 | . 5 | . 8 | . 5 | . 4 | . 5 | . 11 |
| episode_207 | v8 | 2 | . 27 | . 27 | . 20 | . 21 | . 22 | . 22 | . 28 | . 23 | . 23 | P 39 |
| episode_227 | v8 | 2 | . 12 | . 13 | L 9 | L 9 | . 14 | . 12 | L 8 | L 8 | L 8 | . 20 |
| episode_256 | v9 | 47 | P 28 | P 27 | P 26 | P 28 | P 34 | P 41 | P 41 | P 42 | P 42 | . 4 |
| episode_258 | v9 | 12 | L 6 | L 6 | L 5 | L 5 | . 9 | . 8 | L 6 | L 5 | L 5 | N 9 |
| episode_269 | v9 | 44 | L 6 | N 7 | N 6 | L 7 | . 14 | . 9 | . 10 | . 8 | . 7 | N 15 |
| episode_285 | v9 | 33 | . 30 | . 29 | . 29 | . 25 | . 29 | . 30 | . 29 | . 26 | . 29 | N 9 |
| episode_302 | v9 | 46 | . 23 | . 24 | . 24 | . 23 | . 25 | . 25 | . 25 | . 26 | . 25 | N 12 |
| episode_315 | v9 | 13 | . 38 | . 25 | . 24 | . 24 | . 17 | . 24 | . 22 | . 22 | . 22 | N 7 |
| episode_356 | v9 | 47 | . 36 | . 35 | . 41 | . 40 | . 27 | . 24 | . 29 | . 28 | . 28 | N 6 |
| episode_412 | v9 | 33 | L 4 | N 6 | N 8 | N 9 | N 8 | N 9 | N 9 | N 9 | N 8 | . 16 |
| episode_423 | v9 | 38 | . 9 | . 9 | . 9 | . 10 | . 8 | . 7 | . 7 | . 8 | . 8 | N 11 |
| episode_432 | v9 | 12 | P 20 | P 20 | P 20 | P 19 | P 18 | P 21 | P 21 | P 21 | P 21 | P 24 |
| episode_434 | fd | 2 | P 20 | P 23 | P 20 | P 21 | P 22 | P 19 | P 20 | P 20 | P 18 | P 21 |
| episode_453 | fd | 11 | . 19 | . 19 | . 20 | . 20 | . 17 | . 17 | P 18 | . 18 | . 19 | P 57 |
| episode_454 | fd | 17 | P 42 | P 41 | P 42 | P 41 | P 19 | P 32 | P 32 | P 34 | P 33 | P 44 |
| episode_459 | fd | 22 | . 16 | . 2 | . 1 | . 2 | L 3 | L 2 | L 3 | L 3 | . 2 | . 24 |
| episode_468 | fd | 39 | P 12 | P 10 | P 12 | P 9 | P 26 | P 13 | P 13 | P 20 | P 15 | P 36 |

## Carpetas de la reproducción de las épocas ganadoras

- T1: `visuomotor_core/outputs/train_real_v8v9fd_R1_relative_ee_e150/replay_e35` (y `_s1`, `_s2`; checkpoint `visuomotor_core/outputs/train_real_v8v9fd_R1_relative_ee_e150/checkpoints/epoch_35`)
- T3: `visuomotor_core/outputs/train_real_v8v9fd_R2_relative_ee_e180/replay_e35` (y `_s1`, `_s2`; checkpoint `visuomotor_core/outputs/train_real_v8v9fd_R2_relative_ee_e180/checkpoints/epoch_35`)

## Lazo cerrado ROS 2 simulado de las épocas ganadoras (`tools/xarm5/check_policy_closed_loop_sim.py`)

Puente simulado en dry-run, `policy_node` con CUDA Graph, 4 demos por modelo (v8 `episode_7`; v9 `episode_256` a 47 cm
y `episode_412` a 33 cm; Free-Drive `episode_468` a 39 cm). Resultados en `experiments/closed_loop_sim/T{1,3}_e35_<demo>/`.

| Modelo | Rechazos del puente | Comandos | Auto-stop | Coseno del desplazamiento (7 / 256 / 412 / 468) |
|---|---|---|---|---|
| T1 e35 | 0 en las 4 | 20,0 Hz | 4 de 4 | 0,987 / 0,778 / 0,997 / 0,936 |
| T3 e35 | 0 en las 4 | 20,0 Hz | 4 de 4 | 0,979 / 0,761 / 0,998 / 0,989 |

`episode_256` da coseno bajo en todos los modelos (R1 e65: 0,774): es la demo v9 donde todos paran antes en la
reproducción. En lazo cerrado, T3 sí para en `episode_412` (en la reproducción no paraba en ninguna semilla).

## Lectura

- **Época 35 en los dos modelos.** Es la de menos fallas. Las épocas posteriores suman de 2 a 4 (sin parar o
  prematuras), aunque el ADE mejora menos de 0,5 mm: con más épocas empeora la decisión de parar, como en v8. También es el
  máximo del F1 del término en la validación.
- **Ambos corrigen el fallo de e125 con la herramienta a otra altura.** En las 20 demos v9, e125 no para en 7. T1 e35 para en
  las 20, con 3 semillas. T3 e35 para en 19: no para en `episode_412` en ninguna semilla de la reproducción, aunque sí en
  lazo cerrado.
- **8 demos fallan en los 10 modelos, e125 incluido.**
  - 4 son demos v8 con el final fuera del alcance del brazo (`episode_27/47/107/117`), ya excluidas en el análisis de e125.
  - 4 paran > 1 s antes de la etiqueta del final, a 1–4 cm de la meta: `episode_432` (v9) y `episode_434/454/468`
    (Free-Drive). Lo probable es que la etiqueta del final de esas demos llegue tarde; revisarla.
- **T1 y T3 quedan empatados** (9 y 10 fallas en 48). T1 es más estable entre semillas: en las demos alcanzables, 0
  demos sin parar. T3 para más cerca en las 23 v8: 9,9 mm frente a 16,4 mm de T1 y 17,8 mm de e125.
- **Auto-stop:** 0,60 × 5 (el de la Jetson) sigue siendo el mejor compromiso para los dos.
- **Límite:** la reproducción usa las observaciones de la demo (*teacher forcing*). El lazo cerrado simulado reproduce la
  cadena ROS 2 con el puente, pero no la escena. La prueba final es el robot, con el piso del vigilante activo.
