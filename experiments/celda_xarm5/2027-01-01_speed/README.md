# A qué velocidad tienen que moverse las demostraciones (2027-01-01)

Pregunta del usuario: a qué velocidad máxima conviene mover el robot en las demostraciones, para que el modelo la aprenda y funcione bien a esa velocidad en la Jetson, con sus límites de cámara, inferencia y
lazo de control. Los 0,15 m/s que estaban puestos salieron del tope del puente: nadie los había medido.

**Decisión (usuario, 2027-01-01): una velocidad prudente, 0,10 m/s y 0,67 rad/s como máximo, y nada de retardos de la Jetson en la simulación.** Los retardos de este estudio solo sirvieron para elegir la
velocidad, y vuelven en la última evaluación de un modelo antes del robot real (§6). La velocidad se cambia en un solo lugar, `limites` de `tools/sim/celda_xarm5/grabacion_params.yaml`.

## 1. El lazo real, medido

`real_delays.py` lee los 75 ensayos del xArm5 de diciembre de 2026 (`experiments/xarm5_real_trials/`), que guardaron la orden de la política, la suavizada, la del puente y la pose medida (`real_delays.txt`).

| Paso | Tiempo | De dónde sale |
|---|---|---|
| Cámara | 30 imágenes por segundo | `d435i_camera_params.yaml` |
| La política toma una imagen | cada 50 ms (20 Hz) | `jetson_policy_params.yaml` |
| Inferencia | 72 ms; un plan nuevo cada 150 ms (3 acciones) | `benchmark_jetson.py`, 2026-12-07 |
| Órdenes | 20 por segundo en promedio, pero a ráfagas: 18 ms entre dos y 120 ms cada tres | ensayos |
| Filtro, puente y brazo | 210 ms desde la orden hasta el movimiento (150, 50 y 20 ms) | ensayos |
| **Desde que ve algo hasta que se mueve** | **unos 0,35 s** | suma, con 45–50 ms de edad de la imagen y la pose |

La edad de la imagen no está medida por separado: sale del desfase cámara-robot de Free-Drive (45 ms, `docs/xarm5_free_drive/README.md`).

## 2. El modelo del lazo, comprobado contra el robot

`tools/sim/celda_xarm5/jetson_loop.py` reproduce esos tiempos en tiempo simulado, con el promedio de trozos de `policy_node` y el filtro de `pose_smoother` (la prueba los compara con el del nodo). Una política
«perfecta» contesta lo que haría el experto de campo desde la pose que ve.

| | Modelo | Robot real |
|---|---|---|
| Retardo de la orden al movimiento | 195 ms | 210 ms |
| Entre órdenes: mediana y p95 | 18 y 114 ms | 18 y 120 ms |
| Velocidad del brazo con demostraciones a 42 mm/s: mediana y p95 | 26 y 35 mm/s | 25 y 38 mm/s |

Es decir, explica por qué en los ensayos reales el brazo iba a poco más de la mitad de la velocidad de las demostraciones.

## 3. Resultado, 200 agarres por velocidad

`speed_study.py`, con las posiciones de `evaluacion_sim_v9` (`grasps_v9.json`). Sin contacto. Medianas.

| Velocidad máxima | Demostración | Robot, con la Jetson de hoy | Robot, compensando el retardo | Articulación más rápida: demostración y robot compensado (límite 3,14 rad/s) | Se detiene por error |
|---|---|---|---|---|---|
| 0,05 m/s | 15,7 s | 32,2 s | 16,5 s | 1,1 y 1,4 | 0 |
| 0,08 m/s | 10,6 s | 21,9 s | 11,2 s | 1,6 y 1,9 | 0 |
| **0,10 m/s** | **8,9 s** | **18,6 s** | **9,5 s** | **1,9 y 2,4** | **0** |
| 0,12 m/s | 7,8 s | 16,5 s | 8,4 s | 2,2 y 2,9 | 0 |
| 0,15 m/s | 6,8 s | 14,5 s | 7,3 s | 2,7 y 3,1 | 2 de 200, compensando |
| 0,20 m/s (50 agarres) | 5,5 s | 11,8 s | 6,1 s | | 3 de 50 en la misma demostración; 8 de 50 compensando |

- **La precisión no depende de la velocidad:** la garra cierra a 1,7 mm o menos del punto en el plano y a 1,9 mm en altura, en todas, con el brazo quieto (0,7 mm o menos). El experto frena al acercarse, y en los últimos 10 cm hay siempre más de 20
  inferencias.
- **El límite lo pone el brazo** (C24, velocidad articular), no la Jetson.
- **Si la herramienta se corre 4 cm cuando la garra está a 12,** el robot la sigue a cualquiera de esas velocidades: tarda 0,4–0,6 s más (0,3 s compensando) y cierra a 2,1 mm o menos. (50 agarres; uno queda fuera del
  alcance del brazo al correrse, y no cuenta.)
- **Imagen movida:** el punto de sujeción se mueve a 139 px/s (p95, en 640 px) a 0,10 m/s y a 197 a 0,15. Con 16 ms de exposición son 0,9 y 1,3 píxeles de la imagen de 256 que ve el modelo. La exposición de la
  cámara real no está medida, y el simulador no dibuja ese desenfoque.

**Por qué 0,10 y no más:** con la Jetson de hoy, el robot iría a 45 mm/s de mediana y a 71 como mucho, dentro de lo ya probado en el brazo real (el puente a 80 mm/s). Con demostraciones a 0,15 llegaría a
104, que nunca se ha probado. Además, las articulaciones quedan al 60 % de su límite.
**Por qué no menos:** a 0,05 el intento dura casi el doble, y cada demostración trae un 55 % más de imágenes casi iguales.

**El robot va a ir más lento que las demostraciones, y es lo esperado:** entre el 50 y el 61 % de su velocidad, sea cual sea, como en los ensayos de diciembre. Cada plan se calcula desde una pose de hace
0,1–0,35 s y se promedia con los anteriores, así que la orden queda corta. Llega con la misma precisión. Se podría compensar dejando fuera de cada trozo las acciones que ya llegan tarde; el usuario no lo pidió y
`policy_node` no cambia.

## 4. El experto a 0,10 m/s, con contacto y física

En la portátil, con el mundo `8249b3edda45dc19`:

- **Experto: 200 de 200** en `evaluacion_sim_v9` (`../evaluaciones/expert_v9_0.10_laptop/`), 40 de 40 con cada herramienta. Cierra a los 9,2 s de mediana y 10,8 como mucho (7,0 y 8,1 a 0,15 m/s), a 0,9 mm o menos
  del punto y con el brazo quieto (0,34 mm).
- **Con ROS** (driver oficial y puente real): 90 de 90 (10 casos, 9/9 en cada uno). **Ensayo del grabador, sin guardar nada:** 12 de 12, con 2,01 s o más de señal de término.
- **Ritmo:** 550 demostraciones por hora con dos simuladores (620 a 0,15 m/s).
- **En el escritorio:** 200 de 200, con los mismos números (`../evaluaciones/expert_v9_0.10_desktop/`), y ensayo del grabador 12 de 12 con las demostraciones 360 a 371; unas 218 por hora.

## 5. Lo que esto no dice

La política perfecta es el mejor caso: un modelo entrenado suma su propio error. Lo que falla aquí falla con cualquiera; lo que pasa aquí hay que probarlo con el modelo.

## 6. Los retardos, solo antes del robot real (usuario, 2027-01-01)

Las demostraciones y las comparaciones entre modelos van sin retardos. Con el modelo ya elegido hay dos pruebas más (`docs/plans/plan_restante_celda_5_herramientas.md`, C2): la evaluación simulada con
`--jetson-delays`, y unos pocos casos con el programa de la Jetson por toda la cadena de ROS (`ros_policy_trials.sh`).

Las dos se probaron sin un modelo de esta tarea, porque todavía no hay:

- `--jetson-delays` con el experto: 10 de 10, y cierra a los 13–20 s (6–10 sin retardos). Con T3 (el modelo de la aproximación, que no conoce la celda ni cierra la garra) corre y falla, como se esperaba.
- `ros_policy_trials.sh` con T3: `policy_node` carga el modelo, recibe las imágenes del simulador y manda 20 órdenes por segundo por el filtro, el puente y el driver; el brazo se mueve sin errores y no cierra.

## Repetir

```bash
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/celda_xarm5/speed_study.py experiments/celda_xarm5/2027-01-01_speed/grasps_v9.json /tmp/speed.json --blind-to-speed        # hoy
#   … --nudge 0.04      la herramienta se corre        --loop '{"skip": 7, "skip_gripper": 3}'      la columna que compensa el retardo
INSTANCIAS=2 bash tools/sim/celda_xarm5/evaluar.sh experto experiments/celda_xarm5/evaluacion_sim_v9/posiciones.json <nombre>        # con física, a la velocidad de grabacion_params.yaml
```
