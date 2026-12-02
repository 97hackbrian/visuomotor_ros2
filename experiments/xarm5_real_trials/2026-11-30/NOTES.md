# Ensayos en el xArm5 real, 2026-11-30: v7 y v8, flujo normal y flujo rápido

Complementa `summary.md` y `trials.csv`, que genera `tools/xarm5/real_trial_metrics.py` tras cada intento. Aquí van
los juicios manuales, los tiempos y los incidentes.

## Montaje

- **Jetson:**
  - repo en `/home/hackbrian/visuomotor_ros2` (usuario `jetson`), llevado de `1de48bd` a `c13f629` y después a
    `388c8d6` con `git bundle`, porque desde `ssh` la Jetson no puede leer GitHub;
  - imagen reconstruida (`visuomotor_jetson:realsense`, `7494fe36d307`, 40 s de colcon). Respaldo de la anterior:
    `visuomotor_jetson:realsense-2026-11-23` (`050cfc257ac2`);
  - modelos: `/ros_ws/model` = v8 época 125 (`a8beb9a…`) y `/ros_ws/model_v7` = v7 época 200 (`5c5c7ed…`), los dos
    verificados con `sha256sum -c`.
- **Sin pinza:** el puente se lanza con `gripper_type:=none`. Con el valor del YAML (`xarm_gripper`), el controlador da
  C19 y el puente no arma.
- **Puente a 5 cm/s, auto-stop 0,60 × 5, vigilante 45 s y piso 0,15 m.**
- **Intentos 1–2:** imagen vieja, YAML viejo (caja |y| ≤ 0,30) y flujo normal.
- **Intentos 3 en adelante:** imagen nueva (puente a ±177°, caja |y| ≤ 0,35).
- **Desde el intento 13:** tope de J1 de `go_home3` en 1,2 rad (`388c8d6`, aprobado por el usuario). Antes era 0,5.

## Resultados

Éxito = parada automática a ≤ 5 cm sobre la herramienta, sin intervención (protocolo del README).

| Intento | Modelo | Flujo | Posición | Parada (s) | Resultado |
|---|---|---|---|---|---|
| 1 | v7 | normal (imagen vieja) | centro | 21,4 | éxito |
| 2 | v7 | normal (imagen vieja) | derecha, rectas | 21,4 | éxito (y recortada a −0,300 por la caja vieja) |
| 3 | v8 | normal | c5 0 | 32,3 | éxito |
| 4 | v8 | normal | c8 +90 | 32,9 | éxito |
| 5 | v8 | normal | c2 −90 | 32,2 | éxito |
| 6 | v8 | rápido (ep. 1) | c5 0 | 32,3 | éxito |
| 7 | v8 | rápido (ep. 2) | c8 +90 | 29,8 | éxito |
| 8 | v8 | rápido (ep. 3) | c2 +90 | 26,6 | éxito (ver nota 1) |
| 9 | v7 | rápido (ep. 1) | c9 0 | 23,7 | éxito (ver nota 1) |
| 10 | v7 | rápido (ep. 2) | c7 0 | — | **fallo**: fue a la derecha (y = −0,20) con la herramienta a la izquierda; el usuario lo paró con la parada de emergencia a z = 0,175 m |
| 11 | v7 | rápido (ep. 3) | c4 0 | 32,0 | éxito sobre la herramienta, vista final corrida a la izquierda (z horizontal −3,5) |
| 12 | v7 | rápido (ep. 4) | c6 0 | 25,0 | éxito |
| 13 | v7 | rápido (ep. 5) | c8 0 | 23,5 | éxito |

- **v8:** 6/6 (IC de Wilson al 95 %: 61–100 %), con ±90° incluidos. La muñeca giró hacia el lado correcto en las dos
  orientaciones (intentos 5 y 8).
- **v7:** 6/7 (49–97 %). Falló c7 (lejos a la izquierda): no reconoció dónde estaba la herramienta (done máx. 0,003).
- **Sin probar:** el v8 en las celdas laterales (1, 3, 4, 6, 7 y 9), a 180° y en c7.

**Notas:**
1. **Falsos negativos de `real_trial_metrics.py`:** en los intentos 8 y 9 la imagen final muestra la herramienta
   centrada con las hojas arriba, como en las demos, pero la métrica dio «no». Los motivos fueron la vista a z = 1,9
   de las demos (intento 8) y la escala 1,23 (intento 9). Se cuentan como éxitos tras revisar `final.png`.
2. **Etiqueta del intento 8:** decía «c2 −90», pero `pre.png` muestra las hojas a la derecha (+90). Se corrigió en
   `trials.csv`, `trials.jsonl` y `summary.md`.

## Intentos 14–18 (corridos por el usuario, 14:52–15:35)

- **Modelo:** v8 época 125 (confirmado por el usuario), flujo rápido. Fueron los episodios 2 a 5 de una nueva sesión
  del servidor.
- **Etiquetas:** las puso el agente después, a partir de `pre.png`, porque los intentos se corrieron sin etiqueta. En
  el 17 y el 18 una mano sostiene las tijeras al empezar. El usuario no detalló qué se probó en esos dos intentos.

| Intento | Posición (según `pre.png`) | Parada (s) | Resultado |
|---|---|---|---|
| 14 | — | — | solo quedó `pre.png`, sin registro del episodio |
| 15 | c8 0 | 28,3 | éxito (done máx. 0,99) |
| 16 | c8 0 (repetición) | 27,9 | éxito (done máx. 1,00) |
| 17 | derecha, herramienta en la mano | — | no paró: fue a la derecha (y ≈ −0,20 m) y siguió avanzando con correcciones laterales; el done tuvo un pico único de 0,40 y el vigilante cortó a los 45 s |
| 18 | centro, herramienta en la mano | — | avanzó en zigzag lateral sin que el done subiera (máx. 0,02); terminó con un error del driver (`set_servo_cartesian ret=1`) a los 41,9 s, a z = 0,284 m |

- **v8 en condición estándar (intentos 3–8, 15 y 16):** 8/8 (IC de Wilson al 95 %: 68–100 %).
- **v8 con todos los intentos registrados:** 8/10 (49–94 %).
- **Del inicio del episodio a la primera acción:** 0,65–0,71 s, igual que en los intentos anteriores.
- **Gráficas de control:** las de los intentos 8 y 15–18 se regeneraron con las etiquetas corregidas.

## Tiempos (relojes del PC y de la Jetson a 8 ms)

| | Flujo normal, imagen vieja (1–2) | Flujo normal, imagen nueva (3–5) | Flujo rápido (6–13) |
|---|---|---|---|
| Orden en el PC → primera acción | 55,1–56,0 s | 52,2–55,3 s | **32,3–34,1 s** |
| Inicio del episodio → primera acción | — | 5,16–5,21 s (RESET fijo de 5 s) | **0,64–0,73 s** (RESET adaptativo, 0,55–0,62 s) |
| Arranque de `policy_node` (cada intento / una vez) | ~20 s de carga + 6–7 s de CUDA Graph | 17,5–19,7 s | una vez por sesión: 18,2 s (v8) y 17,3 s (v7) |
| Orden en el PC → fin, menos la inferencia | ~85 s | ~85 s | **~54 s** |

- **El reinicio entre episodios funciona:** se probaron 3 episodios seguidos con el v8 y 5 con el v7, sin recargar el
  modelo. No hubo arrastre: en cada uno, el RESET terminó en HOME, la primera acción llegó en < 0,75 s, paró solo y el
  servidor volvió a IDLE.
- **Lo que queda de sobrecarga en el flujo rápido:**
  - ~24 s de la orden al pitido de inicio: copia de scripts, chequeo previo y foto;
  - ~7 s del pitido al inicio del episodio: armar y arrancar el vigilante;
  - ~5 s de espera tras la parada, más ~12 s de métricas.
- **`home` (`go_home3`):** 13–23 s por vuelta.

## Incidentes

- **C19 (pinza):** el YAML pide `xarm_gripper` y no hay pinza instalada. Arreglo: `gripper_type:=none`. Hacerlo
  permanente en el YAML está pendiente del OK del usuario.
- **`scp jetson/*` fallaba por una carpeta `__pycache__`** y se informaba como falta de conexión. Ahora se copian solo
  `*.py` y `*.sh` (`388c8d6`).
- **`git pull` en la Jetson:** GitHub rechaza la clave en sesiones `ssh` no interactivas. Se actualiza con
  `git bundle` desde el PC.
- **Parada de emergencia en el intento 10:** el controlador quedó en C2 / state 4.
  - El driver rechazó el comando (`set_servo_cartesian ret=1`) y el vigilante desarmó y detuvo el episodio.
  - El servidor volvió a IDLE.
  - El usuario soltó la parada, borró el error y llevó el brazo a HOME3.
- **Dos puentes a la vez:** el agente relanzó el puente con `lab.sh stack bridge-start` al mismo tiempo que el usuario
  lanzaba el suyo. Quedaron dos drivers y dos nodos `xarm5_bridge`. Se detuvo solo el del agente, antes de mover nada.
  Regla: un solo responsable del puente por sesión.
- **`ros2 param get` falló** con «empty node name returned by the RMW layer», por el daemon de la CLI después de
  muchos reinicios de nodos. Se arregla con `ros2 daemon stop`.
- **Tope de J1 de `go_home3`:** tras c6 (intento 12) la base quedó a 0,52 rad, por encima del tope de 0,5. Se subió a
  1,2 rad y la vuelta funcionó.

## Logs

- **`jetson_logs/`:** logs del contenedor (puente en dry-run y real, cámara, ensayo en seco, servidor de política) y
  la reconstrucción de la imagen.
- **El log del servidor** se reescribe en cada `server-start`: el del v8 no quedó entero. Su línea de arranque es la
  de la tabla de tiempos.
- **Cada intento** guarda su tramo del log en `trial_NNN/policy.log`.
