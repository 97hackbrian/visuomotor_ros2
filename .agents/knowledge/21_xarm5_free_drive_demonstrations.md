# 21. Demostraciones con el xArm5 en Free-Drive (modo manual) (2026-12-02)

Registro técnico para retomar y para el paper. **Estado (2026-12-03): probado en el brazo. El modo libre, el vigilante y
la salida funcionan, pero la J5 no se libera en modo 2: no recolectar hasta resolverlo (§7).** Manual de operación:
`docs/xarm5_free_drive/README.md`. Skill para agentes: `.agents/skills/xarm5-free-drive-collection/SKILL.md`.

## 1. Qué se decidió y por qué

- **Mover el brazo a mano en el modo 2 del controlador** (Manual Mode, gravedad compensada) con la D435i de la brida,
  en lugar de la mano libre con odometría visual (v8, `19_`).
  - La pose sale de los **encoders** (`/xarm/robot_states`, `report_type: dev`, ~100 Hz): sin DROID-SLAM, sin extrínseca
    cámara-TCP, sin pérdidas ni deriva visuales. La cámara ve lo mismo que verá la política.
  - Evidencia del soporte (a confirmar con el brazo): Developer Manual v2.0.1 (modo 2 «Joint teaching», «Manual Mode»,
    «Teach Sensitivity», `End payload setting`, error C37 «Abnormal Motion in Manual Mode»), Hardware Manual v2.7.1
    («Manual Mode: Yes»), SDK `set_mode(2)` + `set_state(0)`, botón de UFACTORY Studio y servicios de `xarm_ros2`.
- **Apagado por defecto y por sesión.** `free_drive_enabled: false` en el YAML; `fd_session.sh up` lo habilita con el
  argumento de launch. Los ensayos de la política y el recolector v8 no cambian. El override de compose solo agrega un
  volumen.
- **El puente es el dueño del modo y de la seguridad** (`xarm5_bridge.py`): el recolector pide `~/free_drive_on` y
  `~/free_drive_off` y publica un latido; el vigilante vive en la Jetson, no en el PC.
- **Carga medida obligatoria** (`free_drive_payload_measured`): con una carga errónea el brazo deriva solo en modo 2 (y
  el controlador puede dar C37). No se entra al modo sin medirla.
- **Un episodio = un `npz` crudo** con los sellos de tiempo propios de cada flujo (cámara y robot). El armado en el PC
  los lleva a una rejilla de 20 Hz; el desfase de relojes se estima aparte (`estimate_time_offset.py`) y se corrige al
  armar (`FD_ROBOT_TIME_OFFSET_S`). Es la lección de v8: guardar crudo y decidir después.
- **Dataset de entrenamiento = derivado de nombre fijo** (`datasets/<ds>_xarm5.zarr`), con las mismas convenciones que
  `demonstrations_real_v8_xarm5_2026-11-27.zarr` (el del modelo que funciona), atributo de episodio
  `pose_source: "xarm5_encoders"`. Se congela una copia para entrenar.
- **Scripts de sesión en el PC, sin tocar `lab.sh`, `v8_tmux.sh` ni `run_trial*.sh`**: `fd_session.sh` reutiliza `lab.sh stack`
  para la cámara y el puente y el mismo `ssh`/`docker exec` por entrypoint que ellos.

## 2. Archivos

| Qué | Dónde |
|---|---|
| Recolector (Jetson, Python 3.8, Humble) | `visuomotor_bringup/scripts/xarm5_freedrive_recorder.py` (+ `freedrive_logic.py`) |
| Parámetros del recolector | `visuomotor_bringup/config/xarm5/xarm5_freedrive_recorder_params.yaml` |
| Puente (servicios `~/free_drive_on/off`, vigilante) | `visuomotor_bringup/scripts/xarm5_bridge.py`, bloque Free-Drive de `xarm5_real_params.yaml` |
| Volumen de los crudos | `deploy/jetson/docker-compose.freedrive.yml` |
| Sesión desde el PC | `tools/xarm5/freedrive/fd_session.sh` (`check up collect pull build status emergency-exit down`) |
| Voz y pitidos | `tools/xarm5/freedrive/fd_announcer.sh`, `make_fd_beeps.py` (`.beeps/` en `.gitignore`) |
| Armado del dataset | `build_freedrive_dataset.py`, `make_freedrive_training_set.sh` |
| Desfase cámara-robot | `estimate_time_offset.py` |
| Programa de celdas | `make_freedrive_schedule.py`, `experiments/collection_schedules/freedrive_schedule_v1.csv` (192 entradas) |
| Pruebas sin hardware | `check_freedrive_bridge.py`, `check_freedrive_pipeline.{sh,py}`, `make_synthetic_episodes.py`, `fake_d435i_camera.py`, `tests/test_freedrive_logic.py`, `tests/test_freedrive_builder.py` |
| Manual de operación | `docs/xarm5_free_drive/README.md` |

## 3. Formato del episodio crudo (versión 1)

Carpeta `<output_root>/<dataset>/` (Jetson: `/ros_ws/datasets/raw_freedrive/<ds>/`; PC: `datasets/raw_freedrive/<ds>/`).
Por episodio: `episode_NNNN.npz` (temporal + `os.replace`), `episode_NNNN.json` (después del npz) y `episode_NNNN.sha256`
(formato `sha256sum`). Opcionales: `schedule.csv` (copia del programa) y, en el PC, `discards.json`.

- `npz`: `image` (uint8, N×256×256×3, `INTER_AREA`), `image_stamp`/`image_recv`; `depth` (uint16 mm, 256 px,
  `INTER_NEAREST`, alineada al color; 0 filas con `record_depth: false`); `robot_stamp/recv/pose` (mm y rad, tal cual
  `RobotMsg.pose`)/`joints`/`mode`/`state`/`err`/`warn`.
- `json` (`format_version: 1`): tiempos (`t_start`, `t_free_drive_confirmed`, `t_onset`, `t_hold_start`, `t_stop`),
  `stop_reason` (`auto_hold|manual|timeout|mode_changed|controller_error|robot_states_lost|camera_lost|bridge_lost`),
  `save_trigger`, `qc_ok` y `qc`, entrada del programa y etiqueta, cámara (`K`, `D`), parámetros del puente y del
  recolector, `git_commit`, `npz_sha256`.
- La referencia del formato es el código: `freedrive_logic.write_episode` (archivos y orden de escritura),
  `FreeDriveRecorder._build_arrays` y `_build_meta` (arreglos y claves del JSON) y el lector `build_freedrive_dataset.py`.
  Voz: líneas `[VOZ] <texto>` y `[BEEP] start|stop|saved|warn|error|motion` en la salida del recolector. Imágenes
  sintéticas: código de tiempo de 16 bloques en la franja superior (`fake_d435i_camera.encode_timecode`).

## 4. Seguridad (resumen; detalle en el manual, sección d)

Bloqueos de entrada (habilitado, fuera de dry-run, desarmado, estado fresco, sin error, juntas lejos del límite, carga
medida); vigilante (latido 1 s, error, salida del modo 2, duración máxima 180 s, junta cerca del límite, estado perdido);
`~/arm` y movimientos rechazados durante el modo; el puente siempre desarmado en este flujo; un solo dueño del puente;
un solo recolector (`flock`); `emergency-exit`.

Cambios del recolector entrados con el cierre de esta tarea: `bridge_status_timeout_s` (3,0 s; sin `~/status` del puente
durante la grabación, parada `bridge_lost`); los huecos que bloquean el guardado se miden con los sellos de los datos
(`robot_stamp`/`image_stamp`), y los atrasos del propio recolector (`recv`) y los huecos de profundidad solo advierten
(no pierden datos); `[H][H]` también vale mientras guarda (SAVING); en Humble se atrapa `ExternalShutdownException`.

Por qué un `SingleThreadedExecutor` (`executor_threads: 1`): con `MultiThreadedExecutor` de 8 hilos se midieron en el PC
paradas de 0,3-0,8 s de todo el proceso (huecos de robot y cámara a la vez); con un hilo, huecos máximos de 14 ms
(robot) y 37 ms (cámara). Repetir la medición en la Jetson (Humble) en el piloto.

## 5. Pruebas hechas (sin hardware)

- Puente contra driver falso (`check_freedrive_bridge.py`): 41/41, incluidos los rechazos de `set_mode` inyectados
  (`/fake_xarm/refuse_set_mode`): sin confirmar el modo 0, el puente conserva la bandera, sigue rechazando `~/arm` y
  reintenta como mucho una vez por segundo.
- Cadena completa (`check_freedrive_pipeline.sh`): 40/40 en 3 de 3 corridas (2026-12-03). Latido: `free_drive_active`
  False a 0,97–1,00 s y modo 0 a 0,98–1,01 s tras `kill -9` del recolector; puente muerto: parada `bridge_lost` a
  ~2,5 s; desfase estimado +0,044, +0,046 y +0,044 s para +0,040 s reales. Dos defectos de la prueba corregidos ese
  día: la cámara falsa fechaba la pose con la hora de llegada y sin interpolar (sesgo de hasta +0,016 s; ahora sello
  del driver e interpolación lineal) y, con el puente recién relanzado, `free_drive_off` responde «No recent robot
  state» hasta tener estado (la prueba reintenta hasta 15 s). Además hizo falta `fd_wobble_mm/hz` en el driver
  falso: con una sola campana de mínimo jerk el desfase no es identificable. Verificador LISTO; código de tiempo
  coherente frame a frame.
- `pytest tests/test_freedrive_logic.py tests/test_freedrive_builder.py`: 26/26 con ROS cargado (el código de tiempo
  necesita `rclpy`); la lógica también pasa en Python 3.8 (imagen `ros2-galactic`, 19/19).
- Jetson (Humble, Python 3.8): el puente, el recolector y `freedrive_logic.py` compilan con Python 3.8.10 (imagen
  `ros2-galactic`), y el `rclpy` de Humble (imagen `x86_64-ros2_humble-image`) tiene `try_shutdown` y
  `ExternalShutdownException`. Que arranquen de verdad en la Jetson se comprueba en el piloto.
- Registros de la sesión: `fd_session.sh collect` guarda la salida del recolector en
  `experiments/freedrive_sessions/<fecha>/recorder_<hora>.log`, que git ignora (`*.log`); el `NOTES.md` de esa carpeta sí
  se versiona, como en los ensayos.
- `check_xarm5_bridge.py` falla a veces 5c, 26 o 27 (carreras de tiempo de la prueba: lee justo después de
  `set_joints`), igual con el puente de HEAD que con el nuevo (3 + 3 corridas): no es un retroceso.
- Scripts de sesión: `bash -n`, `FD_DRYRUN=1` de cada subcomando, y una prueba con un `ssh` falso que ejecuta los
  scripts del contenedor contra un `ros2` falso: `check`, `status`, `pull` (copia, idempotencia, conflicto de sha256 y
  fallo de `sha256sum -c`), `emergency-exit` (éxito del servicio, falla con respaldo del driver, sigue en modo 2),
  `down` (rechaza con modo 2), `up` (rechaza con un puente corriendo), `collect` (tmux, `pipe-pane`, voz). `shellcheck`
  no estaba instalado.
- Anunciador con un registro falso con ANSI y retornos de carro (`FD_ANNOUNCER_MUTE=1`). Detalle: `LC_ALL=C` es
  necesario para el `sed` que quita ANSI (los rangos `[@-~]` fallan en UTF-8).

## 6. Pendiente (el piloto, con hardware)

Criterios P0-P9 en el manual, sección f: preparación, chequeo, rechazos, deriva (< 5 mm y < 1° en 10 s), latido
(salida en ≤ 1,5 s), duración máxima, salto al salir (< 2 mm), desfase (≥ 3 episodios, p90 − p10 ≤ 0,05 s; a 10 cm/s,
20 ms son 2 mm), tres demos con el programa hasta el veredicto LISTO del verificador, y fijar los parámetros. Preguntas
abiertas en la sección k: deriva con la carga medida, sensibilidad, choques, salto de modo 2 a 0, desfase de relojes,
disco (~140 MB por demo de 20 s; 25-40 GB el programa), CPU y tiempo de guardado de la Jetson, frecuencia real de color,
manos en la vista, TCP offset = 0, nombres de servicios del driver.

Parte 2 (profundidad): el crudo ya la guarda alineada y `FD_WITH_DEPTH=1` la agrega al zarr; el modelo v8 no la usa.

## 7. Primera sesión con el brazo (2026-12-03)

Detalle en `experiments/freedrive_sessions/2026-12-03/NOTES.md`; muestras en `probe/`.

**Resultados sin recolector** (`fd_probe.py`):
- deriva sin tocar: 0,003 mm en HOME3 y 0,0 mm en una pose baja extendida, en 19 s cada una;
- 63 s moviendo a mano sin error (TCP p95 56 mm/s);
- salto al salir: 0,00 mm;
- latido perdido: fuera del modo 2 a los 0,83 s.

Carga ESTIMADA: 0,15 kg, centro de masa [40, −10, 20] mm. Ojo: en modo 2, el controlador deja quieto el brazo que nadie
empuja, así que la deriva nula no prueba que la carga esté bien.

**C37 («Abnormal Motion in Manual Mode»):**
- ocurrió ~80 ms después de entrar, con el brazo AGARRADO; el puente ya había respondido éxito;
- el SDK tiene `set_mode(2, detection_param)`: con 0 la detección de movimiento está encendida, y es la que da C37;
  el servicio `set_mode` de `xarm_ros2` no pasa el parámetro;
- solución adoptada (`8ef0806`): voz «Suelta el brazo», `hands_off_delay_s`, comprobación `entry_settle_s` en el
  recolector y `free_drive_settle_s` en el puente.

**Confirmación de frenos** (pedido del usuario): a veces no se liberan los 5 frenos; se ponen y se quitan desde RViz
hasta que se liberan todos.
- El recolector exige [B] (o `~/confirm_brakes`), respaldado por `mt_brake` y `mt_able`.
- La confirmación se invalida con un error del controlador, un bit en 0 o la pérdida de `robot_states`.

**Bloqueante: la J5 no se libera en modo 2.**
- En 63 s tomó 2 valores distintos (0,0003°), frente a cientos de las otras juntas: el controlador la SOSTIENE.
- Los 3 episodios del piloto (`demonstrations_freedrive_pilot`, 0–2) no valen.
- Hipótesis: el controlador o firmware no la libera, o la sensibilidad es baja (el puente no la fija; UFACTORY usa 3
  por defecto, rango 1–5). Los documentos de UFACTORY no hablan de bloqueos por junta.
- Diagnóstico preparado: `tools/xarm5/freedrive/fd_j5_test.sh` (versión de firmware, sensibilidad 3 y 5, girar solo la
  muñeca). Si no sale, el «Manual Mode» de UFACTORY Studio con el puente apagado.

**Operación:**
- **Reloj de la Jetson:** sin internet no hay NTP y arrancó en 1970. Se pone desde el PC con
  `sudo -n date -s @<epoch>` y `hwclock -w`, con todo apagado.
- **Compilación de la imagen sin internet:** `pip install --no-build-isolation` (`d70138b`).
- **`fd_session.sh collect`:** usa `command ssh`, porque el shell del usuario convierte `ssh` en el de kitty y el
  recolector no arrancaba.
- **Cámara en la Jetson:** color a 29,9 Hz y profundidad alineada a ~29 Hz.

