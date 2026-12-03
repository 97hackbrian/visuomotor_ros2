---
name: xarm5-free-drive-collection
description: Recolección de demostraciones con el xArm5 movido a mano en Free-Drive (modo manual del controlador), con la D435i en la brida y la pose de los encoders. Cubre el chequeo de la Jetson, el arranque de la cámara y del puente (desarmado, free_drive_enabled), la sesión de recolección en tmux con voz (la opera el USUARIO), la copia verificada de los episodios al PC y el armado del dataset de entrenamiento, más la salida de emergencia del modo manual. Pide confirmación antes de levantar el puente y antes de emergency-exit si no es una emergencia en curso. Nunca mueve ni arma el brazo. Usar cuando el usuario quiera preparar, correr o cerrar una sesión de Free-Drive, o traer y armar sus datos. Argumentos clave=valor: dataset, schedule, jetson, jetson_repo, gripper_type, offset.
---

# Skill: recolección en Free-Drive del xArm5 (v0.2, 2026-12-03; probada en el brazo: J5 sin liberar, no recolectar aún)

> **Estado:** los scripts están probados sin red (`FD_DRYRUN=1` y un `ssh` falso). **El robot y la cámara aún no
> están en el laboratorio**: antes de la primera sesión real hay que hacer el piloto (`docs/xarm5_free_drive/README.md`,
> sección f). Tras cada sesión: anotar en el §6 lo que falló y cómo se arregló, y subir la versión.
>
> **Documentos:** manual `docs/xarm5_free_drive/README.md`; conocimiento `.agents/knowledge/21_xarm5_free_drive_demonstrations.md`.
> **Skills hermanas:** `xarm5-real-robot-trials` (ensayos de la política; comparte `lab.sh`) y
> `v8-handheld-demo-collection` (demos a mano con odometría visual).

## 0. Reglas (no negociables)

- **Nunca mover ni armar el brazo sin un pedido explícito del usuario para esa acción.** Un «continúa» genérico no
  alcanza. Este flujo **no arma nunca** (`~/arm` no se llama) y el brazo lo mueve el usuario con la mano; lo único que
  se mueve solo es `[H][H]` (volver a HOME3, desarmado, con pitido previo), y lo pulsa el usuario.
- **Confirmar con el usuario antes de `up`** (cambia el modo del puente y arranca la cámara; el usuario debe estar
  junto al brazo con la parada de emergencia a mano) y **antes de `emergency-exit` cuando no sea una emergencia en
  curso**. Si el usuario dice que el brazo está suelto o cae, `emergency-exit` va sin preguntar (y se le recuerda
  sujetar el brazo y la parada de emergencia).
- **Quien opera el recolector es el usuario** (teclas Espacio, S, F, D, H H, N, Q en el tmux). El agente prepara, mira
  (`tmux capture-pane`) y cierra, pero no pulsa teclas de grabación ni de HOME3.
- **Nunca desactivar** `dry_run`, caja, límites ni vigilante del puente; no editar el YAML del puente para saltarse la
  carga medida (`free_drive_payload_measured` solo pasa a `true` con la medición hecha por el usuario).
- **Datos:** el crudo (`datasets/raw_freedrive/<ds>/`) nunca se altera ni se borra; descartes solo con `discards.json` y
  el OK del usuario; la copia de la Jetson la limpia el usuario a mano. Entrenar solo con una copia congelada
  (`tools/xarm5/freeze_training_set.sh`).
- Un solo dueño del puente y un solo recolector. Todo `docker exec` del PC con `-u 1000`.
- No tocar git. Sin atribución a IA en ningún archivo.

## 1. Variables

`JETSON` (defecto `jetson@172.16.35.107`), `JETSON_REPO` (ruta del repo en la Jetson; da el commit), `FD_DATASET`
(`demonstrations_freedrive_v1`; **`demonstrations_freedrive_pilot` en el piloto**), `FD_SCHEDULE`
(`experiments/collection_schedules/freedrive_schedule_v1.csv`), `FD_GRIPPER_TYPE` (`none`), `FD_TMUX_SESSION`
(`freedrive`), `FD_RECORDER_ARGS`, `FD_FORCE_SCHEDULE`, `FD_ROBOT_TIME_OFFSET_S`, `FD_WITH_DEPTH`. `FD_DRYRUN=1`
imprime los comandos sin red. Ayuda: `tools/xarm5/freedrive/fd_session.sh -h`.

## 2. Pasos

1. **Chequeo (solo lectura):** `tools/xarm5/freedrive/fd_session.sh check`. Debe terminar sin FALTAS críticas
   (ssh, contenedor, montaje `/ros_ws/datasets/raw_freedrive`, ejecutable del recolector en la imagen, carga medida,
   `set_tcp_load` y `set_teach_sensitivity` habilitados en el driver, disco). Si falta el montaje o la imagen está
   vieja: explicar al usuario la preparación única (manual, sección e); no recrear el contenedor.
2. **Arranque (confirmar antes):** `fd_session.sh up` (cámara + puente real **desarmado** con `free_drive_enabled:=true`).
   Se niega si ya corre un puente: indicar `lab.sh stack bridge-stop`.
3. **Sesión:** `fd_session.sh collect [dataset]` abre el tmux `freedrive` (recolector + voz) y copia el programa. Decir al
   usuario que se engancha con `tmux attach -t =freedrive` y que las demos las opera él. Vigilar con
   `tmux capture-pane -p -t =freedrive:recolector` y `fd_session.sh status`.
4. **Cierre:** el usuario pulsa `[Q]`; `fd_session.sh down [--stack]` (se niega si el brazo está en modo manual).
5. **Traer los datos:** `fd_session.sh pull [dataset]` (rsync sin sobrescribir + `sha256sum -c`; informa conflictos).
   No limpiar la Jetson.
6. **Armar:** `FD_ROBOT_TIME_OFFSET_S=<mediana del piloto> fd_session.sh build [dataset]` (derivado `datasets/<ds>_xarm5.zarr`,
   reemplazado solo si pasa la verificación). Para entrenar: congelar una copia primero.

## 3. Emergencia

`fd_session.sh emergency-exit`: `free_drive_off` del puente; si falla, `set_mode(0)` y `set_state(0)` al driver;
confirma `mode` en `/xarm/robot_states`. Si sigue en 2: parada de emergencia o «Manual Mode» apagado en UFACTORY Studio.

## 4. Piloto

Antes de la recolección definitiva, el piloto P0-P9 (manual, sección f) sobre `demonstrations_freedrive_pilot`: deriva,
latido, duración máxima, salto al salir, desfase (`estimate_time_offset.py`), tres demos hasta el veredicto LISTO. Los
parámetros validados se anotan en la tabla del manual y en `experiments/freedrive_sessions/<fecha>/NOTES.md`.

## 5. Archivos

`tools/xarm5/freedrive/` (`fd_session.sh`, `fd_announcer.sh`, `make_fd_beeps.py`, armador, estimador de desfase,
programa), `visuomotor_bringup/scripts/xarm5_freedrive_recorder.py`, `deploy/jetson/docker-compose.freedrive.yml`,
`docs/xarm5_free_drive/README.md`.

## 6. Registro de sesiones

**2026-12-03, primera sesión con el brazo** (`experiments/freedrive_sessions/2026-12-03/NOTES.md`):

- **Despliegue:**
  - commit, bundle y compilación de la imagen; la compilación falló la primera vez por falta de internet, y se
    arregló en `d70138b`;
  - contenedor recreado con el override;
  - reloj de la Jetson puesto a mano (estaba en 1970).
- **Sin recolector** (`fd_probe.py` con latido manual): deriva 0 mm en HOME3 y en pose baja, 63 s moviendo a mano
  sin error, salto al salir de 0,00 mm, latido perdido a 0,83 s.
- **C37 al entrar con el brazo agarrado:** regla de manos fuera. Ya está en el recolector (voz + `hands_off_delay_s`
  + `entry_settle_s`) y en el puente (`free_drive_settle_s`).
- **Confirmación de frenos con [B]:** el usuario la pidió; se suelta y se aplica desde RViz.
- **Recolector en tmux:** no arrancaba porque `ssh` era el de kitty; ahora usa `command ssh`.
- **Bloqueante:** la J5 no se libera en modo 2. Los 3 episodios del piloto no valen. Diagnóstico:
  `tools/xarm5/freedrive/fd_j5_test.sh`.
- **Al empezar cada sesión:**
  1. `date` en la Jetson; si no es la hora del PC, ponerla con todo apagado;
  2. lanzar el puente sin cámara si solo se prueba el modo (`lab.sh stack bridge-start real` con
     `BRIDGE_EXTRA_ARGS="gripper_type:=none free_drive_enabled:=true"`).
