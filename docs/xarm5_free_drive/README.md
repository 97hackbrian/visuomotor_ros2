# Demostraciones con el xArm5 en Free-Drive (modo manual)

Manual de operación de la recolección de demostraciones moviendo el brazo xArm5 A MANO, con la D435i montada en la
brida. Estado (2026-12-02): **todo el software está escrito y probado sin hardware; el robot y la cámara todavía no
están en el laboratorio**. Este documento deja listo el día del hardware: preparación única, piloto con criterios de
aprobación, sesión diaria, recuperación y preguntas abiertas. Los valores de la sección «Parámetros validados» están
vacíos hasta que el piloto los fije.

Las herramientas del PC están en `tools/xarm5/freedrive/` (`fd_session.sh` es la entrada); el registro de decisiones y
formatos, en `.agents/knowledge/21_xarm5_free_drive_demonstrations.md`; la skill para agentes, en
`.agents/skills/xarm5-free-drive-collection/SKILL.md`.

> **Regla de seguridad del flujo:** ningún comando de este documento arma el brazo ni lo mueve por su cuenta. El
> puente queda **desarmado** todo el tiempo; el brazo solo se mueve porque el operador lo empuja, y por `[H][H]`
> (volver a HOME3 con el puente desarmado, con aviso sonoro previo). `fd_session.sh emergency-exit` y la parada de
> emergencia del controlador están descritas en la sección d.

---

## a. Qué es y por qué

El operador mueve el brazo a mano en el **modo manual** del controlador (modo 2, «Manual Mode»: el brazo entra en
«zero gravity», la gravedad está compensada y se guía con la mano) con la D435i de la brida mirando la mesa. El
recolector (`xarm5_freedrive_recorder.py`, en la Jetson) graba imagen, profundidad y la pose que reporta el controlador
(`/xarm/robot_states`, `report_type: dev`, ~100 Hz). Al quedar el brazo quieto sobre la herramienta, el recolector sale
del modo manual (el brazo queda bloqueado en su sitio) y guarda un episodio crudo.

Por qué en lugar de la mano libre con odometría visual (v8):

- **La pose sale de los ENCODERS** del brazo, no de una odometría visual: sin DROID-SLAM, sin extrínseca cámara-TCP
  (el conversor usa la pose del TCP tal cual la publica el puente como TF `link_base -> xarm_tcp`), sin pérdidas de
  seguimiento ni deriva.
- **La cámara ve exactamente lo que verá la política**: la misma D435i en la misma brida, la misma altura, el mismo
  encuadre. En v8 la cámara iba en la mano y la pose del TCP se estimaba con una extrínseca medida.
- **Toda pose grabada es una pose real del brazo:** no hay demos inalcanzables por construcción (en v8, el 21 % de los
  frames pasaba el alcance del puente). La caja y el alcance del puente se avisan por voz durante la demo, el control de
  calidad rechaza los finales fuera de ellos y el vigilante saca el brazo del modo si una junta se acerca a su límite
  (sección d).

**Evidencia de que el xArm5 lo soporta** (a verificar el día del hardware; ver preguntas abiertas):

- *Developer Manual v2.0.1* (`bio/xarm5_ufactory_XF1305/xArm_Developer_Manual_v2.0.1.pdf`): el registro de modo de
  movimiento (0x13) define `2: Joint teaching mode` (modo 3, cartesiano, «not yet available»); la tabla de funciones
  describe «Manual Mode: el brazo entra en el modo de “gravedad cero”; como la gravedad está compensada, el usuario
  puede guiar la posición del brazo directamente con la mano» y la «Teach Sensitivity» (nivel 1-5; cuanto mayor, menos
  fuerza para arrastrar la junta). El comando «End payload setting» (0x24, masa y centro de masa) y el error **C37**
  «Abnormal Motion in Manual Mode: revisar que la carga del TCP y el montaje del brazo coincidan con la configuración
  real».
- *Hardware Manual v2.7.1* (XF1305): el «Manual Mode» figura como función del control box (tabla de interfaces del
  controlador, «Manual Mode: Yes»).
- *SDK de UFACTORY*: `arm.set_mode(2)` + `arm.set_state(0)` entra al modo manual; `set_mode(0)` + `set_state(0)`
  vuelve a modo posición. *UFACTORY Studio* tiene el botón «Manual Mode» (se usa de respaldo en la recuperación).
- *`xarm_ros2`* expone `/xarm/set_mode`, `/xarm/set_state` y `/xarm/set_teach_sensitivity` (`xarm_msgs/srv/SetInt16`)
  y `/xarm/set_tcp_load` (`xarm_msgs/srv/SetTcpLoad`: masa en kg y centro de masa en mm), los que usa el puente
  (`~/free_drive_on` y `~/free_drive_off`). Los dos últimos vienen deshabilitados en el driver; este repo los habilita en
  `ufactory_driver.services` de `xarm5_real_params.yaml`.

Este modo **no** está probado todavía con este brazo, esta cámara ni esta base: eso es el piloto (sección f).

---

## b. Qué NO cambia

- El **recolector v8** (`vo_collector_node`, con RTAB-Map/DROID) y su dataset `demonstrations_real_v8*` no se tocan.
- Los **ensayos de la política** (`run_trial*.sh`, `lab.sh`, `policy_node`) y el puente en su uso normal siguen igual:
  `free_drive_enabled: false` en `xarm5_real_params.yaml`. Sin Free-Drive habilitado, `~/free_drive_on` responde
  «disabled» y el vigilante no existe. Solo se habilita **por sesión** con el argumento del launch
  (`free_drive_enabled:=true`, que `fd_session.sh up` agrega), que sobrescribe el YAML.
- `deploy/jetson/docker-compose.freedrive.yml` es un override que **solo agrega un volumen**
  (`datasets/raw_freedrive` del repo de la Jetson -> `/ros_ws/datasets/raw_freedrive`). No cambia imagen, red, ni
  variables.
- El dataset de entrenamiento sale con las mismas convenciones que `demonstrations_real_v8_xarm5_2026-11-27.zarr`
  (estado 8D, acción 9D, 20 Hz, imagen 256x256 `cv2.INTER_AREA`, hemisferio `home`, coordenadas relativas a HOME3).

---

## c. Arquitectura

```
 PC (laboratorio)                                    Jetson Orin Nano (contenedor visuomotor_orin_inference, ROS 2 Humble)
 ------------------------------------------         ----------------------------------------------------------------------
 tools/xarm5/freedrive/fd_session.sh  --ssh-->      driver xarm_api  <--TCP-->  controlador xArm5 (modo 0 / modo 2)
   check | up | collect | pull | build               |   /xarm/robot_states (~100 Hz: pose mm/rad, juntas, mode, err)
   status | emergency-exit | down                    |   /xarm/set_mode, set_state, set_tcp_load, set_teach_sensitivity
 tmux "freedrive":                                   v
   ventana recolector --ssh -t--> docker exec  -->  puente  /xarm5_bridge   (DESARMADO, dry_run:false, free_drive_enabled:=true)
   ventana voz: fd_announcer.sh (log: [VOZ]/[BEEP])    ^  servicios Trigger: ~/free_drive_on, ~/free_drive_off, ~/go_home3
 datasets/raw_freedrive/<ds>/   <--rsync (pull)--      |  ~/status (1 Hz), ~/free_drive_active (TRANSIENT_LOCAL), TF link_base->xarm_tcp
   (CRUDO maestro, verificado con sha256)             |  vigilante: latido, error, modo, duración, junta, estado perdido
 datasets/<ds>_xarm5.zarr  <--build--                 |
   (DERIVADO, nombre fijo)                            |  latido: std_msgs/Empty a 10 Hz en /xarm5_freedrive/heartbeat
                                                      recolector /xarm5_freedrive_recorder  (FSM IDLE>STARTING>RECORDING>STOPPING>REVIEW>SAVING)
                                                         <- /camera/camera/color/image_raw, .../aligned_depth_to_color/image_raw, camera_info
                                                         <- /xarm/robot_states, /xarm5_bridge/status
                                                         -> /jetson datasets/raw_freedrive/<ds>/episode_NNNN.{npz,json,sha256}
                                                         ~/state, servicios ~/start ~/stop ~/save ~/discard ~/force_save
```

Flujo de datos de un episodio: Espacio -> el recolector pide `free_drive_on` (puente: carga del TCP, sensibilidad,
`set_mode(2)`) y empieza a publicar el latido -> graba hasta quedar quieto `auto_stop_hold_s` (2,5 s) -> pide
`free_drive_off` (modo 0, brazo bloqueado) -> control de calidad -> guarda `npz` (a un temporal y `os.replace`), después
`json`, después `sha256`. Si el recolector muere, el latido se corta y el puente sale solo del modo manual en ~1 s.

El PC no interviene en el lazo de seguridad (el vigilante vive en el puente de la Jetson). El teclado del recolector va
por `ssh -t` + `docker exec -it`: si el enlace cae, lo esperable es que el terminal se cierre y el recolector muera;
entonces el latido se corta y el puente saca el brazo del modo manual en ~1 s. Ese comportamiento se confirma en el
piloto (P4: matar el recolector; añadir cortar el Wi-Fi).

---

## d. Seguridad

**Bloqueos de entrada** (`~/free_drive_on` rechaza si no se cumplen todos):

1. `free_drive_enabled` verdadero (por el launch);
2. fuera de `dry_run` (`dry_run: false`; el modo cambia el modo del robot);
3. puente **desarmado**;
4. estado del robot fresco (`/xarm/robot_states` reciente);
5. sin error del controlador (`err == 0`);
6. todas las juntas a más de `joint_limit_margin_rad` (0,10) de su límite;
7. carga medida: `free_drive_payload_measured: true` (masa, centro de masa; sin esto el brazo deriva solo en modo 2).

**Manos fuera al entrar (C37, observado el 2026-12-03).** Si el operador tiene agarrado el brazo en el instante en que
entra al modo 2, el controlador marca el error C37 («Abnormal Motion in Manual Mode») unos 80 ms después y vuelve a
modo 0. Antes `~/free_drive_on` podía responder éxito porque alcanzaba a ver el modo 2. Ahora:

- El puente, tras confirmar el modo 2, espera `free_drive_settle_s` (0,5 s; 0 = sin espera) comprobando que el modo
  sigue en 2 y `err == 0`. Si se cae, responde fallo («Free-drive dropped right after entry ... Keep your hands OFF the
  arm ...») y no marca el modo como activo.
- El recolector avisa «Suelta el brazo. Entro al modo libre.», espera `hands_off_delay_s` (2,0 s) y recién entonces pide
  el modo libre. Tras entrar, vuelve a comprobar `entry_settle_s` (1,0 s) que el modo 2 se sostiene sin error. Solo
  entonces dice «Libre. Ahora puedes tomar el brazo.» y empieza a grabar. Regla: entrar con las manos fuera y tomar el
  brazo solo cuando la voz lo indique.
- Si se cae: voz con el error, pitido de error, vuelta a IDLE y la confirmación de frenos queda invalidada.
  Release brakes en RViz limpia el error; luego se confirma de nuevo con `[B]`.

**Confirmación de frenos a mano.** Al liberar los frenos a veces no se sueltan las cinco juntas. El operador debe
comprobarlo de oído antes de empezar:

1. En RViz, menú «Release brakes (motors hold the arm)» (servicio del puente `~/brakes_off`). Escuchar que se liberen
   las cinco juntas.
2. Si alguna no se liberó: «Engage brakes» (`~/brakes_on`) y «Release brakes» otra vez hasta que se liberen todas
   («Check brakes» solo lee el estado).
3. Pulsar `[B]` en el recolector (o llamar al servicio `~/confirm_brakes`). Solo se acepta en IDLE o REVIEW y si
   `robot_states` lo respalda: sin error y los cinco bits de `mt_brake` y de `mt_able` en 1. Si no, la voz dice qué
   juntas tienen el freno puesto o el motor deshabilitado, o el error del controlador.
4. Sin confirmación, `[Espacio]` y `~/start` se rechazan («falta confirmar los frenos...»). `[I]` no salta esta
   confirmación.

La confirmación se invalida sola, con aviso de voz, si aparece un error del controlador, algún bit de `mt_brake` o
`mt_able` pasa a 0, o `robot_states` deja de llegar más de `stream_timeout_s` en IDLE o REVIEW. Durante la grabación
solo se marca como no confirmada (no aborta; la parada la manejan el vigilante y la lógica de siempre) y la voz avisa
al volver a IDLE. Al arrancar el recolector también hay que confirmar. Si el episodio se detiene por error del
controlador, la voz pide soltar el brazo, Release brakes en RViz y luego `[B]`. Cada episodio guarda en su JSON
`brakes` (`brakes_confirmed_t`, `mt_brake` y `mt_able` al empezar), y `~/state` publica `brakes_confirmed=<True|False>`.

| Parámetro | Dónde | Valor | Qué hace |
|---|---|---|---|
| `free_drive_settle_s` | `xarm5_real_params.yaml` | 0,5 | espera del puente tras confirmar el modo 2 (0 = sin espera) |
| `require_brake_confirmation` | `xarm5_freedrive_recorder_params.yaml` | true | exige `[B]` antes de empezar |
| `hands_off_delay_s` | ídem | 2,0 | pausa entre «Suelta el brazo» y el pedido del modo libre |
| `entry_settle_s` | ídem | 1,0 | tiempo que el modo 2 debe sostenerse antes de dejar tomar el brazo |

**Vigilante** (el puente sale del modo manual y vuelve a modo posición, que bloquea el brazo):

| Causa | Valor | Texto en `free_drive_exit_reason` |
|---|---|---|
| Latido perdido | `free_drive_heartbeat_timeout_s` = 1,0 s | `heartbeat_lost_(>_1.0_s)` |
| Error del controlador | `err != 0` | `controller_error_C<n>` |
| El robot sale del modo 2 | `mode != 2` | `robot_left_manual_mode_(mode=<n>)` |
| Duración máxima | `free_drive_max_duration_s` = 180 s | `maximum_duration_reached_(180_s)` |
| Junta cerca de su límite | `joint_limit_margin_rad` | `joint_near_its_limit:_...` |
| Estado del robot perdido | `robot_state_timeout_s` | `robot_state_lost_(robot_states)` |

- `~/arm` y los movimientos a HOME (`go_home1/2/3`, etc.) se **rechazan** mientras el modo manual esté activo:
  «Free-drive active: call ~/free_drive_off first.». Con el modo ya cerrado, `~/go_home3` mueve el brazo con el puente
  desarmado (lo usa `[H][H]`).
- Si al salir el controlador no confirma `mode == 0`, el puente conserva el estado «free-drive activo» y reintenta
  (como mucho 1 vez por segundo), y el texto de recuperación indica sujetar el brazo, la parada de emergencia, apagar
  «Manual Mode» en UFACTORY Studio o `fd_session.sh emergency-exit`.

**Qué hace cada falla del recolector** (parámetros en `xarm5_freedrive_recorder_params.yaml`):

- *Cámara o `robot_states` sin datos* más de `stream_timeout_s` (0,5 s): parada del episodio (`camera_lost` o
  `robot_states_lost`), a REVIEW sin guardado automático.
- *El `~/status` del puente deja de llegar* más de `bridge_status_timeout_s` (3,0 s) durante la grabación: parada con
  motivo `bridge_lost` (el puente caído deja de vigilar; el brazo puede seguir en modo 2).
- *Huecos de datos que bloquean el guardado automático*: se miden con los **sellos de los datos** (`robot_stamp` >
  `robot_gap_problem_s` = 0,1 s, `image_stamp` > `camera_gap_problem_s` = 0,2 s). Los atrasos del propio recolector
  (`recv`) y los huecos de profundidad solo **advierten**: no pierden datos.
- *Disco:* `min_free_disk_gb` (3,0).
- `[H][H]` (volver a HOME3) vale también mientras el recolector guarda (estado SAVING).

**Emergencia (en este orden):**

1. Sujetar el brazo con la mano (al bloquearse o al caer la carga, puede moverse).
2. Parada de emergencia del controlador (siempre disponible, siempre sobre todo lo demás).
3. `tools/xarm5/freedrive/fd_session.sh emergency-exit`: pitido y «SUJETA EL BRAZO»; llama a
   `/xarm5_bridge/free_drive_off` (espera 8 s); si falla o no hay puente, `set_mode(0)` y `set_state(0)` directo al
   driver (`/xarm/set_mode`, `/xarm/set_state`); confirma `mode` leyendo `/xarm/robot_states`. Si sigue en modo 2:
   parada de emergencia, o apagar «Manual Mode» en UFACTORY Studio. No hace preguntas.

**Reglas de operación:**

- **Un solo dueño del puente**: `fd_session.sh up` se niega si ya corre un puente (p. ej. el de un ensayo normal).
- **Nunca dos recolectores**: el recolector toma un bloqueo (`flock`) de la carpeta del dataset; `fd_session.sh collect`
  también lo comprueba antes de abrir la sesión.
- El puente **siempre desarmado** en este flujo: ningún script llama a `~/arm`.
- `down` se niega a cerrar con el brazo en modo manual.

---

## e. Preparación única (antes del piloto)

1. **Actualizar el repo de la Jetson** (como en `deploy/jetson/README.md`, sección del bundle; GitHub no es accesible por
   `ssh` desde la Jetson): en el PC, `git bundle create fd.bundle <HEAD_de_la_Jetson>..main`; `scp` a la Jetson; allí
   `git fetch fd.bundle main:refs/remotes/pc/main && git merge --ff-only refs/remotes/pc/main`.
2. **Reconstruir la imagen** (el puente, `freedrive_logic.py` y el recolector van dentro de la imagen; el YAML de
   `config/xarm5` se monta en vivo, el código no):
   `cd deploy/jetson && docker compose -f docker-compose.yml -f docker-compose.realsense.yml -f docker-compose.freedrive.yml build`.
3. **Crear la carpeta y levantar con el override** (desde entonces, **siempre con los tres `-f`**):
   ```
   cd <repo de la Jetson>/deploy/jetson
   mkdir -p ../../datasets/raw_freedrive
   docker compose -f docker-compose.yml -f docker-compose.realsense.yml -f docker-compose.freedrive.yml up -d
   ```
   Recrear el contenedor detiene lo que corre dentro (cámara, puente): hacerlo con todo detenido. `fd_session.sh up`
   nunca lo recrea solo; si falta el montaje, imprime este comando.
4. **Medir la carga** (cámara + soporte + tramo de cable que cuelgan de la brida):
   - **masa** con una balanza (cámara, soporte, tornillos y la parte del cable que cuelga de la brida), en kg;
   - **centro de masa** respecto del **centro de la brida en su marco de herramienta**, en mm `[x, y, z]` (regla o
     CAD del soporte; `z` hacia afuera de la brida);
   - comprobar en **UFACTORY Studio** que el **TCP offset del controlador sea 0** (TCP = brida): es la convención con
     la que se grabaron los ensayos y el dataset v8 (la pose `link_base -> xarm_tcp` del puente es la que reporta el
     controlador), y el centro de masa de la carga se da respecto de la brida;
   - escribir en `visuomotor_bringup/config/xarm5/xarm5_real_params.yaml` (`xarm5_bridge.ros__parameters`):
     ```yaml
     free_drive_tcp_load_kg: <kg>               # 0 .. 3.0
     free_drive_tcp_load_cog_mm: [<x>, <y>, <z>]
     free_drive_payload_measured: true
     ```
     El YAML se monta en vivo: **relanzar el puente** (`down --stack` y `up`) para que lo lea. Sin `true` el puente no
     entra al modo manual.
5. **Sensibilidad** (`free_drive_teach_sensitivity`): `0` = no cambiar el valor del controlador; `1..5` lo fija en cada
   entrada. Empezar con `0` y ajustar en el piloto (pregunta abierta).
6. `fd_session.sh check` debe quedar sin FALTAS críticas (piloto P1).

Variables del PC: `JETSON` (defecto `jetson@172.16.35.107`), `JETSON_REPO` (ruta del repo en la Jetson, opcional: da el
commit del episodio).

---

## f. Piloto (dataset `demonstrations_freedrive_pilot`, nunca el definitivo)

Todo el piloto usa `FD_DATASET=demonstrations_freedrive_pilot`. El crudo del piloto no entra al entrenamiento. Un
operador sujeta o está siempre al alcance de la parada de emergencia. Anotar resultados en
`experiments/freedrive_sessions/<fecha>/NOTES.md`.

| Paso | Qué se hace | Se aprueba si |
|---|---|---|
| **P0 Preparación** | Sección e completa (repo, imagen, montaje, carga medida, TCP offset 0). | `docker inspect` muestra el montaje y `free_drive_payload_measured: true`. |
| **P1 Chequeo** | `fd_session.sh check`. | Sin FALTAS críticas. |
| **P2 Rechazos** | (a) puente en **dry-run** (`lab.sh stack bridge-start dry`): `ros2 service call /xarm5_bridge/free_drive_on std_srvs/srv/Trigger '{}'` debe responder rechazado; (b) puente real con `free_drive_enabled:=false` (sin el argumento): rechazado; (c) puente **armado** (solo con el usuario presente; se puede probar en otro momento): rechazado; (d) `~/arm` con el modo activo: rechazado. | Cada intento responde `success=False` con el motivo y el modo del robot no cambia (`/xarm/robot_states --field mode` sigue en 0). |
| **P3 Deriva** | `FD_RECORDER_ARGS="-p auto_stop:=false" fd_session.sh collect demonstrations_freedrive_pilot`; entrar con Espacio **sin tocar el brazo 10 s**; parar con Espacio. El resumen del recolector muestra `recorrido=` (m). Guardar con `[F]` (el control de calidad lo rechaza por recorrido corto: es lo esperado) y, tras `pull`, medir posición y giro con el comando de abajo. Repetir en HOME3 y con el brazo bajo e inclinado. | Deriva < 5 mm y < 1° en los 10 s, en todas las poses. Si no: rehacer la medición de la carga (sección e). **Nunca recolectar con deriva.** |
| **P4 Latido** | En modo libre (grabando), matar el recolector (`pkill -f xarm5_freedrive_recorder` dentro del contenedor, o cerrar la ventana). | El puente sale del modo en ≤ 1,5 s (`free_drive_exit_reason=heartbeat_lost...`, `mode` vuelve a 0) y el brazo queda sostenido. Medir el tiempo. |
| **P5 Duración máxima** | Poner `free_drive_max_duration_s: 20` en el YAML, relanzar el puente, entrar y no parar. Después **volver a 180** y relanzar. | A los ~20 s el puente sale (`maximum_duration_reached`) y el recolector para (`mode_changed`). |
| **P6 Salto al salir** | 3 demos que terminen quietas en poses distintas (una baja e inclinada). Comparar la última muestra del crudo (`robot_pose[-1][:3]`, en mm, aún en modo 2) con la pose que informa el puente al salir (registro del recolector: «Free-Drive off: ... TCP at [x, y, z] m»). | Diferencia < 2 mm en las 3 paradas. |
| **P7 Desfase** | Grabar 3-5 episodios con **giros rápidos de la muñeca** y vaivenes sobre la mesa con textura. `fd_session.sh pull demonstrations_freedrive_pilot`, y en el PC `docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/freedrive/estimate_time_offset.py --raw datasets/raw_freedrive/demonstrations_freedrive_pilot`. | Al menos 3 episodios con pico ≥ `--min-peak` (0,5) y **p90 − p10 ≤ 0,05 s** (con más dispersión, grabar más episodios de giro). Se usa la **mediana** como `FD_ROBOT_TIME_OFFSET_S`. Escala: a 10 cm/s, 20 ms de desfase son 2 mm entre imagen y pose; en la prueba simulada el estimador dio +0,044 a +0,046 s para un desfase real de +0,040 s. |
| **P8 Tres demos con el programa** | `collect` con el programa; 3 demos completas; `pull`; `FD_ROBOT_TIME_OFFSET_S=<P7> fd_session.sh build demonstrations_freedrive_pilot`. | El armado termina con el veredicto **LISTO** de `verify_training_dataset.py`; en la hoja de contactos (`datasets/demonstrations_freedrive_pilot_xarm5_contact_sheet*.png`): **sin manos en la vista** (si salen: sujetar el antebrazo detrás de la cámara), herramienta centrada al final, el inicio del `done` correcto; y las trayectorias (`_trajectories.png`) dentro de la caja del puente. |
| **P9 Fijar parámetros** | Anotar en `NOTES.md` y en la tabla «Parámetros validados» de abajo: carga, sensibilidad, desfase, `auto_stop_hold_s`, etc. | Tabla completa, con la fecha. |

Deriva de un episodio del piloto (P3), en el PC tras `pull`: posición máxima (mm) y giro máximo (grados) respecto de la
primera muestra:

```
docker exec -u 1000 -w /ros visuomotor_ros2 python3 -c "
import sys, numpy as np
sys.path.insert(0, 'visuomotor_bringup')
from visuomotor_bringup.freedrive_logic import tcp_arrays
z = np.load(sys.argv[1]); xyz, q = tcp_arrays(z['robot_pose'])
d = 1000 * np.linalg.norm(xyz - xyz[0], axis=1).max()
a = np.degrees(2 * np.arccos(np.clip(np.abs(q @ q[0]), 0, 1))).max()
print(f'deriva: {d:.1f} mm, {a:.2f} grados en {len(xyz)} muestras')
" datasets/raw_freedrive/demonstrations_freedrive_pilot/episode_NNNN.npz
```

Si un criterio no se cumple, **no se pasa a la recolección definitiva**: se corrige (carga, sensibilidad, montaje) y se
repite el paso.

### Parámetros validados

| Parámetro | Valor | Fecha | Notas |
|---|---|---|---|
| `free_drive_tcp_load_kg` | 0,15 (ESTIMADA, sin balanza) | 2026-12-03 | Sin manos, 19 s en modo 2 sin deriva en HOME3 y en pose baja; 63 s moviendo sin C37. Pesar cuando se pueda |
| `free_drive_tcp_load_cog_mm` | [40, −10, 20] (ESTIMADO) | 2026-12-03 | Hacia la cámara (`camera_link` a [62,9, −16,3, 18,5] mm del TCP) |
| `free_drive_teach_sensitivity` | **5** | 2026-12-03/05 | Con 3 la J5 queda sostenida y con 5 gira (`fd_j5_test.sh`, 2 de 2 rondas). Fijado en el puente (`8fb0db5`) |
| `free_drive_max_duration_s` | | | |
| `FD_ROBOT_TIME_OFFSET_S` (mediana, p90-p10) | **−0,0447 s** (−0,051 / −0,026) | 2026-12-05 | `estimate_time_offset.py` sobre `demonstrations_freedrive_v1`, con n = 5 episodios de pico ≥ 0,5; salida en `experiments/freedrive_sessions/2026-12-05/time_offset/`. Ojo: sin `--out-dir`, el estimador escribe en la carpeta CRUDA; pasarlo siempre |
| `auto_stop_hold_s` / `min_hold_s` | | | |
| Tiempo de guardado, CPU de la Jetson | | | |
| Frecuencia real de color en la Jetson (Hz) | 29,9 (profundidad alineada ~29) | 2026-12-03 | Con el puente corriendo |
| TCP offset del controlador | | | |
| Latido perdido → modo 0 (P4) | 0,83 s | 2026-12-03 | Criterio ≤ 1,5 s; `fd_probe.py hbloss` |
| Salto al salir (P6) | 0,00 mm | 2026-12-03 | 1 de 3 paradas (falta repetir con el recolector) |

**Estado al 2026-12-03:**
- **No recolectar todavía.** En Free-Drive, la **J5 (giro del TCP) no se libera**: tomó solo 2 valores distintos en
  63 s. Los 3 episodios del piloto no valen.
- **Diagnóstico:** `tools/xarm5/freedrive/fd_j5_test.sh`, con la sensibilidad en 3 y en 5. Si ninguna libera J5, probar
  el «Manual Mode» de UFACTORY Studio con el puente apagado.
- Registro: `experiments/freedrive_sessions/2026-12-03/NOTES.md`.

---

## g. Sesión diaria

```
tools/xarm5/freedrive/fd_session.sh check            # solo lectura
tools/xarm5/freedrive/fd_session.sh up               # cámara + puente real DESARMADO con free_drive_enabled:=true
tools/xarm5/freedrive/fd_session.sh collect          # tmux "freedrive": recolector (teclado) + voz
tmux attach -t =freedrive                            # Ctrl-b d se desengancha sin detener nada; Ctrl-b n cambia de ventana
```

Cada demo (la voz dice la entrada del programa: celda y orientación de las hojas):

0. Al abrir el recolector (y cada vez que se invalida): en RViz, Release brakes, escuchar las cinco juntas (si falta
   alguna, Engage brakes y Release brakes de nuevo) y pulsar **`[B]`**. La voz dice «Frenos confirmados».
1. El brazo en HOME3 (el recolector pide las juntas en HOME3 salvo `[I]`). **Manos fuera del brazo.** **Espacio**: la voz
   dice «Suelta el brazo. Entro al modo libre.»; tras la pausa y el asentamiento, pitido de inicio y «Libre. Ahora puedes
   tomar el brazo». Tomarlo solo entonces.
2. Llevar el brazo con la mano hacia la herramienta; la cámara (en la brida) debe ver la herramienta. Sin manos en la
   vista: sujetar el antebrazo detrás de la cámara.
3. **Quedarse quieto ~4 s** (< 0,5 cm/s y < ~1°/s; `auto_stop_hold_s`) sobre la herramienta: pitido de parada (el brazo queda **bloqueado**) y guardado automático
   (pitido de guardado y «Guardada»). Si el control de calidad rechaza, la voz lo dice (REVIEW).
4. **`[H]` `[H]`** (dos pulsaciones en menos de 3 s): vuelve a HOME3. Antes suena el pitido de **movimiento** y hay 1 s
   de pausa: **apartarse del brazo**. Es lo único que mueve el brazo por sí solo y requiere el puente desarmado.
5. Siguiente entrada del programa.

Teclas: `[B]` confirmar frenos, `[Espacio]/[Enter]` empezar o parar, `[I]` empezar ignorando la comprobación de HOME3 (queda registrado),
`[R]` reposicionar el brazo a mano sin grabar (ver «Demos a distintas alturas»), `[S]` guardar, `[F]` forzar el guardado (episodio con problemas de calidad; queda como `forced`), `[D]` descartar el episodio en revisión (no se guarda),
`[C]`, o `[D]` grabando, cancela la grabación (sale del modo libre y no escribe nada; la entrada se repite), `[H][H]` volver a HOME3, `[A]` repetir el anuncio de la entrada (solo en IDLE; también se repite tras confirmar los frenos con `[B]`), `[U][U]` deshacer la última demostración guardada, `[N]` saltar la entrada del programa, `[Q]` salir, `[?]` ayuda.

**Parada manual y guardado.** Parar con `[Espacio]` deja SIEMPRE el episodio en revisión (`[S]`, `[F]` o `[D]`); solo la parada automática (`auto_hold`) guarda sola. Servicio `~/cancel` = `[C]`.

**Deshacer (`[U][U]`, o el servicio `~/undo_last`; solo en IDLE).** La primera pulsación dice «Deshacer la demostración
número N, <etiqueta>. Pulse U otra vez para confirmar»; la segunda, dentro de `undo_confirm_window_s` (3 s), marca como
descartado el ÚLTIMO episodio guardado que no lo esté (también si se guardó en una corrida anterior) escribiendo un
archivo nuevo `episode_NNNN.discard.json` (`episode`, `schedule_index`, `label`, `reason`, `utc`, `recorder_version`,
`git_commit`). **Nunca** borra ni modifica el `.npz`, el `.json` ni el `.sha256`. La entrada del programa vuelve a ser
la siguiente y se anuncia de nuevo («Demostración N descartada. Se repite: …»). El armador excluye los marcados y el
informe cuenta `discarded_by_marker`; `fd_session.sh pull` (rsync sin sobrescribir) trae los marcadores nuevos.

Pitidos: inicio (1 agudo), parada (2), guardado (3 ascendentes), aviso (1 grave corto), error (3 graves largos),
movimiento (ráfaga rápida: **el brazo se va a mover**).

Al terminar:

```
# en el recolector: [Q]
tools/xarm5/freedrive/fd_session.sh down [--stack]   # cierra el recolector y la voz; --stack: también puente y cámara
tools/xarm5/freedrive/fd_session.sh pull             # Jetson -> PC con sha256sum -c
tools/xarm5/freedrive/fd_session.sh build            # dataset de entrenamiento (derivado)
```

Con `FD_DATASET`, `FD_SCHEDULE`, `FD_GRIPPER_TYPE`, `FD_TMUX_SESSION`, `JETSON`, `JETSON_REPO`, `FD_RECORDER_ARGS`,
`FD_FORCE_SCHEDULE` (ver `fd_session.sh -h`). Un programa distinto del ya copiado a la Jetson se rechaza salvo
`FD_FORCE_SCHEDULE=1`: una sesión no cambia de programa a medias.

### Demos a distintas alturas (programa v2; plan de generalización de altura §5)

Para que el modelo siga a la herramienta cuando no está sobre la mesa. Todo lo de esta sección es opcional: sin el
programa v2 ni `home3_start_mode: near` el recolector se comporta como antes.

**Generar el programa** (no sobrescribe; la factibilidad la calcula con el mismo modelo de alcance que
`make_v8_cells.py`: la vista final a `check_heights_m` sobre la herramienta, con su plano a `table_z + altura`, y la
caja, el alcance y la proyección de 5 GDL del puente):

```
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/freedrive/make_freedrive_schedule.py \
    --kinds "A:40,B:50,C:60,D1:35,D2:15" --platforms-cm "5 10 15 20 25" \
    --hand-classes "baja:5-12,media:12-20,alta:20-30" --seed 0 [--max-tilt-deg 30] --out experiments/collection_schedules/freedrive_schedule_v2.csv
FD_SCHEDULE=experiments/collection_schedules/freedrive_schedule_v2.csv FD_WITH_DEPTH=1 \
    FD_RECORDER_ARGS="-p home3_start_mode:=near" tools/xarm5/freedrive/fd_session.sh collect
```

Tipos (la voz anuncia el tipo y la altura, además de celda y orientación):

| Tipo | Qué hace el operador | Inicio |
|---|---|---|
| A, mesa | Herramienta sobre la mesa, como en v8. | cerca de HOME3 |
| B, plataforma | Herramienta sobre una caja de la altura del bloque (5, 10, 15, 20, 25 cm). | cerca de HOME3 |
| C, en la mano | Herramienta sostenida a la altura del bloque (baja 5-12, media 12-20, alta 20-30 cm); la mano en la vista. | cerca de HOME3 |
| D1, reaproximación | **Antes de empezar**, mover la herramienta a la celda y orientación pedidas **sin tocar el brazo**; después guiar el brazo hasta ella. | pose FINAL del episodio anterior |
| D2, corrección | Mover la herramienta **a mitad del recorrido** y corregir el rumbo. | cerca de HOME3 |

- **Orden por bloques:** A; B por altura de plataforma; C por clase. Cada D1 va justo después de un A, B o C del mismo
  bloque (misma altura) y apunta a otra celda u orientación; los D2 van repartidos. Así el montaje cambia pocas veces.
- **Manos:** una guía el brazo desde el antebrazo, lejos de la cámara; en C y D la otra sostiene la herramienta, que debe
  verse desde el primer cuadro.
- **D1:** si el episodio empezara con la herramienta ya centrada, esos cuadros llevarían `done = 0` en la misma
  situación en que A, B y C llevan `done = 1`. El recolector no exige HOME3 en D1, pero sí el brazo quieto (`previous_end_still_s`).
- **Inicio cerca de HOME3 (no exactamente en HOME3):** con `home3_start_mode: near` se acepta el TCP a
  `home3_near_tol_m` (5 cm) y la orientación a `home3_near_tol_deg` (10°) de HOME3, para no atar el modelo a un
  punto de partida. **`[R]`** (en IDLE, tras guardar o descartar) entra al modo libre SIN grabar, con el mismo protocolo
  de entrada (manos fuera, comprobación del modo 2, latido y voz): llevar el brazo a mano cerca de HOME3 y pulsar `[R]`
  (suelta el brazo) o `[Espacio]` (lo suelta y empieza a grabar si el inicio es válido). Tope `reposition_max_s` (60 s);
  no se permite durante la grabación. Cada episodio guarda `start_kind` (`home3_exact`, `home3_near`, `previous_end`,
  `override`) y `start_pose` (TCP, juntas y desviación de HOME3).
- **Fondos variados entre sesiones:** mantel puesto y quitado, con y sin ArUco (Free-Drive no los necesita) y objetos
  ajenos.
- **Profundidad:** siempre grabada; el derivado se arma con `FD_WITH_DEPTH=1`.
- **Altura estimada (solo para estratificar, nunca entrada del modelo):** el armador pone `tool_height_est_m` = z final
  del TCP − mediana de la z final de los A del mismo crudo y día UTC (`height_source`), además de `episode_kind`,
  `height_class`, `tool_height_nominal_cm`, `start_kind`, `start_tcp_xyz_m` y `start_joints_rad`. Su informe resume el
  conteo por tipo y clase y la distribución de `tool_height_est_m` por clase. Un episodio sin tipo (programa v1) cuenta
  como A si no tiene `platform_cm` (o vale 0) y como B si no.
- **Cada sesión:** `fd_session.sh pull` → armado → verificador LISTO → hojas de contacto por tipo → balance por tipo,
  ajustando el programa si hace falta.

---

## h. Niveles de datos (reglas del repo, `AGENTS.md` §2.3)

| Nivel | Dónde | Regla |
|---|---|---|
| **Búfer** | Jetson: `<repo>/datasets/raw_freedrive/<ds>/` | Copia de trabajo. El usuario la limpia a mano **tras un `pull` verificado**. `fd_session.sh` nunca borra nada en la Jetson. |
| **CRUDO maestro** | PC: `datasets/raw_freedrive/<ds>/` (`episode_NNNN.npz/.json/.sha256`, `schedule.csv`) | **Nunca se altera**; solo crece (`pull` no sobrescribe y avisa de conflictos). Está en `.gitignore`: respaldarlo como los otros crudos (disco externo, verificación SHA-256). |
| **Descartes** | PC: `datasets/raw_freedrive/<ds>/discards.json` | Formato del armador: `{"episode_NNNN": {"reason": "...", "date": "AAAA-MM-DD"}}`. **Requiere el OK explícito del usuario**; no borra datos, el armador los salta. |
| **DERIVADO** | PC: `datasets/<ds>_xarm5.zarr` (+ informe, hoja de contactos, trayectorias) | Nombre fijo, sin sufijos. `make_freedrive_training_set.sh` (lo llama `fd_session.sh build`) lo rehace completo desde el crudo y lo reemplaza **solo si pasa la verificación**; se niega a reemplazarlo si un entrenamiento lo usó sin copia congelada. |
| **Congelado** | PC: `datasets/<ds>_xarm5_<AAAA-MM-DD>.zarr` | `tools/xarm5/freeze_training_set.sh <ds>_xarm5`; se entrena con la copia (solo lectura, funcional: intocable). |

Opciones del armado (`make_freedrive_training_set.sh`): `FD_ROBOT_TIME_OFFSET_S` (desfase del piloto), `FD_WITH_DEPTH=1`
(parte 2), `FD_MIN_DONE_FRAMES` (15), `FD_REFERENCE` (dataset de referencia v8) y `FD_EXTRA_ARGS`.

**Umbrales de sincronización imagen–pose (decisión del usuario, 2026-12-05):** `--image-tolerance-s 0.05` (un período de
la rejilla de 20 Hz) y `--max-camera-gap-s 0.35`. Pasarlos con `FD_EXTRA_ARGS`.
- **Por qué:** los valores por defecto del armador (20 ms y 0,20 s) excluían 30 de las 36 demos válidas del 2026-12-05.
  La cámara entregó ~26,5 Hz con huecos de 0,20–0,33 s, perdidos en la FUENTE: siguieron con el recolector corregido,
  así que no es el recolector.
- **Costo:** con 50 ms entran 35 de 36. Una imagen 50 ms desfasada equivale a 2,5–5 mm de pose a 0,05–0,1 m/s, menos
  que el error de DROID en v8 y v9 (~10 mm), y solo ocurre dentro de los huecos.

---

## i. Recuperación

| Síntoma | Acción |
|---|---|
| **El brazo sigue suelto** (modo 2) tras salir o tras cerrar el recolector | Sujetar el brazo. `fd_session.sh emergency-exit`. Si sigue en modo 2: parada de emergencia, o apagar «Manual Mode» en UFACTORY Studio. |
| El brazo **deriva solo** en modo manual / error **C37** («Abnormal Motion in Manual Mode») | La carga o el montaje no coinciden con lo configurado: rehacer la medición (masa y centro de masa), comprobar el TCP offset = 0 y que el montaje del brazo en Studio sea el real. Reiniciar el puente. No recolectar hasta pasar P3. |
| `collect` dice «ya corre un recolector» / bloqueo del dataset | Hay otro recolector (otra ventana, otro PC). Cerrarlo con `[Q]` o `down`. Si quedó huérfano: `docker exec visuomotor_orin_inference pkill -f xarm5_freedrive_recorder` (solo con el brazo FUERA del modo manual). El bloqueo es `flock`: se libera solo al morir el proceso. |
| Episodio **rechazado por control de calidad** (REVIEW) | Leer el motivo (voz y registro). `[S]` guarda igual si el motivo lo permite, `[F]` fuerza (queda `forced`), `[D]` descarta, `[N]` salta la entrada. Huecos de robot/cámara: revisar la red, la CPU de la Jetson y el cable USB de la cámara. |
| Parada `camera_lost` | La cámara dejó de publicar: revisar el cable USB, `fd_session.sh status`; relanzar con `down --stack` y `up`. |
| Parada `robot_states_lost` / `controller_error` / `mode_changed` | Revisar el estado del controlador (`status`), limpiar el error (Studio) y rehacer la demo. Con `mode_changed` el puente ya dejó el brazo en modo posición. |
| Parada `bridge_lost` | El puente cayó: **sujetar el brazo**, `emergency-exit`, relanzar el puente (`up`). |
| `up` rechaza: ya corre un puente | Un solo dueño: `lab.sh stack bridge-stop` (o `down --stack`) y repetir `up`. |
| `up` imprime el comando de compose (falta el montaje) | Levantar el contenedor con `-f docker-compose.freedrive.yml` (sección e, paso 3), con todo detenido. |
| **Disco lleno** en la Jetson | `pull` verificado y luego liberar el búfer a mano (borrar episodios ya copiados). El recolector se niega a empezar con menos de `min_free_disk_gb`. |
| `pull` informa **CONFLICTO** | Un episodio del PC tiene otro contenido que el de la Jetson: **no se sobrescribió**. Revisar a mano (¿se grabó con otro programa o dataset?); nunca copiar encima del crudo. |
| `pull` falla `sha256sum -c` | El archivo se dañó en la copia. Comprobar primero que la copia de la **Jetson** pasa `sha256sum -c`; si pasa, borrar solo ese episodio **del PC** (sus tres archivos) y repetir `pull`. Si tampoco pasa en la Jetson, no borrar nada y revisarlo a mano. |

---

## j. Pruebas sin hardware

Todo dentro del contenedor del PC (`visuomotor_ros2`), como usuario 1000:

```
# Puente contra el driver falso (escenarios A, B, C: deshabilitado, carga sin medir, latido, duración, junta, error...)
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && source /tmp/xarm_ws/install/setup.bash && source install/setup.bash && python3 tools/xarm5/freedrive/check_freedrive_bridge.py"

# De punta a punta: driver falso + puente real + cámara falsa + recolector + armado + desfase + código de tiempo
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "tools/xarm5/freedrive/check_freedrive_pipeline.sh --episodes 3"

# Lógica pura del recolector y armador (Python 3.8 compatible)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 -m pytest tests/test_freedrive_logic.py tests/test_freedrive_builder.py -q

# Episodios crudos sintéticos para probar el armado y el estimador de desfase
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/freedrive/make_synthetic_episodes.py --out /tmp/fd_raw/demonstrations_freedrive_test --n 6 --bad err,mode
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/freedrive/estimate_time_offset.py --raw /tmp/fd_raw/demonstrations_freedrive_test

# Programa de celdas (el que se usa es experiments/collection_schedules/freedrive_schedule_v1.csv)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/freedrive/make_freedrive_schedule.py --reps 4 --seed 0 --out <csv>
# Programa v2 (tipos A/B/C/D1/D2 con alcance calculado; ver «Demos a distintas alturas»)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/freedrive/make_freedrive_schedule.py --kinds "A:40,B:50,C:60,D1:35,D2:15" --out <csv>

# Scripts de sesión sin red: imprime los comandos en vez de ejecutarlos
FD_DRYRUN=1 tools/xarm5/freedrive/fd_session.sh up        # (también check, collect, pull, build, status, emergency-exit, down)
FD_ANNOUNCER_MUTE=1 tools/xarm5/freedrive/fd_announcer.sh <registro_falso.log>
```

`/tmp/fd_raw` es el `/tmp` del contenedor (no del host). La cámara falsa es `tools/xarm5/freedrive/fake_d435i_camera.py`
(la usa `check_freedrive_pipeline.sh`).

Resultados del 2026-12-02 (PC, Jazzy, driver y cámara falsos):

- `check_freedrive_bridge.py`: 41/41. `check_freedrive_pipeline.sh`: 40/40 en 3 de 3 corridas (2026-12-03, después de
  corregir dos defectos de la propia prueba, ver abajo). Pytest de Free-Drive: 26/26.
- Latido: con `kill -9` del recolector grabando, `free_drive_active` pasa a False a 1,00 s y el robot está en modo 0 a
  1,01 s. Puente muerto grabando: el recolector para con `bridge_lost` a ~2,5 s, queda en REVIEW sin guardar y, con el
  puente relanzado, `free_drive_off` devuelve el robot a modo 0.
- Desfase: el estimador dio +0,044, +0,046 y +0,044 s para un desfase real de +0,040 s (p10-p90 ≈ [+0,033, +0,073],
  3 episodios por corrida).
- Defectos de la prueba corregidos el 2026-12-03 (no del código que se prueba): (1) la cámara falsa fechaba la pose
  con la hora de llegada y la retenía sin interpolar, lo que sumaba la latencia DDS y medio período al atraso
  simulado (el estimador daba hasta +0,056 s); ahora usa el sello del driver e interpola. (2) Recién relanzado, el
  puente rechaza `free_drive_off` con «No recent robot state» hasta recibir estado (correcto: no puede confirmar el
  modo); la prueba ahora reintenta hasta 15 s, como haría el operador.
- Armado y verificación: «LISTO para entrenar (consistente con la referencia)»; el código de tiempo de cada frame
  armado coincide con el del frame crudo de su sello.
- Guardado: 1,2 s y ~31 MB por episodio de ~4 s con la cámara falsa a 320x240 (a 640x480 el DDS local del PC perdía
  frames; en la Jetson hay que medir la frecuencia real de color, pregunta abierta 8).
- `check_xarm5_bridge.py` (la prueba anterior del puente) falla a veces 5c, 26 o 27 por carreras de tiempo de la propia
  prueba, igual con el puente anterior (HEAD) que con el nuevo: no es un retroceso.

---

## k. Preguntas abiertas para el piloto

1. **Deriva con la carga medida:** ¿se cumple P3 (< 5 mm y < 1° en 10 s)? ¿Cambia con la pose (el centro de masa
   efectivo cambia con la inclinación)?
2. **Sensibilidad** (`free_drive_teach_sensitivity`): ¿qué nivel da un arrastre cómodo sin que el brazo se mueva con el
   cable o la mano apoyada?
3. **Comportamiento ante choques o empujones** en modo manual (¿el controlador reporta C37 u otro error? ¿el vigilante
   saca el modo a tiempo?).
4. **Salto al pasar de modo 2 a modo 0**: ¿se mueve el TCP al bloquearse? (P6, criterio < 2 mm.)
5. **Desfase de relojes** entre los sellos del robot y los de la cámara: valor y dispersión (P7); ¿depende del modo de
   sincronización de la D435i o del reloj del driver?
6. **Disco de la Jetson:** en la simulación, ~230 kB por frame (npz comprimido, 256 px con profundidad): una demo de
   ~20 s a 30 Hz son ~140 MB y las 192 demos del programa, ~25-40 GB (las imágenes reales pueden comprimir algo mejor).
7. **Tiempo de guardado y CPU de la Jetson:** ¿el guardado interfiere con la siguiente demo? ¿suben los huecos de datos
   durante el guardado (`executor_threads: 1` fue lo mejor medido en el PC)?
8. **Frecuencia real de color en la Jetson:** ¿30 Hz sostenidos sin pérdidas con color + profundidad alineada por USB?
9. **Manos en la vista:** ¿dónde sujetar el antebrazo para que no salgan? ¿hace falta un asa en el soporte?
10. **TCP offset del controlador = 0:** comprobarlo en Studio (y que el montaje del brazo sea el real).
11. **Nombres de servicios del driver** usados por `emergency-exit` (`/xarm/set_mode`, `/xarm/set_state`, tipo
    `xarm_msgs/srv/SetInt16`): confirmarlos con `ros2 service list` en la Jetson (P1/P2).

---


**Respondido o nuevo el 2026-12-03:**
- **Frecuencia de color:** 29,9 Hz.
- **Desfase de relojes:** sigue abierto.
- **Reloj de la Jetson:** sin internet no hay NTP y arrancó en 1970. Ponerlo en hora desde el PC antes de grabar:
  `ssh jetson@<ip> "sudo -n date -s @$(date +%s) && sudo -n hwclock -w"`. Hacerlo con cámara, puente y recolector
  APAGADOS: el salto de hora confunde los relojes de los nodos.
- **J5 sostenida en modo 2:** abierto (ver «Parámetros validados»).
- **Montaje de la cámara:** el mismo soporte de la calibración del 2026-11-24; no hace falta recalibrar.

## l. Parte 2 (profundidad), pendiente

El crudo ya guarda la **profundidad alineada al color** (`uint16` en mm, 256 px, `cv2.INTER_NEAREST`, mismo recorte que
el color) y la `K`/`D` de la cámara de color (en el JSON del episodio). `FD_WITH_DEPTH=1 fd_session.sh build` la agrega
al zarr como `depth`. El modelo desplegado (v8) **aún no usa la profundidad**: queda para la ablación con DP3 y para
decidir si vale la pena recolectar todo con profundidad (más disco y más carga de la Jetson).
