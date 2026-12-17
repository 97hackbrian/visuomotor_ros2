---
name: xarm5-real-robot-trials
description: Ensayos de la política de Diffusion Policy en el xArm5 real con la Jetson Orin, de punta a punta. Comprueba y, si hace falta, despliega la Jetson; lanza la cámara y el puente; elige el modelo (por defecto el último desplegado, o uno indicado a mano); hace un ensayo en seco y corre N intentos con run_trial_fast.sh (rápido) o run_trial.sh (normal), siempre en una sesión tmux visible con una tecla de parada suave, con vuelta a HOME3 entre intentos, métricas, gráficas y resumen con intervalos de confianza. Admite herramienta en la grilla de las demos o libre (donde sea, en la mano o movida durante la aproximación), y modo con parada por el done o modo libre (el done solo se lee y el usuario termina el intento). Pide confirmación explícita antes de cada movimiento del brazo. Usar cuando el usuario quiera probar un modelo en el robot, incluidas las pruebas libres. Argumentos clave=valor: model, trials, flow, placement, done_mode, labels, dry_run, stack, deploy, speed, te_k, n_action_steps, smoother, max_s, z_min, reset_max_s, jetson, jetson_repo, session.
---

# Skill: ensayos de la política en el xArm5 real (v0.3, 2026-12-07; probada en la Jetson)

> **Estado:** la sesión del 2026-11-30 la recorrió de punta a punta (13 intentos; v8 6/6, v7 6/7). La del 2026-12-07
> agregó la herramienta libre, el modo libre del done, la velocidad y la ventana de acciones por argumento, y la sesión
> tmux con la tecla de parada (21 intentos; registro en §9). Tras cada sesión: anotar en §9 lo que falló y cómo se arregló, corregir
> los pasos y subir la versión.
>
> **Skill hermana:** `v8-handheld-demo-collection` (tomar demostraciones). Si los ensayos muestran posiciones u
> orientaciones donde la política falla por falta de datos, las demos nuevas se graban con ella.

## 0. Argumentos

- **Formato:** `clave=valor`, en cualquier orden. Si el usuario escribe en lenguaje natural, se interpreta.
- **Lo que falta** toma el valor por defecto.
- **Antes de empezar** se le muestra al usuario la configuración completa y se espera su OK.

| Argumento | Por defecto | Valores |
|---|---|---|
| `model` | `latest` | ver la lista bajo la tabla |
| `trials` | `5` | número de intentos reales |
| `flow` | `fast` | `fast` = `run_trial_fast.sh` (servidor de política, se carga una vez); `normal` = `run_trial.sh` (respaldo, el del 2026-11-23) |
| `placement` | `grid` | `grid` = la herramienta en las celdas y orientaciones de las demos v8 (plan de §4.8); `free` = donde el usuario quiera: en la mesa, en la mano, a otra altura o movida durante la aproximación (sin plan; la etiqueta describe dónde quedó) |
| `done_mode` | `stop` | `stop` = el done (umbral × paciencia del YAML) detiene el episodio; `free` = el done no detiene: se sigue infiriendo y el done se publica y se registra (`done_cross_s`); el intento lo termina el usuario con la tecla S, el tiempo (`max_s`) o el piso |
| `labels` | plan propuesto (§4.8) | una etiqueta por intento, separadas por `;`, p. ej. `"c5 0;c3 +90;c4 -45"` o `"mesa centro;en la mano alta"` |
| `dry_run` | `yes` | `yes` = un ensayo en seco antes de los reales; `no` |
| `stack` | `auto` | `auto` = el agente lanza la cámara y el puente con `lab.sh stack`; `manual` = el usuario en dos terminales (README) |
| `deploy` | `check` | `check` = solo comprobar; `yes` = desplegar lo que falte, con confirmación |
| `speed` | `0.05` | tope lineal del puente en m/s (`max_linear_speed_m_s`; el angular, `0.8` rad/s si `speed` > 0,05). Techo duro 0,20 m/s. Recomendado `0.08` (2026-12-07) |
| `te_k` / `n_action_steps` | YAML (`0` / `3`) | ensamble temporal y periodo de replanificación de `policy_node`. `te_k` > 0 o `n_action_steps` 2 hacen el brazo MÁS lento (§9, 2026-12-07) |
| `smoother` | YAML (`1.5 0.007`) | `min_cutoff beta` del filtro One-Euro (`lab.sh smoother`); no es el cuello de botella |
| `max_s` / `z_min` | `45` (`90` con `done_mode=free`) / `0.15` | límites del vigilante: segundos de inferencia y piso de la brida (m) |
| `reset_max_s` | `5.0` | tope del RESET adaptativo (flujo rápido) |
| `jetson` | `jetson@172.16.35.107` | usuario@host de la Jetson |
| `jetson_repo` | `/home/hackbrian/visuomotor_ros2` | ruta del repo en la Jetson (sus archivos son del usuario `jetson`) |
| `session` | fecha de hoy | carpeta `experiments/xarm5_real_trials/<session>` |

Valores de `model`:
- `latest`: el desplegado en `deploy/jetson/model` (`/ros_ws/model`). Hoy es el v8, época 125.
- `v7`: `/ros_ws/model_v7`.
- Una carpeta de checkpoint del PC (p. ej. `visuomotor_core/outputs/<run>/checkpoints/epoch_N`), que se sube con
  `lab.sh model-push`.
- Una ruta dentro del contenedor.

## 1. Reglas de seguridad (no negociables)

- **Cada movimiento del brazo requiere un pedido explícito del usuario para ESA acción** (memoria
  `xarm5-no-autonomous-motion`).
  - Antes de `home` y antes de cada `trial`, preguntar con AskUserQuestion y esperar el sí. "Continúa" no basta.
  - El usuario tiene que estar en la parada de emergencia.
- Nunca armar el puente a mano ni desactivar sus protecciones (`dry_run`, caja, vigilante). Los scripts arman solo
  dentro de un intento y el vigilante desarma al terminar.
- El piso del vigilante (`z_min` 0,15 m) es obligatorio: no subirlo sin pedido.
- No probar las 6 combinaciones sin final alcanzable: 4·180, 7·+90, 7·180, 8·180, 9·−90 y 9·180.
- Probar despacio los bordes nuevos de la caja: |y| hasta 0,35 m y x hasta 0,70 m.
- El agente no ve el robot. No se declara un éxito sin el dato (`monitor.json`, gráfica, vista final) o la
  confirmación del usuario.
- **Un solo responsable del puente por sesión.** Si el usuario lo lanza en su terminal, el agente no usa
  `bridge-start`. Después de cualquier relanzamiento, comprobar que hay un solo proceso con
  `pgrep -af "xarm5_bridge.py --ros-args"`. El 2026-11-30 quedaron dos puentes y dos drivers a la vez.
- **Sin pinza instalada:** el puente va con `gripper_type:=none`. Con `stack=auto`, usar
  `BRIDGE_EXTRA_ARGS="gripper_type:=none"`. Con `xarm_gripper`, el controlador da C19 y el puente no arma.
- **Siempre en tmux con la tecla de parada** (pedido del usuario, 2026-12-07): los intentos se lanzan con
  `trial_tmux.sh run`, nunca sueltos. La tecla S pide una parada SUAVE (el vigilante desarma y el brazo queda sostenido
  donde está); la parada de emergencia física sigue mandando.
- **`done_mode=free`:** el brazo NO se detiene solo al llegar. Pasado el done, la política sigue bajando despacio (4
  de 10 intentos del 2026-12-07 terminaron 3–6 cm por debajo de donde el done se encendió). Avisar al usuario antes del
  primer intento de que lo detiene él con S; `max_s` y el piso siguen activos.

## 2. Herramientas (todas desde el PC, en la raíz del repo)

| Comando | Qué hace | ¿Mueve el brazo? |
|---|---|---|
| `tools/xarm5/real_trials/lab.sh check` | conexión, imagen con el código nuevo, modelos, sha256 y estado de la cámara, el puente y el servidor | no |
| `lab.sh stack camera-start` / `camera-stop` | cámara en la Jetson, desacoplada (log en `/tmp/vtrials/camera.log` del contenedor) | no |
| `lab.sh stack bridge-start dry` / `bridge-start real` / `bridge-stop` | driver y puente. Arranca desarmado; log en `/tmp/vtrials/bridge_<modo>.log` | no |
| `lab.sh stack status` | cámara, puente y servidor de política | no |
| `lab.sh view` | foto de la cámara ahora, en `<session>/views/` | no |
| `lab.sh model-push <checkpoint> [nombre]` | sube un checkpoint del PC al contenedor e imprime su `MODEL_DIR` | no |
| `tools/xarm5/real_trials/run_trial_fast.sh home` | vuelve a HOME3 con `go_home3` (puente desarmado y en modo real) | **sí** |
| `run_trial_fast.sh server-start` / `server-status` / `server-stop` | servidor de política del flujo rápido | no |
| `run_trial_fast.sh --dry-run` | ensayo en seco (puente en dry-run). Trae el registro a `<session>/dry_run_*` | no |
| `run_trial_fast.sh trial ["etiqueta"]` | un intento real, con número automático | **sí** |
| `QUICK=1 run_trial_fast.sh trial ["etiqueta"]` (o `trial --quick ...`; `trial_tmux.sh run` pasa `QUICK`) | intento sin chequeo previo, para que el brazo empiece cuanto antes; imprime «orden -> primera acción» | **sí** |
| `run_trial_fast.sh next` | qué número de intento toca | no |
| `run_trial_fast.sh stop` | termina SUAVEMENTE el intento en curso (otra terminal): el vigilante desarma; motivo «parada pedida por el usuario» | no |
| `tools/xarm5/real_trials/trial_tmux.sh up` | sesión tmux `xarm_trials` (arriba: el intento; abajo: `stop_key.sh`, tecla S = `run_trial_fast.sh stop`) y la abre en una terminal gráfica; idempotente | no |
| `trial_tmux.sh run "etiqueta"` | lanza UN intento (`run_trial_fast.sh trial`) en el panel de arriba; pasa `MAX_S`, `Z_MIN`, `MODEL_DIR`, `SESSION`, `JETSON`, `CONTAINER` y `RESET_MAX_S` si están definidas; rechaza si hay otro en curso | **sí** |
| `trial_tmux.sh wait [s]` | espera en silencio el fin del intento, imprime sus últimas líneas y sale con su código (124 = tiempo). Correrlo en segundo plano: una sola notificación | no |
| `trial_tmux.sh status` / `down` | estado de la sesión; cerrarla (también la terminal) | no |
| `lab.sh smoother [<min_cutoff> <beta> [d_cutoff]]` | muestra o cambia el filtro `/pose_smoother` en caliente (vuelve al YAML si se relanza el puente) | no |
| `tools/xarm5/real_trials/run_trial.sh --dry-run` / `run_trial.sh N "etiqueta"` | flujo normal (respaldo) | `N`: **sí** |

QUICK=1: sin chequeo previo; el prechequeo mínimo (imagen y HOME3 ≤ 20 mm) lo hace el vigilante ya armado; la pre-captura la hace el vigilante; run_config después.

Variables de entorno de los scripts: `JETSON`, `CONTAINER`, `SESSION`, `MAX_S`, `Z_MIN`, `MODEL_DIR`, `RESET_MAX_S` y
`JETSON_REPO`. Solo en `run_trial_fast.sh server-start` (parámetros de `policy_node`; sin ellas queda el YAML):
`TE_K` (`temporal_ensemble_k`), `N_ACTION_STEPS` (`n_action_steps`), `DONE_MODE=stop|free` (`free`: el done no detiene el
episodio) y `POLICY_EXTRA_ARGS="-p nombre:=valor ..."`. Cada intento guarda `run_config.json` con la configuración real.

En el PC tiene que estar corriendo el contenedor `visuomotor_ros2` (`docker start visuomotor_ros2`): calcula las
métricas y la gráfica de cada intento.

## 3. Flujo (resumen)

1. Argumentos y plan, y la confirmación del usuario.
2. `lab.sh check`, y despliegue si hace falta.
3. Cámara y puente, en modo real.
4. Modelo (`MODEL_DIR`).
5. `home`, con confirmación, y la vista de HOME3 comparada con la referencia.
6. Servidor de política (flujo rápido).
7. Ensayo en seco, con el puente en dry-run.
8. Sesión tmux (`trial_tmux.sh up`) y N intentos, con el puente en modo real. Por cada uno: colocar la herramienta,
   `home`, `trial_tmux.sh run` + `wait` y leer los resultados.
9. Cierre: resumen con IC, registro y actualización de esta skill.

## 4. Paso a paso

### 4.1 Argumentos y plan
- Leer `.agents/STATE.md` (§3–5) y esta skill, y resolver los argumentos (§0).
- Mostrar la configuración (modelo, intentos, flujo, ensayo en seco y plan de posiciones). Pedir el OK con
  AskUserQuestion.

### 4.2 Comprobaciones y despliegue
```bash
JETSON_REPO=<ruta> tools/xarm5/real_trials/lab.sh check
```
- **Falla la conexión:** pedir al usuario que revise la red o el host (`jetson=`).
- **Algo está desactualizado:** la imagen no tiene el código nuevo (`episode_mode`, `clamp_yaw_near`), el repo de la
  Jetson va atrás o faltan modelos.
  - Con `deploy=yes` y el OK del usuario, seguir `deploy/jetson/README.md` «Modelo v8 (época 125) y ensayos rápidos →
    Puesta en marcha».
  - Los comandos de la Jetson se corren con `ssh $JETSON "cd $JETSON_REPO && …"`.
  - **`git pull` en la Jetson falla por `ssh`**, porque GitHub rechaza la clave en sesiones no interactivas. Hay que
    llevar el código con un bundle:
    ```bash
    git bundle create /tmp/x.bundle $(ssh $JETSON "git -C $JETSON_REPO rev-parse HEAD")..main
    scp /tmp/x.bundle $JETSON:~/v8_staging/
    ssh $JETSON "cd $JETSON_REPO && git fetch ~/v8_staging/x.bundle main:refs/remotes/pc/main && git merge --ff-only refs/remotes/pc/main && git update-ref refs/remotes/origin/main HEAD"
    ```
  - **Cambiar `/ros_ws/model`** (pesos montados) con el contenedor viejo corriendo cambia el modelo al instante.
    Copiar los pesos nuevos a una carpeta aparte y moverlos a `model/` solo al cambiar.
  - **`docker compose up -d` recrea el contenedor:** corta la cámara, el puente y el servidor. Hay que relanzarlos.
  - La reconstrucción de la imagen tarda varios minutos: correrla en segundo plano y esperar el aviso.
- **Con la imagen vieja** se puede ensayar con `flow=normal`, pero sin la muñeca a ±177°: evitar las orientaciones a
  180°.

### 4.3 Cámara y puente
- `stack=auto`:
  ```bash
  tools/xarm5/real_trials/lab.sh stack camera-start
  BRIDGE_EXTRA_ARGS="gripper_type:=none" tools/xarm5/real_trials/lab.sh stack bridge-start real   # desarmado: no mueve
  tools/xarm5/real_trials/lab.sh stack status
  ```
- Con `speed` distinto de 0,05 (techo duro `max_linear_speed_limit_m_s` 0,20 m/s y `max_angular_speed_limit_rad_s` 1,5
  rad/s en el YAML; si se pasan, el puente no arranca):
  ```bash
  BRIDGE_EXTRA_ARGS="gripper_type:=none max_linear_speed_m_s:=0.08 max_angular_speed_rad_s:=0.8" tools/xarm5/real_trials/lab.sh stack bridge-start real
  ```
- Con `smoother`: `tools/xarm5/real_trials/lab.sh smoother <min_cutoff> <beta>` (con el puente corriendo; se pierde al
  relanzarlo).
- `stack=manual`: pedir al usuario las dos terminales del README («Flujo de prueba: los dos modos», paso 1) y
  comprobar con `lab.sh stack status`.
- Debe verse la cámara a ~30 imágenes/s y el puente `armed=False dry_run=False err=0`.

### 4.4 Modelo
- `latest` → `MODEL_DIR=/ros_ws/model`. Leer `deploy/jetson/model/MODEL_CARD.md` para decir cuál es.
- `v7` → `MODEL_DIR=/ros_ws/model_v7`.
- Checkpoint del PC → `tools/xarm5/real_trials/lab.sh model-push <carpeta>` y usar el `MODEL_DIR` que imprime. Se
  pierde si se recrea el contenedor.

### 4.5 HOME3 y vista
1. Preguntar: "¿Muevo el brazo a HOME3? (puente en modo real, tú en la parada de emergencia)". Con el sí:
   ```bash
   tools/xarm5/real_trials/run_trial_fast.sh home
   ```
   - Esperado: `HOME3 alcanzado: X mm`, con código 0.
   - Otros códigos: 2 bloqueado (armado, error o episodio en curso), 3 rechazado, 4 timeout, 5 dry-run.
2. Ver la vista actual con `tools/xarm5/real_trials/lab.sh view` y comparar esa imagen con
   `deploy/jetson/model/home3_reference_view.png`. Debe verse la mesa con los dos ArUco, la base amarilla abajo y,
   arriba, lo que está lejos de la base.
3. Si no coincide (cámara girada, mantel corrido, sin ArUco), detener y avisar. Con otra escena la política no
   reconoce el final: así falló el intento 14 del 2026-11-23.

### 4.6 Servidor de política (`flow=fast`)
```bash
MODEL_DIR=<…> RESET_MAX_S=<…> tools/xarm5/real_trials/run_trial_fast.sh server-start
# done_mode=free y/o ventana de acciones (sin estas variables queda el YAML):
DONE_MODE=free TE_K=<…> N_ACTION_STEPS=<…> MODEL_DIR=<…> tools/xarm5/real_trials/run_trial_fast.sh server-start
```
- `done_mode` y la ventana se fijan al arrancar el servidor: para cambiarlos, `server-stop` y `server-start` (~20 s;
  no mueve el brazo). Con `done_mode=free` el log dice «Auto-Stop OFF».
- Esperado: `Arranque: imports … | modelo … | GPU … | CUDA Graph … | total … s` y `servidor de política listo`.
- Anotar los tiempos: son la ganancia que se busca.

### 4.7 Ensayo en seco (`dry_run=yes`)
```bash
tools/xarm5/real_trials/lab.sh stack bridge-stop && tools/xarm5/real_trials/lab.sh stack bridge-start dry
tools/xarm5/real_trials/run_trial_fast.sh --dry-run        # con flow=normal: run_trial.sh --dry-run
tools/xarm5/real_trials/lab.sh stack bridge-stop && tools/xarm5/real_trials/lab.sh stack bridge-start real
```
- El brazo tiene que estar ya en HOME3: en dry-run, `home` no lo mueve.
- Leer `<session>/dry_run_*/dry_run_record.json`. Los comandos deben ir hacia delante y abajo, hacia la herramienta, y
  el done debe subir solo cerca de ella.
- Si los comandos van hacia otro lado, no pasar a los intentos reales.

### 4.8 Plan de posiciones (si no vienen `labels`)
- **`placement=free`:** no hay plan. El usuario pone (o lleva en la mano) la herramienta donde quiera. La etiqueta sale
  de la pregunta de lanzamiento (§4.9) y describe dónde quedó: «mesa centro», «mano alta izquierda», «movida durante la
  aproximación». No repetir la misma etiqueta genérica en todos: sin la etiqueta el registro no sirve para comparar.
  Avisar que fuera del alcance (x > 0,65 m, |y| > 0,30 m) el puente recorta los comandos y el done puede no llegar
  (intento 19 del 2026-12-07).
- **`placement=grid`:** proponer `trials` posiciones con la grilla de las demos v8:
  - celdas 1–9 como el teclado numérico vistas desde HOME3: 7 8 9 lejos de la base, 1 2 3 cerca, izquierda = +y;
  - orientación de las hojas: 0 de frente, +90 derecha, −90 izquierda, 180 hacia la base.
- Reglas:
  - ninguna de las 6 combinaciones sin final alcanzable;
  - el tope de J1 de `go_home3` es 1,2 rad desde el 2026-11-30: la vuelta desde las celdas laterales funciona;
  - repartir las celdas entre cerca, medio y lejos, y entre izquierda, centro y derecha;
  - incluir orientaciones giradas (±90 y 180): ahí falló el v7;
  - no repetir la misma posición dos veces seguidas.
- Mostrar el plan y dejar que el usuario lo cambie.

### 4.9 Intentos (puente en modo real, siempre en tmux)
Antes del primero: `tools/xarm5/real_trials/trial_tmux.sh up` (abre la ventana «Ensayo xArm5»). Decirle al usuario que
la tecla S del panel de abajo detiene el intento en curso (y, con `done_mode=free`, que es así como termina cada uno).

Para cada intento k = 1…`trials`:
1. `placement=grid`: decirle al usuario dónde poner la herramienta (la etiqueta del plan) y esperar que confirme.
2. Preguntar "¿Muevo a HOME3?" y, con el sí, `run_trial_fast.sh home`, que debe salir con 0.
3. Preguntar "¿Lanzo el intento k …?". Con `placement=free`, las opciones dan la etiqueta («Sí — en la mesa», «Sí — en
   la mano / la moveré», «Todavía no»; el usuario puede escribir otra en «Other»). Con el sí, un pitido
   (`printf '\a'`) y:
   ```bash
   MAX_S=… Z_MIN=… MODEL_DIR=… tools/xarm5/real_trials/trial_tmux.sh run "<etiqueta>"
   tools/xarm5/real_trials/trial_tmux.sh wait $((MAX_S + 180))     # en segundo plano: una sola notificación
   ```
   - `flow=normal`: `TRIAL_CMD="tools/xarm5/real_trials/run_trial.sh $N"` delante de `trial_tmux.sh run`, con
     `N=$(tools/xarm5/real_trials/run_trial_fast.sh next | grep -o '[0-9]*' | head -1)`.
4. Leer los resultados (§5) y contárselos al usuario en 2–3 líneas:
   - `done_mode=stop`: si llegó y paró solo, paró antes o no paró (por el piso o por tiempo);
   - `done_mode=free`: si el done cruzó umbral × paciencia (`done_cross_s`) y dónde estaba el TCP; cómo evolucionó el
     done por tramos (se apaga si la cámara queda demasiado cerca);
   - la distancia, la altura final y el tiempo hasta la primera acción.
5. Si el chequeo previo aborta, leer qué falló y corregirlo antes de repetir; el número no se gasta. Suele ser HOME3,
   la cámara o el servidor que no está en IDLE.

### 4.10 Cierre
```bash
tools/xarm5/real_trials/trial_tmux.sh down                  # cierra la ventana de los intentos
tools/xarm5/real_trials/run_trial_fast.sh server-stop       # flow=fast
tools/xarm5/real_trials/lab.sh stack bridge-stop            # si el usuario termina la sesión
tools/xarm5/real_trials/lab.sh stack camera-stop
```
- Resumen (§6) en `experiments/xarm5_real_trials/<session>/summary.md`, que actualiza `real_trial_metrics.py`, más el
  análisis propio.
- Registro: skill `update-knowledge` paso 0 (`.agents/STATE.md`), conocimiento 16 §7 y la §9 de esta skill.
- Commit y push a `main`, sin atribución.

## 5. Qué leer en cada intento (`experiments/xarm5_real_trials/<session>/trial_NNN/`)

| Archivo | Para qué |
|---|---|
| `monitor.json` | `reason` (auto-stop, piso, tiempo o error), `autostop_s`, `inference_s`, `z_min`, `displacement_mm`, `path_mm`, `speed_p95_mm_s`, `done_max`, `warnings` |
| `policy.log` | `RESET finalizado (… motivo …)`, `Primera acción del episodio N a X s`, `Auto-Stop Neuronal Activado` y errores |
| `control.png` | comando frente al TCP medido, velocidad, done frente al umbral y vista desde arriba (leer la imagen) |
| `pre.png` / `final.png` | escena al empezar y vista final, para comparar con la vista final de las demos |
| `trials.csv`, `summary.md` (de la sesión) | tabla acumulada |

**`real_trial_metrics.py` da falsos negativos en la vista final** (intentos 8 y 9 del 2026-11-30: z ≈ 1,9 o escala
1,2 con la herramienta bien centrada). Antes de contar un fallo, mirar `final.png`.

**Éxito con `done_mode=stop`** (protocolo del README, el mismo del 2026-11-23): desde HOME3, el brazo se detiene solo
(auto-stop) a ≤ 5 cm del punto de aproximación, sin intervención y sin rechazos del puente. Aparte se registra si
terminó con la vista de las demos (encuadre y distancia). Con la tecla S en este modo, el intento no cuenta como éxito.

**Con `done_mode=free`** no hay auto-stop: se registra si el done cruzó umbral × paciencia (`done_cross_s`,
`done_reached`) con la cámara sobre la herramienta, y el juicio del usuario. `real_trial_metrics.py` los cuenta aparte
de los de parada automática.

**Con `placement=free`** la altura frente a las demos vecinas y la vista final de referencia no aplican (la herramienta
no está donde estaban las demos): vale el juicio del usuario con `final.png` (`--set-user`).

## 6. Resumen de la sesión
- **Tasa de éxito** con IC de Wilson al 95 %, nunca solo el mejor caso. Con pocos intentos el IC es ancho.
- **Por categoría** de la etiqueta: orientación (0/±45, ±90, 180) y zona (cerca, medio, lejos); con
  `placement=free`, mesa / en la mano / movida.
- **Por configuración** (`run_config.json`): `done_mode`, `speed`, `te_k`, `n_action_steps` y filtro. No mezclar en una
  misma tasa intentos de modo libre y de parada.
- **Tiempos:** arranque del servidor (una vez) y primera acción de cada intento, frente al flujo normal si se usó.
- **Fallos con su causa:** vista, no reconoce el final, alcance o rechazos del puente.
- **Comparación con el v7** en la misma sesión, si se probó (`model=v7`).

## 7. Si algo falla

| Síntoma | Causa probable | Acción |
|---|---|---|
| `lab.sh check`: falla el ssh | red o host | revisar la red; `jetson=` |
| la imagen no tiene `episode_mode` | no se reconstruyó | §4.2, o `flow=normal` |
| `server-start` no queda listo | modelo, CUDA o `install` viejo | leer el final del log que imprime; `flow=normal` |
| `home` sale con 2 | puente armado, error o episodio en curso | desarmar, `server-stop` o revisar `err` |
| `home` sale con 5 | puente en dry-run | `bridge-stop` y `bridge-start real` |
| `home` sale con 3: `J1 would have to move X rad (> …)` | la base terminó más girada que el tope de `go_home3` (1,2 rad desde el 2026-11-30; era 0,5) | el usuario acerca el brazo al centro (RViz2 o xArm Studio) y se repite `home`. El tope se lee del YAML del repo de la Jetson: un cambio requiere relanzar el puente |
| armar falla: `C19` / `Could not configure the xArm gripper` | el YAML pide `xarm_gripper` y no hay pinza | relanzar el puente con `gripper_type:=none` |
| tras la parada de emergencia: `err=2`, `state=4` | C2: paro de emergencia | soltar la parada, borrar el error en xArm Studio (*Clear Error*), llevar a HOME3 (a mano o `home`) y relanzar el puente si hace falta. El servidor de política queda en IDLE y sirve igual |
| dos procesos `xarm5_bridge.py` | el agente y el usuario lanzaron puentes | detener el del agente por PID (`kill -INT` al `ros2 launch`) antes de mover nada |
| `ros2 param get` / `node list`: `empty node name returned by the RMW layer` | daemon de la CLI viejo | `ros2 daemon stop` y repetir |
| `lab.sh` o `run_trial*.sh`: «sin conexión» con la Jetson sí accesible | `scp` de una carpeta (p. ej. `__pycache__`) | arreglado en `388c8d6`: se copian solo `*.py` y `*.sh` |
| chequeo previo: falla "servidor en IDLE" | el episodio no se detuvo | `run_trial_fast.sh server-status`; si sigue, `server-stop` y `server-start` |
| chequeo previo: falla HOME3 | brazo fuera de HOME3 | `home` |
| chequeo previo: falla la cámara | cámara caída | `lab.sh stack camera-stop` y `camera-start` |
| el RESET siempre termina por "tiempo máximo" | el HOME de la política no coincide con el HOME3 medido | ver el error en mm y grados en el log; es inofensivo (5 s) |
| no reconoce el final y sigue bajando | límite del modelo | el vigilante lo para a z = 0,15 m; anotar la posición |
| `trial_tmux.sh run`: «hay un intento en curso» sin intento | marcador `.running` que quedó de un intento cortado | `trial_tmux.sh down` y `up` |
| `trial_tmux.sh run`: «el panel de arriba está ocupado» | un comando sigue en el panel | mirar la ventana; Ctrl-C en ese panel solo si no hay intento |
| la tecla S no hace nada | panel de parada caído o sin conexión con la Jetson | `trial_tmux.sh up` (lo relanza) o, desde otra terminal, `run_trial_fast.sh stop`; la parada de emergencia manda |
| `done_mode=free` y el done nunca cruza | herramienta fuera del alcance (el puente recorta: `clamped` en `warnings`) o vista distinta a las demos | anotar la posición; probar más cerca |
| cualquier cosa rara del flujo rápido | — | `server-stop` y seguir con `flow=normal` |

## 8. Referencias
- `deploy/jetson/README.md`, sección «Modelo v8 (época 125) y ensayos rápidos»: despliegue, flujos y vuelta atrás.
- `.agents/knowledge/16_xarm5_real_hardware_bringup.md` §7: flujo rápido y `home`.
- `.agents/knowledge/20_v8_training.md` §6–9: el modelo v8.
- `experiments/xarm5_real_trials/2026-11-23/summary.md`: la sesión anterior, con el v7.
- `experiments/v8_policy_results/README.md`: lo que se espera del v8 según el análisis offline.
- Skill `v8-handheld-demo-collection`: demos nuevas.

## 9. Bitácora (actualizar tras cada sesión)
- **Datos de la instalación:** `jetson_repo` = `/home/hackbrian/visuomotor_ros2`. La imagen se reconstruyó el
  2026-11-30 (colcon 40 s); el respaldo es `visuomotor_jetson:realsense-2026-11-23`. No hay pinza instalada.
- **2026-11-29, v0.1:** escrita sin probar. Pendiente de la primera sesión (2026-11-30).
- **2026-11-29, revisión final (sin robot):**
  - todo lo que corre en la Jetson compila con Python 3.8.10 real, y en Humble `ros2 topic echo --once` lee el
    estado del servidor;
  - `go_home3` rechaza la vuelta si J1 debe girar > 0,5 rad (`max_home_joint_delta_rad[0]`, puesto el 18/11 contra
    los giros de 2π). En las demos v8, el 41 % termina por encima: celdas laterales, hasta 0,90 rad. Propuesto
    1,2 rad; pendiente del OK del usuario.
- **2026-11-30, primera sesión (v0.2):** 13 intentos. v7 en flujo normal con la imagen vieja (2/2). Despliegue del v8
  con bundle y reconstrucción. v8 en flujo normal (3/3) y rápido (3/3), y v7 en flujo rápido (4/5; falló c7, con
  parada de emergencia).
  - Tiempos: de la orden a la primera acción, 32–34 s en el flujo rápido frente a 52–56 s en el normal. Del inicio
    del episodio a la primera acción, 0,64–0,73 s. El reinicio entre episodios funciona (3 y 5 seguidos).
  - Arreglos: pinza (`gripper_type:=none`), tope de J1 a 1,2 rad, `scp` solo de `*.py`/`*.sh`, bundle para `git`,
    un solo puente por sesión y `ros2 daemon stop`.
  - Por mejorar: ~24 s de chequeo previo y copia de scripts, y ~7 s para armar y arrancar el vigilante. Además,
    `bridge-start` no detecta un puente que el usuario lanza después, y la vista final da falsos negativos.
  - Registro: `experiments/xarm5_real_trials/2026-11-30/NOTES.md`.
- **2026-12-07, segunda sesión:** T1 e35 y T3 e35 (dataset v8 + v9 + Free-Drive), 8 intentos en modo libre: 8/8 paradas
  automáticas sobre la herramienta, a su altura. Despliegue por bundle (`85360f7` → `cdd255c`), imagen en 73 s y
  modelos con `lab.sh model-push`.
  - Lecciones:
    - `lab.sh` y `run_trial_fast.sh` guardan en `$SESSION`: con `SESSION=<fecha>` relativa quedan en la raíz del
      repo. Hay que omitirla o darla completa (`experiments/xarm5_real_trials/<fecha>`).
    - Recrear el contenedor corta el puente que lanzó el usuario. Hay que preguntar quién lo relanza y usar los
      mismos archivos compose: hoy, `+ docker-compose.freedrive.yml`.
    - `pgrep -af` dentro de `bash -c` se cuenta a sí mismo. Para contar puentes, usar `ps -eo args | grep '[x]arm5_bridge.py --ros'`.
    - La referencia de la vista final de `real_trial_metrics.py` es v7: no sirve como criterio para los modelos nuevos.
      Pasar `--model` y el juicio con `--set-user`.
  - Pedido del usuario para después: más reactividad (suavizador y ventana de acciones) y un modo que no se detiene
    con el done. Registro: `experiments/xarm5_real_trials/2026-12-07/NOTES.md`.
- **2026-12-07, tarde (v0.3):** T3 e35, 13 intentos más (9–21) con `run_config.json` por intento.
  - Reactividad (9–11, parada por el done): `te_k` 0,1 + `n_action_steps` 2 fue MÁS lento (parada a 40,5 s a 5 cm/s y
    34,8 s a 8 cm/s; p95 45 y 37 mm/s): reduce el adelanto del comando (~2 mm). Con la política original (`te_k` 0,
    `n` 3) a 8 cm/s: 28,1 s y p95 75 mm/s; el usuario lo notó más reactivo. La política imita el ritmo de las demos
    (mediana 42 mm/s en movimiento): el puente a 8 cm/s ya no limita y el filtro no es el cuello de botella.
  - Modo libre (12–21, `done_mode=free`, 8 cm/s): 10 intentos, todos terminados con la tecla S (36–78 s; el piso nunca
    actuó, z mínima 0,22 m). El done cruzó 0,60 × 5 en 9/10 (mediana 23,7 s); en el 19 (herramienta al fondo de la
    mesa, x = 0,69 m, 8 recortes del puente) no pasó de 0,006. Lejos de la herramienta el done queda en 0; pasada la
    distancia de las demos, la política sigue bajando y el done se apaga.
  - Lecciones: los intentos se lanzan siempre en tmux con la tecla S (hoy `trial_tmux.sh` + `stop_key.sh`); en
    `placement=free` la etiqueta debe decir dónde quedó la herramienta (hoy quedó la misma en los 10); la métrica
    contaba los intentos de modo libre como fracasos y mostraba el modelo «?» (corregido en `real_trial_metrics.py`).
- **2026-12-07, segunda tanda en modo libre (intentos 22–42, 14:46–15:55):** la skill v0.3 se usó de punta a punta
  con `placement=free` y `done_mode=free`, con `trial_tmux.sh` en todos los intentos. T3 18/26 y T1 1/5 en el cruce
  del done.
  - Lecciones:
    - al encender, el usuario puede lanzar su propio puente (5 cm/s, `free_drive_enabled`): preguntar antes de
      detenerlo y relanzarlo a la velocidad pedida;
    - los modelos de `/tmp/vtrials/models` se pierden al apagar la Jetson: comprobar con sha256 y volver a subirlos;
    - si el usuario dice «ya está en HOME3», no mover: el chequeo previo del intento lo confirma o aborta sin moverse;
    - mirar `pre.png` antes de anotar la etiqueta (en 23 y 24 la etiqueta «mesa» era falsa);
    - con distractores naranjas, la política se confunde (34–35): anotarlo como límite del modelo, no del protocolo.

