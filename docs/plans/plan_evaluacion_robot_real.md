# Plan de evaluación en el xArm5 real de todos los modelos entrenados (2026-12-12)

> **Estado al escribirlo:** robot y Jetson apagados. T2 y T7 sin entrenar. T4, T5 y T6 solo están en los `.tar` del
> disco WD. Ningún modelo T se ha evaluado formalmente en el robot. T1 y T3 e35 tuvieron ensayos exploratorios el
> 2026-12-07, que no entran en este análisis.
>
> **Pre-registro:** este documento se sube a `main` antes de la primera sesión. Los criterios de éxito, las condiciones,
> las comparaciones y las reglas de exclusión no cambian después sin anotar el cambio y su motivo en el §12.

## 1. Objetivo y preguntas

Medir en el robot real la tasa de éxito, la precisión de la parada y la repetibilidad de todos los modelos, con un
protocolo único, pareado y pre-registrado, para el paper.

| Pregunta | Comparación pre-registrada | Qué cambia entre los modelos |
|---|---|---|
| P1. ¿Generalizan los datos v9 + Free-Drive a otras alturas? | T4 vs e125 | datos (los dos con estado completo) |
| P2. ¿Ayuda quitar el estado (R1) o su z (R2)? | T1 vs T4; T3 vs T4 | condicionamiento por estado |
| P3. ¿Ayuda la profundidad como entrada (5b)? | T5 vs T1; T6 vs T3 | nube de puntos de entrada |
| P4. ¿Ayuda la geometría auxiliar (5a)? | T2 vs T1; T7 vs T4 | decodificador geométrico solo en entrenamiento |
| P5. ¿Es repetible? | mismas configuraciones en dos días y 5 repeticiones seguidas | — |

v7 es la referencia histórica y solo se evalúa con la herramienta sobre la mesa base.

## 2. Modelos

| ID | Configuración | Datos de entrenamiento | Época | Dónde está | Estado |
|---|---|---|---|---|---|
| v7 | estado completo | v7_xarm5_v2 (76 demos) | 200 | `deploy/jetson/model_v7` → Jetson `/ros_ws/model_v7` | robot: 9/14 (2026-11-23), 6/7 (2026-11-30) |
| e125 | estado completo | v8 (230 demos, `_2026-11-27`) | 125 | `deploy/jetson/model` → Jetson `/ros_ws/model` | robot: 6/6 (2026-11-30); no paró con la herramienta elevada (2026-12-07) |
| T1 | R1, sin estado | v8+v9+FD `_2026-12-06` | 35 | `visuomotor_core/outputs/train_real_v8v9fd_R1_relative_ee_e150/checkpoints/epoch_35` | exploratorio 2026-12-07 |
| T3 | R2, z con dropout | `_2026-12-06b` | 35 (de 180) | `visuomotor_core/outputs/train_real_v8v9fd_R2_relative_ee_e180/checkpoints/epoch_35` | exploratorio 2026-12-07 |
| T4 | R0, estado completo | `_2026-12-06b` | 40 | WD `train_dec_v1/runs/train_real_v8v9fd_R0_relative_ee_e150.tar` | sin robot |
| T5 | R1 + 5b | `_2026-12-06b` | 40 | WD `.../train_real_v8v9fd_R1_5b_relative_ee_e150.tar` | sin robot; latencia en la Jetson sin medir |
| T6 | R2 + 5b | `_2026-12-06b` | 40 | WD `.../train_real_v8v9fd_R2_5b_relative_ee_e150.tar` | sin robot; latencia en la Jetson sin medir |
| T2 | R1 + 5a | `_2026-12-06b` + `_geom` | por elegir | sin entrenar (escritorio) | — |
| T7 | R0 + 5a | `_2026-12-06b` + `_geom` | por elegir | sin entrenar (escritorio) | — |

- T1 se entrenó con `_2026-12-06` (v9 sin la corrección de +0,104 m). Como no recibe el estado y sus acciones son
  relativas al efector, la corrección no le cambia nada.
- T3 usó un programa de 180 épocas y los demás 150. Es una diferencia menor en la tasa de aprendizaje de la época 35.
- El código de la Jetson (`951c115`) ya trae 5a y 5b, y `policy_node` arma la nube desde la profundidad alineada. El
  código de los modelos no cambió desde entonces, así que no hay que reconstruir la imagen.

## 3. Lo que dice la evaluación offline (revisión del 2026-12-12)

Las 48 demos de prueba (`_2026-12-06_val_episodes.json`: 23 v8, 20 v9 y 5 FD), con la ruta de la Jetson
(auto-stop 0,60 × 5), 3 semillas:

| Modelo | Fallas (sin parar + prematuras > 1 s) | Éxito por distancia (para a ≤ 50 mm de la meta) |
|---|---|---|
| T1 e35 | 9,7 [9–11] | 44–45 / 48 |
| T3 e35 | 10,3 [9–12] | 43–44 / 48 |
| T4 e40 | 10,7 | por calcular (trazas en el escritorio) |
| T6 e40 | 12,0 | por calcular |
| T5 e40 | 12,7 | por calcular |
| e125 | 18 (1 semilla) | 36 / 48 |

- **Mismo auto-stop para todos (0,60 × 5).** Calibrar el umbral con 48 demos es inestable: con validación dejando una
  demo fuera, T1 baja de 9,7 a 9,3 fallas, pero T3 sube de 10,3 a 13,3 y T4 de 10,7 a 11,3. El 0,70 × 10 de T6
  (10,3) no es una mejora robusta: en v8 sube las demos sin parar de 3/3/5 a 6/4/5. Además, la paciencia 10 agrega
  0,25 s frente a 5, no 0,5 s.
- **La "prematura" offline no es un fallo en el robot.** De las 7–9 paradas prematuras de T1 y T3, 6–7 terminan a
  ≤ 50 mm del final de la demo. Por eso el éxito en el robot se define por distancia (§4.5).
- **Orden esperado:** T1, T3, T4 y T6 quedan cerca (9,7–12,0 fallas), T5 es el peor de los T y e125 queda claramente
  atrás: no para en 10 de las 48 demos, 7 de ellas v9. Entre los T, diferencias de 1–2 demos están dentro del ruido
  entre semillas.
- **Faltan datos en dos zonas:** no hay demos con la herramienta a 4–8 cm, ni sobre plataformas (el tipo B de
  Free-Drive no se grabó). Una caja bajo la herramienta es un contexto visual nuevo para todos los modelos.

## 4. Diseño

### 4.1 Condiciones de altura

| Condición | Superficie bajo la herramienta | Herramienta sobre la mesa base | Demos en esa franja | Papel | `Z_MIN` |
|---|---|---|---|---|---|
| H0 | mesa base | ~2 cm | 239 (< 4 cm) | en distribución | 0,15 m |
| Hg | caja de 6 cm sobre la mesa base | ~8 cm | 0 (4–8 cm) | hueco sin datos | 0,21 m |
| H1 | mesa elevada (+0,104 m, montaje de v9) | ~12 cm | 75 (8–16 cm) | en distribución (v9) | 0,254 m |
| H2 | mesa elevada + soporte de ~10 cm | ~22 cm | 30 (16–30 cm) | pocas demos | 0,15 + 0,104 + soporte |
| H3 | mesa elevada + soporte de ~23 cm | ~35 cm | 120 (30–50 cm) | en distribución (v9), alcance limitado | 0,15 + 0,104 + soporte |

- `Z_MIN` es el piso del vigilante de hoy, subido con la altura de la superficie. Deja el mismo margen que en la mesa
  base: unos 15 cm bajo el final de las demos.
- Las alturas de los soportes se miden con cinta (±2 mm) y quedan anotadas en cada sesión.

### 4.2 Configuraciones (celda · orientación de las hojas)

| Condición | Configuraciones | N.º |
|---|---|---|
| H0 y H1 | c5·0, c8·0, c2·+90, c4·−90, c6·+90, c2·180 | 6 cada una |
| Hg y H2 | c5·0, c8·0, c2·+90 | 3 cada una |
| H3 | c5·0, c2·+90, c3·0 (celdas cercanas: a 35 cm no se alcanzan las lejanas) | 3 |

- 21 configuraciones por ronda. H0 y H1 usan las mismas para comparar alturas con la posición fija.
- Ninguna es de las 6 sin final alcanzable (4·180, 7·+90, 7·180, 8·180, 9·−90, 9·180).
- El modelo de alcance del puente (`make_reach_feasibility`, cámara inclinada ≤ 15°) las acepta todas a su altura.
  Igual se comprueban en el piloto con el puente en dry-run antes del primer intento real de cada altura.
- En H3, la herramienta no debe quedar a más de 35 cm de la mesa base (soporte ≤ 23 cm): a 38 cm, c5·0 y c3·0 ya no se
  alcanzan.

### 4.3 Bloques, orden y rondas

- **Bloque = una configuración.** La herramienta se coloca una vez y pasan todos los modelos, en orden aleatorio (una
  permutación por bloque, generada antes con semilla fija). Dentro del bloque nadie toca la herramienta. La medición
  previa de cada intento (§6.2, SW3) comprueba que no se movió: si se movió más de 1 cm, se recoloca y se anota.
- v7 solo entra en los bloques de H0.
- **Dos rondas en días distintos:** las mismas 21 configuraciones, con un orden nuevo.
- **Bloque de repetibilidad R:** H0 c5·0 y H1 c5·0, 5 intentos seguidos por modelo. Entran e125 y los 2 T con más
  éxitos en la ronda 1 (regla fijada ahora).
- Los intentos del piloto no entran en el análisis.

### 4.4 Parámetros fijos, iguales para todos los modelos

- `deploy/jetson/config/jetson_policy_params.yaml`: 5 pasos DDIM, `n_action_steps` 3, `te_k` 0 y CUDA Graph.
  Auto-stop 0,60 × 5, sin calibrar por modelo.
- Puente: 0,08 m/s, 0,8 rad/s y `gripper_type:=none`.
- Cámara: `d435i_camera.launch.py` con `align_depth:=true` para TODOS los modelos. Así la carga de la CPU es la misma, y
  5b la necesita.
- `MAX_S` = 60 s. `Z_MIN` según la condición. Flujo rápido y `trial_tmux.sh` con la tecla S.
- Cada intento parte de HOME3 (`home`).
- Escena: las mismas tijeras, mantel, ArUco y posición de la Husky que en las demos; sin otros objetos sobre la mesa.
  Luz del laboratorio sin sol directo; se anota la hora.

### 4.5 Éxito (pre-registrado)

Un intento es un **éxito** si cumple las tres condiciones:

1. **Parada automática:** el done llega a 0,60 en 5 inferencias seguidas antes de 60 s. No cuenta si actuó el piso, si el
   usuario usó la tecla S o la parada de emergencia, o si un rechazo del puente cortó el intento.
2. **Puntería ≤ 5 cm:** se mide en el plano de la herramienta, entre su centro y el punto donde el eje óptico corta
   ese plano. Es la herramienta centrada en la vista, como en las demos.
3. **Altura:** el TCP queda entre 0,15 y 0,38 m sobre la superficie de la herramienta. En las 48 demos de prueba está
   entre 0,20 y 0,33 m (v8 0,28–0,33, v9 0,25–0,30, FD 0,20–0,26); se agregan 5 cm de margen a cada lado.

Medición:
- Las condiciones 2 y 3 se calculan solas (SW3).
- Si a un intento le falta esa medición, la condición 2 la decide un evaluador ciego al modelo. Usa `final.png` con el
  círculo de 5 cm dibujado.
- En los intentos que tienen las dos, se informa la concordancia.
- Por continuidad, también se informa la "parada sobre la herramienta" de los ensayos del 2026-11-23 y del 2026-12-07.

### 4.6 Métricas secundarias

- **Precisión de la parada:**
  - error de puntería (mm);
  - altura sobre la herramienta (m);
  - tiempo hasta la parada (s).
- **Trayectoria:**
  - largo (mm) y eficiencia (recta / recorrido);
  - velocidad p95.
- **Señal de término:**
  - momento en que el done cruza 0,60;
  - done máximo.
- **Sistema:**
  - latencia de inferencia (mediana y p95, del log);
  - tiempo hasta la primera acción;
  - rechazos y recortes del puente;
  - eventos de seguridad (piso, S, parada de emergencia).

### 4.7 Intentos inválidos

**Inválido.** Se repite al final del bloque, una sola vez, con el mismo modelo. Si vuelve a fallar por algo externo,
queda como dato faltante. Son causas externas a la política:
- caída de la cámara;
- error del puente o del driver que no provocó el comando de la política;
- herramienta movida por una persona;
- modelo equivocado (sha256 distinto);
- red;
- tecla S apretada por error.

**Fallo (cuenta en el análisis):**
- sin parada en 60 s;
- piso del vigilante;
- S o parada de emergencia por seguridad;
- rechazo del puente por un objetivo comandado;
- parada fuera de la ventana de éxito;
- contacto con la herramienta o el soporte.

Todo intento inválido se registra con su causa.

### 4.8 Tamaño de muestra y análisis

- **Por modelo:** 21 intentos por ronda y 42 en total (v7: 6 y 12). El IC de Wilson al 95 % tiene una semiamplitud de
  hasta ±0,20 con una ronda y de ±0,15 con dos.
- **Comparaciones pre-registradas (§1, 7 contrastes):** McNemar exacto sobre los 42 pares, con corrección de Holm.
  - Detecta diferencias de unos 25–30 puntos, como la que se espera entre e125 y los T con la herramienta elevada.
  - Diferencias de 5–10 puntos entre los T no se podrán separar. Se informan con su IC, sin ordenar los modelos por ellas.
- **Secundario:**
  - tasas por modelo y condición, con Wilson;
  - como sensibilidad, una logística mixta: éxito ~ modelo + condición + modelo × (mesa base / elevada) + (1 | configuración).
- **Repetibilidad:**
  - concordancia entre rondas por modelo (% y κ de Cohen);
  - diferencia del punto de parada entre rondas, en los pares con éxito en ambas (mediana y p90);
  - en el bloque R, la desviación estándar del punto de parada (mm) y k/5.
- **Offline frente a robot:** cuánto se parecen, por modelo, el éxito por distancia offline y el éxito en el robot.

## 5. Seguridad

- **Rige la memoria `xarm5-no-autonomous-motion`:** cada movimiento del brazo lo dispara el usuario. Con el
  ejecutor de la campaña (SW2), cada `home` y cada intento arranca solo con una tecla del usuario.
- **Piso por condición (§4.1).** En H2 y H3 el brazo trabaja alto: primero dry-run de esas configuraciones y después
  intentos reales a 8 cm/s.
- **Soportes y mesa:**
  - soportes estables, más anchos que la herramienta, antideslizantes y mate;
  - ni naranjas ni amarillos: el 2026-12-07 una caja naranja confundió a T3;
  - la mesa elevada, firme.
- **El usuario** está siempre en la parada de emergencia y con la tecla S.
- **Fuera de la campaña:** ensayos con la herramienta en la mano. Si se hacen (§8, fase G), van al final, a 5 cm/s.

## 6. Preparación sin robot

### 6.1 Modelos

| Paso | Qué | Cuándo | Tiempo |
|---|---|---|---|
| M1 | T2 y T7: entrenamiento y elección de época en el escritorio (prompt aparte) | ya | ~1,5 días |
| M2 | Del WD al PC: T4, T5 y T6 e40 (paquetes de despliegue o extracción de `checkpoints/epoch_40` + `training_meta.json` desde los `.tar`), y T2 y T7. `sha256sum -c` | con el WD a mano | 30 min |
| M3 | Lazo cerrado simulado en el PC para T2, T4, T5, T6 y T7 (`check_policy_closed_loop_sim.py`; el escritorio no tiene ROS). Criterio: 0 rechazos y el done sube al final | tras M2 | 1–2 h |
| M4 | Subir T1–T7 a la Jetson con `lab.sh model-push`. Quedan en `/tmp/vtrials/models/` mientras no se recree el contenedor; cada sesión se comprueba su sha256 | piloto | 20 min |
| M5 | Latencia en la Jetson de T2, T5, T6 y T7 con `deploy/jetson/scripts/benchmark_jetson.py --steps 5` (5b incluye armar la nube). Presupuesto: p95 < 150 ms (3 acciones a 20 Hz) | piloto | 20 min |

### 6.2 Software (implementa `programador`, revisa el agente principal)

| ID | Qué | Tiempo |
|---|---|---|
| SW1 | `make_eval_schedule.py`: CSV de la campaña (bloque, ronda, condición, celda, orientación, altura del soporte, `Z_MIN`, orden de modelos con semilla, etiqueta) | 2 h |
| SW2 | Ejecutor de la campaña sobre `run_trial_fast.sh` y `trial_tmux.sh`. Muestra el paso siguiente; `home` y cada intento arrancan con una tecla del usuario. Cambia el servidor al cambiar de modelo. Escribe en `run_config.json` el modelo, el sha256, el bloque, la ronda y el orden. Reencola los inválidos al final del bloque | 0,5–1 día |
| SW3 | Ubicación de la herramienta y puntería. Antes de cada intento, en HOME3, guarda la profundidad alineada, `camera_info` y el TCP. Detecta la herramienta (mangos naranjas, o un clic si falla) y la lleva a `link_base` con la extrínseca medida. A la parada calcula la puntería, la altura y el éxito. Se valida sin robot con los últimos cuadros de las demos Free-Drive (encoders + profundidad) | 1 día |
| SW4 | `real_trial_metrics.py` con las demos v8v9fd como referencia de la vista final (con la de v7 dio falsos negativos) y los campos nuevos. `analyze_eval_campaign.py`: Wilson, McNemar con Holm, κ, desviación estándar, logística mixta y figuras | 1 día |
| SW5 | Guía de colocación: la vista de HOME3 en vivo con la celda dibujada a la altura del soporte. Agrega vistas de referencia de HOME3 para la mesa base y la elevada | 3 h |
| SW6 | Evaluación ciega de vistas finales: mezcladas, sin el nombre del modelo, con el círculo de 5 cm | 2 h |

Sin SW2 la campaña se puede correr a mano con `run_trial_fast.sh` y `trial_tmux.sh`, pero cada intento tarda más.
Sin SW3, la condición 2 la decide siempre el evaluador ciego.

### 6.3 Preparación física (usuario)

| ID | Qué |
|---|---|
| HW1 | Mesa elevada con el montaje de v9 y Free-Drive (+0,104 m medidos), firme, con el mismo mantel y los ArUco |
| HW2 | Soportes: caja de 6 cm (Hg) para la mesa base; ~10 cm (H2) y ~23 cm (H3) para la elevada, idealmente los objetos de v9. Medir su altura y fotografiarlos |
| HW3 | Las mismas tijeras de las demos; nada más sobre la mesa |
| HW4 | La Husky en la posición de las demos: la vista de HOME3 tiene que coincidir con la referencia |
| HW5 | Luz del laboratorio, sin sol directo |
| HW6 | Hora de la Jetson al empezar cada sesión: sin internet arranca en 1970, como en los intentos 9–21 del 2026-12-07 |
| HW7 | Probar la parada de emergencia y la tecla S al empezar cada sesión |

## 7. Procedimiento de cada sesión

1. Encender el robot y la Jetson, ponerle la hora y probar la parada de emergencia.
2. En el PC: `docker start visuomotor_ros2` y `JETSON_REPO=/home/hackbrian/visuomotor_ros2 tools/xarm5/real_trials/lab.sh check`
   (modelos y sha256).
3. Levantar la cámara y el puente:
   ```bash
   tools/xarm5/real_trials/lab.sh stack camera-start
   BRIDGE_EXTRA_ARGS="gripper_type:=none max_linear_speed_m_s:=0.08 max_angular_speed_rad_s:=0.8" tools/xarm5/real_trials/lab.sh stack bridge-start real
   tools/xarm5/real_trials/lab.sh stack status
   ```
4. `home`, con el OK del usuario. Comparar `lab.sh view` con la referencia de la mesa del día (base o elevada).
5. Abrir los bloques del día (CSV de SW1), `trial_tmux.sh up` y el ejecutor (SW2).
6. Por cada bloque:
   - colocar la herramienta con la guía (SW5);
   - los modelos en el orden del CSV: cambio de servidor, `home` e intento;
   - tras cada intento, revisar 2–3 líneas: parada, puntería y altura;
   - un intento inválido vuelve a la cola.
7. Al cerrar: `server-stop`, `bridge-stop` y `camera-stop`; métricas y resumen de la sesión. Commit de la sesión si el
   usuario lo pide.

## 8. Cronograma

Tiempos medidos el 2026-12-07: entre intentos pasan 1,6–4 min sin cambiar de modelo y 3–5 min al cambiar. Con un cambio
de modelo por intento se estima 3,25 min por intento y 2 min por colocación, más 0,5 h de puesta en marcha por sesión.
Los tiempos se recalibran en el piloto.

| Fase | Qué | Necesita | Duración |
|---|---|---|---|
| A | M1 (escritorio), SW1–SW6 (agentes) y HW1–HW7 (usuario), en paralelo | — | 3–4 días hábiles |
| B | M2 y M3 | el WD a mano y M1 terminado | medio día |
| C | **S0, piloto** (mesa base): M4 y M5, dry-run de cada modelo nuevo en H0 c5·0, 1 intento real por modelo y cronometraje | A y B | 2,5–3 h |
| D | **Ronda 1:** H0 y Hg (mesa base), cambio de mesa, H1, H2 y H3 (mesa elevada) | C sin bloqueos | ~10 h de intentos: 4–5 sesiones de 3 h |
| — | Análisis de la ronda 1 y elección de los modelos del bloque R | D | 1 día (sin robot; puede ir en paralelo) |
| E | **Ronda 2 + bloque R:** primero la mesa elevada (H1–H3, R-H1), después la base (H0, Hg, R-H0) | D | ~11,5 h: 5 sesiones |
| F | Análisis final, figuras y tablas del paper | E | 2 días |
| G (opcional) | Con los 2–3 mejores: herramienta en la mano (5 cm/s), herramienta movida durante la aproximación, distractores, y T6 con 0,70 × 10 como brazo exploratorio | F | 1 sesión cada uno |

Horas por bloque y ronda:

| Condición | Bloques | Intentos por ronda | Horas por ronda |
|---|---|---|---|
| H0 (con v7) | 6 | 54 | 3,1 |
| Hg | 3 | 24 | 1,4 |
| H1 | 6 | 48 | 2,8 |
| H2 | 3 | 24 | 1,4 |
| H3 | 3 | 24 | 1,4 |
| **Ronda** | 21 | 174 | **10,1** |
| R (en la ronda 2) | 2 | 30 | 1,3 |

**Total:** ~380 intentos y ~10 sesiones de 3 h, incluidos el piloto y dos cambios de mesa de ~45 min. Con el robot
disponible todos los días hábiles, son 2 semanas de laboratorio después de la fase A.

**Variante mínima publicable:** piloto + ronda 1 (~190 intentos, 5–6 sesiones, ~1 semana). Cada modelo queda con
n = 21 por modelo (IC ±0,20), sin la repetibilidad entre días.

## 9. Registro

- **Carpeta de cada sesión:** `experiments/xarm5_real_trials/<fecha>/`, con `trial_NNN/` como hasta ahora. Cada
  `run_config.json` trae además el bloque, la ronda, el orden, el modelo y el sha256.
- **Campaña:**
  - el CSV del programa;
  - `experiments/xarm5_real_trials/campaign_2026-12/README.md`, con la lista de sesiones, las alturas medidas de los
    soportes, los intentos inválidos y su causa, y los cambios al plan;
  - `summary.json` y las figuras.
- **Commits:** un commit por sesión (sin atribución) y `.agents/STATE.md` al cerrar cada fase.

## 10. Riesgos

| Riesgo | Mitigación |
|---|---|
| La latencia de 5b en la Jetson supera el presupuesto | Se mide en el piloto (M5). Si p95 > 150 ms, se evalúa igual y se informa; se decide antes de la ronda 1 |
| No se alcanza H3 en alguna configuración | dry-run en el piloto; se cambia por otra celda cercana alcanzable y se anota (§12) |
| La herramienta se mueve dentro del bloque | SW3 la mide en cada intento; se recoloca y se anota |
| Se recrea el contenedor de la Jetson y se pierden los modelos | `lab.sh check` revisa el sha256 en cada sesión; se vuelven a subir |
| La escena cambia entre días (luz, mantel, base) | vista de referencia y fotos al empezar; la ronda entra como factor en el análisis |
| Cansancio del operador | sesiones de ≤ 3 h, con pausa a mitad de sesión |
| Comparaciones múltiples | 7 contrastes pre-registrados con Holm; todo lo demás es exploratorio |

## 11. Qué depende de quién

- **Usuario:** HW1–HW7; traer el WD; encender el robot; operar cada sesión (teclas, parada de emergencia y colocación).
- **Agente del escritorio:** M1 (prompt aparte) y los paquetes de despliegue en el WD.
- **Agentes del PC:** SW1–SW6 y M2–M3; M4 y M5 en el piloto; métricas, análisis y registro.

## 12. Cambios a este plan

- 2026-12-12: versión inicial (pre-registro).
