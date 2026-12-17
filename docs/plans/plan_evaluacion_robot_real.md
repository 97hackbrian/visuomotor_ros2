# Plan de evaluación en el xArm5 real de todos los modelos entrenados (2026-12-12)

> **Estado (2026-12-14):** los 7 modelos T están entrenados, con la época elegida, y empaquetados en
> `deploy/jetson/models/<ID>/` (sha256 verificado). Robot y Jetson apagados: falta subirlos (§6.1, J0). Ningún modelo T
> se ha evaluado formalmente en el robot. T1 y T3 e35 tuvieron ensayos exploratorios el 2026-12-07, que no entran en
> este análisis. **Orden de la campaña:** por olas, primero los modelos más prometedores offline (§4.3, cambio del
> 2026-12-14 en el §12).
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

| ID (`MODEL`) | Configuración | Datos de entrenamiento | Época | En el PC → en la Jetson | Estado |
|---|---|---|---|---|---|
| `T7_e30` | R0 + 5a | `_2026-12-06b` + `_geom` | 30 | `deploy/jetson/models/T7_e30` → `/ros_ws/models/T7_e30` | sin robot |
| `T1_e35` | R1, sin estado | v8+v9+FD `_2026-12-06` | 35 | `deploy/jetson/models/T1_e35` → `/ros_ws/models/T1_e35` | exploratorio 2026-12-07 |
| `T3_e35` | R2, z con dropout | `_2026-12-06b` | 35 (de 180) | `deploy/jetson/models/T3_e35` → `/ros_ws/models/T3_e35` | exploratorio 2026-12-07 |
| `T4_e40` | R0, estado completo | `_2026-12-06b` | 40 | `deploy/jetson/models/T4_e40` → `/ros_ws/models/T4_e40` | sin robot |
| `T2_e30` | R1 + 5a | `_2026-12-06b` + `_geom` | 30 | `deploy/jetson/models/T2_e30` → `/ros_ws/models/T2_e30` | sin robot |
| `T6_e40` | R2 + 5b | `_2026-12-06b` | 40 | `deploy/jetson/models/T6_e40` → `/ros_ws/models/T6_e40` | sin robot; latencia en la Jetson sin medir |
| `T5_e40` | R1 + 5b | `_2026-12-06b` | 40 | `deploy/jetson/models/T5_e40` → `/ros_ws/models/T5_e40` | sin robot; latencia en la Jetson sin medir |
| `e125` | estado completo | v8 (230 demos, `_2026-11-27`) | 125 | `deploy/jetson/model` → `/ros_ws/model` | robot: 6/6 (2026-11-30); no paró con la herramienta elevada (2026-12-07) |
| `v7` | estado completo | v7_xarm5_v2 (76 demos) | 200 | `deploy/jetson/model_v7` → `/ros_ws/model_v7` | robot: 9/14 (2026-11-23), 6/7 (2026-11-30) |

- Índice con sha256 y origen de cada paquete: `deploy/jetson/models/README.md`. Los pesos no van a git;
  `lab.sh models-sync` los copia a la Jetson y comprueba `SHA256SUMS`.
- T1 se entrenó con `_2026-12-06` (v9 sin la corrección de +0,104 m). Como no recibe el estado y sus acciones son
  relativas al efector, la corrección no le cambia nada.
- T3 usó un programa de 180 épocas y los demás 150. Es una diferencia menor en la tasa de aprendizaje de la época 35.
- T2 y T7 se detuvieron en la época 110 (cuelgue del equipo de escritorio) y su época se eligió entre los checkpoints
  guardados (`experiments/replay_v8v9fd_T2_T7/README.md` §6–9). 5a solo agrega un decodificador de entrenamiento: en
  la Jetson se ejecutan igual que T1 y T4.
- El código de la Jetson (`951c115`) ya trae 5a y 5b, y `policy_node` arma la nube desde la profundidad alineada. Desde
  entonces solo cambió `evaluation.py` (entrenamiento), así que no hay que reconstruir la imagen.

## 3. Lo que dice la evaluación offline (revisión del 2026-12-12; T2 y T7 agregados el 2026-12-14)

Las 48 demos de prueba (`_2026-12-06_val_episodes.json`: 23 v8, 20 v9 y 5 FD), con la ruta de la Jetson
(auto-stop 0,60 × 5), 3 semillas:

| Prioridad | Modelo | Fallas (sin parar + prematuras > 1 s): s0 / s1 / s2 | Media | Éxito por distancia (para a ≤ 50 mm de la meta) |
|---|---|---|---|---|
| 1 | T7 e30 | 8 / 7 / 9 | 8,0 | sin calcular |
| 2 | T1 e35 | 9 / 9 / 11 | 9,7 | 44–45 / 48 |
| 3 | T3 e35 | 10 / 9 / 12 | 10,3 | 43–44 / 48 |
| 4 | T4 e40 | 10 / 11 / 11 | 10,7 | sin calcular |
| 5 | T2 e30 | 10 / 11 / 14 | 11,7 | sin calcular |
| 6 | T6 e40 | 11 / 12 / 13 | 12,0 | sin calcular |
| 7 | T5 e40 | 12 / 11 / 15 | 12,7 | sin calcular |
| 8 | e125 | 18 (1 semilla) | — | 36 / 48 |

- La prioridad solo ordena la campaña (§4.3); no es un resultado. Entre los T, diferencias de 1–2 demos están dentro
  del ruido entre semillas.
- Las reproducciones de T2, T4, T5, T6 y T7 se hicieron en el equipo de escritorio, con fallos de hardware probables
  (i9-13900K; `experiments/replay_v8v9fd_T2_T7/README.md` §8). No se repitieron en el portátil (decisión del usuario,
  2026-12-14); las de T1 y T3 sí coincidieron 13 de 13.

- **Mismo auto-stop para todos (0,60 × 5).** Calibrar el umbral con 48 demos es inestable: con validación dejando una
  demo fuera, T1 baja de 9,7 a 9,3 fallas, pero T3 sube de 10,3 a 13,3 y T4 de 10,7 a 11,3. El 0,70 × 10 de T6
  (10,3) no es una mejora robusta: en v8 sube las demos sin parar de 3/3/5 a 6/4/5. Además, la paciencia 10 agrega
  0,25 s frente a 5, no 0,5 s.
- **La "prematura" offline no es un fallo en el robot.** De las 7–9 paradas prematuras de T1 y T3, 6–7 terminan a
  ≤ 50 mm del final de la demo. Por eso el éxito en el robot se define por distancia (§4.5).
- **Orden esperado:** T7 es el que menos falla en las tres semillas; T1, T3, T4, T2 y T6 quedan cerca (9,7–12,0
  fallas); T5 es el peor de los T y e125 queda claramente atrás: no para en 10 de las 48 demos, 7 de ellas v9.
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

### 4.3 Olas, bloques, orden y rondas (2026-12-14)

**Olas por prioridad offline (§3).** Primero se prueban los modelos más prometedores. Cada contraste pre-registrado
queda DENTRO de una ola: sus dos modelos pasan por las mismas colocaciones el mismo día.

| Ola | Modelos | Contrastes que responde | Por qué esos modelos |
|---|---|---|---|
| W1 | T7, T1, T3, T4 | P2 (T1 vs T4, T3 vs T4) y P4 (T7 vs T4) | los 4 mejores offline; T4 es el comparador de los otros tres |
| W2 | T2, T6, T5 + T1 y T3 | P3 (T5 vs T1, T6 vs T3) y P4 (T2 vs T1) | los 3 siguientes; T1 y T3 se repiten como comparadores |
| W3 | e125, T4 (+ v7 en H0) | P1 (T4 vs e125) | referencias; T4 se repite como comparador |

- Si la campaña se corta después de W1, ya están medidos los 4 mejores en las 5 alturas, con P2 y P4 (T7) respondidos.
- Repetir T1, T3 y T4 cuesta 63 intentos por ronda. A cambio, ningún contraste compara días distintos, y esos modelos
  quedan medidos dos veces en días distintos (repetibilidad, P5).
- **Bloque = una configuración dentro de una ola.** La herramienta se coloca una vez y pasan los modelos de la ola, en
  una permutación aleatoria por bloque, generada antes con semilla fija (`schedule.csv`). Dentro del bloque nadie toca
  la herramienta. La medición previa de cada intento (§6.2, SW3) comprueba que no se movió: si se movió más de 1 cm, se
  recoloca y se anota.
- **Sesiones** (mesa agrupada, 3 cambios de mesa por ronda): W1-base (H0, Hg) → W1-elevada (H1, H2, H3) →
  W2-elevada → W2-base → W3-base → W3-elevada.
- v7 solo entra en los bloques de H0.
- **Saltos a pedido del usuario.** En cualquier momento el usuario puede pedir cualquier modelo
  (`MODEL=<ID> run_trial_fast.sh server-switch`). Si para ese modelo hay una fila pendiente del programa en la misma
  ronda, condición y configuración, el intento la completa y cuenta. Si no la hay, es exploratorio y queda fuera del
  análisis pre-registrado. El orden real queda en `run_config.json` y en el CSV de la sesión. Un par cuyo comparador se
  midió en otra colocación se marca y entra en el análisis de sensibilidad.
- **Dos rondas en días distintos:** la misma estructura de olas, con permutaciones nuevas.
- **Bloque de repetibilidad R** (después de W1 de la ronda 2): H0 c5·0 y H1 c5·0, 5 intentos seguidos por modelo. Entran
  e125 y los 2 T con más éxitos en la ronda 1 (regla fijada ahora).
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

- **Por modelo y ronda:** 21 intentos (T1, T3 y T4: 42, por estar en dos olas; v7: 6). En total, con dos rondas: 42
  (T1, T3, T4: 84; v7: 12). El IC de Wilson al 95 % tiene una semiamplitud de hasta ±0,20 con n = 21 y de ±0,15 con
  n = 42.
- **Comparaciones pre-registradas (§1, 7 contrastes):** McNemar exacto sobre los 42 pares (21 por ronda, dentro de la
  ola del contraste), con corrección de Holm.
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

| Paso | Qué | Estado / cuándo | Tiempo |
|---|---|---|---|
| M1 | T2 y T7: entrenamiento y elección de época en el escritorio | hecho (2026-12-14): e30 y e30 | — |
| M2 | Paquetes de los 7 T en `deploy/jetson/models/<ID>/` (T2, T4–T7 desde el WD; T1 y T3 desde este PC), `sha256sum -c` en el WD y después de copiar | hecho (2026-12-14) | — |
| M3 | ~~Lazo cerrado simulado en el PC~~: suprimido por decisión del usuario (2026-12-14). Lo reemplaza el ensayo en seco de cada modelo en el piloto | — | — |
| M4 | Modelos residentes en la Jetson: volumen `./models:/ros_ws/models:ro` (`docker-compose.yml`) y `lab.sh models-sync` (copia lo que falte y verifica `SHA256SUMS` en el host y en el contenedor). Ya no se pierden al recrear el contenedor | J0 (abajo) | 15–20 min |
| M5 | Latencia en la Jetson de los 7 T con `deploy/jetson/scripts/benchmark_jetson.py --steps 5` (5b incluye armar la nube). Presupuesto: p95 < 150 ms (3 acciones a 20 Hz) | piloto | 30 min |

**J0. Puesta a punto de la Jetson al encenderla (una vez, antes del piloto):**
1. Hora de la Jetson (HW6) y `lab.sh check` (conexión, contenedor e imagen).
2. Repo de la Jetson a `main` con un bundle (la Jetson no hace `git pull`; skill `xarm5-real-robot-trials` §4.2).
3. `JETSON_REPO=/home/hackbrian/visuomotor_ros2 tools/xarm5/real_trials/lab.sh models-sync`: copia los 7 paquetes (~790 MB).
4. En la Jetson, `cd $JETSON_REPO/deploy/jetson && docker compose -f docker-compose.yml up -d`.
   Recrea el contenedor con el volumen nuevo, sin reconstruir la imagen. Corta la cámara, el puente y el servidor: se
   hace antes de levantarlos.
5. `models-sync` de nuevo (debe copiar 0 archivos y verificar los 7 dentro del contenedor) y `lab.sh check`: todo OK.

### 6.2 Software (implementa `programador`, revisa el agente principal)

| ID | Qué | Estado (2026-12-14) |
|---|---|---|
| SW1 | `tools/xarm5/real_trials/make_eval_schedule.py` + `eval_campaign_2026-12.yaml` → `experiments/xarm5_real_trials/campaign_2026-12/schedule.csv` (ronda, ola, sesión, bloque, condición, celda, orientación, soporte, `Z_MIN` nominal, orden con semilla 20261214, modelo, etiqueta). `--check` valida el programa | hecho: 474 intentos (237 por ronda) |
| SW2 | Ejecutor de la campaña sobre `run_trial_fast.sh` y `trial_tmux.sh`: muestra el paso siguiente del CSV, `home` y cada intento con una tecla del usuario, reencola los inválidos y marca el CSV | parcial: ya están `MODEL=<ID>` (alias `T7`, `e125`, `v7`), `server-switch`, el chequeo de que el servidor corre el modelo pedido (aborta antes de armar si no) y `MODEL_SHA256` en `run_config.json`. Sin el ejecutor, la campaña se corre a mano con el CSV |
| SW3a | Grabación para medir después: en cada intento, profundidad alineada, `camera_info` y pose completa del TCP (con orientación) antes y al final | en curso; **necesario antes de la ronda 1** (no se recupera después) |
| SW3b | Ubicación de la herramienta y puntería. Detecta la herramienta (mangos naranjas, o un clic si falla) y la lleva a `link_base` con la extrínseca medida. A la parada calcula la puntería, la altura y el éxito. Se valida sin robot con los últimos cuadros de las demos Free-Drive (encoders + profundidad) | después, con los datos de SW3a |
| SW4 | `real_trial_metrics.py` con las demos v8v9fd como referencia de la vista final (con la de v7 dio falsos negativos) y los campos nuevos. `analyze_eval_campaign.py`: Wilson, McNemar con Holm, κ, desviación estándar, logística mixta y figuras | 1 día |
| SW5 | Guía de colocación: la vista de HOME3 en vivo con la celda dibujada a la altura del soporte. Agrega vistas de referencia de HOME3 para la mesa base y la elevada | 3 h |
| SW6 | Evaluación ciega de vistas finales: mezcladas, sin el nombre del modelo, con el círculo de 5 cm | 2 h |

Para el piloto alcanza con lo hecho (SW1, la parte hecha de SW2 y M4). Antes de la ronda 1 hace falta SW3a. SW3b,
SW4, SW5 y SW6 pueden ir en paralelo con la ronda 1. Sin el ejecutor (SW2) cada intento tarda más. Sin SW3b, la
condición 2 la decide el evaluador ciego.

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
   (imagen, e125, v7 y los 7 T en `/ros_ws/models`, con sha256). La primera vez, antes, J0 (§6.1).
3. Levantar la cámara y el puente:
   ```bash
   tools/xarm5/real_trials/lab.sh stack camera-start
   BRIDGE_EXTRA_ARGS="gripper_type:=none max_linear_speed_m_s:=0.08 max_angular_speed_rad_s:=0.8" tools/xarm5/real_trials/lab.sh stack bridge-start real
   tools/xarm5/real_trials/lab.sh stack status
   ```
4. `home`, con el OK del usuario. Comparar `lab.sh view` con la referencia de la mesa del día (base o elevada).
5. Abrir la sesión del día en `experiments/xarm5_real_trials/campaign_2026-12/schedule.csv` (p. ej. `r1_W1_base`) y
   `trial_tmux.sh up`. Medir con cinta la elevación de la mesa y los soportes: `Z_MIN = 0,15 + elevación + soporte`
   medidos.
6. Por cada bloque:
   - colocar la herramienta con la guía (SW5);
   - los modelos en el orden del CSV:
     ```bash
     MODEL=<ID> tools/xarm5/real_trials/run_trial_fast.sh server-switch      # solo si cambia el modelo
     tools/xarm5/real_trials/run_trial_fast.sh home                          # con el OK del usuario
     MODEL=<ID> MAX_S=60 Z_MIN=<medido> tools/xarm5/real_trials/trial_tmux.sh run "<label del CSV>"
     ```
     Con `MODEL` fijado, el intento aborta antes de armar si el servidor corre otro modelo;
   - tras cada intento, revisar 2–3 líneas: parada, puntería y altura;
   - un intento inválido vuelve a la cola;
   - un salto a otro modelo pedido por el usuario sigue la regla del §4.3.
7. Al cerrar: `server-stop`, `bridge-stop` y `camera-stop`; métricas y resumen de la sesión. Commit de la sesión si el
   usuario lo pide.

## 8. Cronograma

Tiempos medidos el 2026-12-07: entre intentos pasan 1,6–4 min sin cambiar de modelo y 3–5 min al cambiar. Con un cambio
de modelo por intento se estima 3,25 min por intento y 2 min por colocación, más 0,5 h de puesta en marcha por sesión.
Los tiempos se recalibran en el piloto.

| Fase | Qué | Necesita | Duración |
|---|---|---|---|
| A | M1, M2, SW1 y la parte de SW2 (hechos el 2026-12-14); SW3a (en curso); HW1–HW7 (usuario) | — | SW3a: horas |
| C | **S0, piloto** (mesa base): J0 y M5; dry-run de los 7 T y e125 en H0 c5·0 (puente en dry-run), después 1 intento real por modelo, y cronometraje | J0 | 3–3,5 h |
| D | **Ronda 1, por olas:** W1 (T7, T1, T3, T4) → W2 (T2, T6, T5 + T1, T3) → W3 (e125, T4, v7) | C sin bloqueos y SW3a | ~21 h: 7 sesiones |
| — | Análisis de la ronda 1 y elección de los modelos del bloque R | D | 1 día (sin robot; puede ir en paralelo) |
| E | **Ronda 2** con las mismas olas y permutaciones nuevas; **bloque R** después de W1 | D | ~22 h: 7–8 sesiones |
| F | Análisis final, figuras y tablas del paper | E | 2 días |
| G (opcional) | Con los 2–3 mejores: herramienta en la mano (5 cm/s), herramienta movida durante la aproximación, distractores, y T6 con 0,70 × 10 como brazo exploratorio | F | 1 sesión cada uno |

Sesiones de una ronda (3,25 min por intento con cambio de modelo, 2 min por colocación, 0,5 h de puesta en marcha;
cambio de mesa de ~45 min antes de las sesiones marcadas con *):

| Sesión | Mesa | Condiciones | Bloques | Intentos | Horas |
|---|---|---|---|---|---|
| W1-base | base | H0, Hg | 9 | 36 | 2,75 |
| W1-elevada * | elevada | H1, H2, H3 | 12 | 48 | 3,5 |
| W2-elevada (2 sesiones: H1 / H2 + H3) | elevada | H1, H2, H3 | 12 | 60 | 2 × 2,3 |
| W2-base * | base | H0, Hg | 9 | 45 | 3,25 |
| W3-base | base | H0 (con v7), Hg | 9 | 24 | 2,1 |
| W3-elevada * | elevada | H1, H2, H3 | 12 | 24 | 2,2 |
| **Ronda** | | | 63 | **237** | **~21** |
| R (en la ronda 2) | base y elevada | H0 c5·0, H1 c5·0 | 2 | 30 | 1,3 |

Intentos por modelo y ronda: T1, T3 y T4 42; T7, T2, T6, T5 y e125 21; v7 6.

**Total:** ~520 intentos (474 del programa, 30 del bloque R y ~16 del piloto) y ~16 sesiones de ≤ 3,5 h. Con el
robot disponible todos los días hábiles, son unas 3–4 semanas de laboratorio.

**Variantes más cortas, en orden de prioridad:**
- piloto + W1 de la ronda 1 (3 sesiones, 84 intentos): los 4 mejores en las 5 alturas, P2 y P4 (T7), n = 21;
- piloto + ronda 1 (8 sesiones, ~250 intentos): las 7 comparaciones con n = 21 pares y la repetibilidad entre días de
  T1, T3 y T4. Es la mínima publicable.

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
| Se recrea el contenedor de la Jetson y se pierden los modelos | ya no ocurre: los modelos viven en `deploy/jetson/models` del host, montado en `/ros_ws/models`; `lab.sh check` revisa el sha256 en cada sesión |
| Un intento corre con un modelo distinto al anotado | con `MODEL=<ID>`, el intento aborta antes de armar si el servidor corre otro; `run_config.json` guarda `MODEL_SHA256` |
| El orden por olas confunde modelo con día | cada contraste queda dentro de una ola (comparadores repetidos); la ola y la ronda entran como factores en el análisis de sensibilidad |
| La prioridad offline viene de reproducciones hechas en un equipo con fallos de hardware probables | solo ordena la campaña; no entra en ningún resultado ni en la regla de éxito |
| La captura de profundidad carga la Jetson durante el intento | `monitor.py` se suscribe a la profundidad recién al terminar, con el brazo detenido |
| La escena cambia entre días (luz, mantel, base) | vista de referencia y fotos al empezar; la ronda entra como factor en el análisis |
| Cansancio del operador | sesiones de ≤ 3 h, con pausa a mitad de sesión |
| Comparaciones múltiples | 7 contrastes pre-registrados con Holm; todo lo demás es exploratorio |

## 11. Qué depende de quién

- **Usuario:** HW1–HW7; encender el robot y la Jetson; operar cada sesión (teclas, parada de emergencia y colocación);
  pedir saltos de modelo cuando quiera.
- **Agente del escritorio:** M1 y los paquetes de despliegue en el WD (hecho).
- **Agentes del PC:** SW1–SW6 y M2; J0, M4 y M5 en el piloto; métricas, análisis y registro.

## 12. Cambios a este plan

- 2026-12-12: versión inicial (pre-registro).
- 2026-12-14, antes de cualquier intento de la campaña (pedido del usuario):
  - **Orden por olas según la evaluación offline** (§4.3), en lugar de todos los modelos en cada bloque. Para que ningún
    contraste compare días distintos, T1 y T3 se repiten en W2 y T4 en W3: +63 intentos por ronda. Los criterios de
    éxito, las condiciones, las configuraciones, los 7 contrastes y las reglas de exclusión no cambian.
  - **Saltos de modelo a pedido del usuario**, con la regla de conteo del §4.3.
  - **M3 suprimido** (no se reproduce en el PC); lo reemplaza el ensayo en seco de cada modelo en el piloto.
  - **Modelos residentes en la Jetson** (`/ros_ws/models`, `lab.sh models-sync`) en lugar de `model-push` a `/tmp`.
  - T2 e30 y T7 e30 entran con su época elegida (§2, §3).
- 2026-12-14, **fase H0-10** antes de la ronda 1 (pedido del usuario: «unos 10 experimentos por cada modelo», todos con
  la herramienta sobre la mesa):
  - 9 modelos × 10 configuraciones de H0 = 90 intentos, en olas W1 (T7, T1, T3, T4) → W2 (T2, T6, T5) → W3 (e125, v7),
    sin comparadores repetidos; permutación por bloque con la semilla 20261214.
  - Configuraciones: las 6 de H0 del §4.2 más c1·−90, c3·+90, c7·0 y c9·+90 (alcanzables con la cámara inclinada
    ≤ 15° según `make_reach_feasibility`; ninguna de las 6 sin final alcanzable).
  - Programa: `experiments/xarm5_real_trials/campaign_2026-12/h0_10_schedule.csv`
    (`tools/xarm5/real_trials/eval_h0_10_2026-12-14.yaml`).
  - 2026-12-17: etiquetas de los intentos 8–41 limpiadas (teclas T repetidas y flechas que el menú guardaba por error; arreglado en `trial_menu.sh`).
  - Rigen el éxito (§4.5), los parámetros (§4.4: 0,60 × 5, 0,08 m/s, `MAX_S` 60, `Z_MIN` 0,15) y las reglas de
    intentos inválidos (§4.7). Se analiza aparte, como primer dato de la campaña; no reemplaza la ronda 1.
  - J0 hecho el 2026-12-14: repo de la Jetson en `4573fe7`, los 7 T en `/ros_ws/models` con sha256 verificado dentro
    del contenedor. Latencia con CUDA Graph y 5 pasos DDIM, media ± DE de 20–30 iteraciones: 72–73 ms en los 7 (T5 y
    T6 con la nube: 72,6 y 73,1 ms; preproceso de la nube 0,9 ms), dentro del presupuesto de 150 ms.
