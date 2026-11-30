# 20. Entrenamiento de Diffusion Policy con el dataset v8 (2026-11-27)

Pedido del usuario (2026-11-27): "entrena aún con más épocas que la anterior vez", con el proceso monitorizado de
forma continua y la hora estimada de fin visible, y que el resultado sea un modelo exitoso.

## 1. Qué se entrena

- **Corrida:** `visuomotor_core/outputs/train_real_v8x5_relative_ee_e400`. El comando exacto está en su `README.md`
  y los argumentos en `visuomotor_core/outputs/train_real_v8x5_relative_ee_e400.launch`.
- **Inicio:** 2026-11-27 09:24, hora local (−03). Los CSV y el log usan el reloj del contenedor, que va en UTC: 12:24.
- **Datos:** `datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr`, la copia congelada del armado v3.
  - 230 demos con poses de DROID y la llegada recortada a 3 cm.
  - Partición por episodio de 207 para entrenar y 23 para validar (`--val_ratio 0.1`, semilla 42). La validación
    está repartida a lo largo del orden de grabación: `episode_7`, `episode_17`, `episode_27`…
- **Tamaño:** 84 991 ventanas de entrenamiento, 1 327 pasos por época y 400 épocas, o sea 530 800 pasos.
- **Receta:** la del modelo que funcionó en el robot (época 200 de `train_real_v7x5v2_relative_ee_e300`):
  - `relative_ee`;
  - EMA de pesos (potencia 0,75, máx. 0,9999);
  - warmup de 500 pasos;
  - LR 1e-4 con batch 64, en coseno hasta 1e-6;
  - `color_jitter`;
  - `proprio_dropout` 0,15;
  - hemisferio `home`, con el mismo cuaternión de referencia que v7 (HOME3).
- **Cambios frente a la corrida de v7:**
  - 400 épocas en vez de 300, a pedido del usuario;
  - checkpoint y evaluación cada 5 épocas en vez de 10;
  - todas las ventanas de validación en cada evaluación;
  - `--plot_freq 0`: las curvas se dibujan solo en las épocas de evaluación, porque dibujarlas a menudo hacía crecer
    la RAM.
- **Recursos:** `--num_workers 6 --prefetch_factor 2 --max_rss_gb 12`, un entrenamiento pesado a la vez.
  - Al arrancar: RAM del host 12/31 GB, proceso principal 4,1 GB.
  - GPU al 99–100 %, con 2,6 de 8 GB en uso y ~57 °C.

## 2. Lectura crítica de "más épocas"

- **Una época de v8 no equivale a una de v7.** Tiene 1 327 pasos contra 329, 4,0 veces más.
  - Las 300 épocas de v7 fueron 98 700 pasos. Las 400 de v8 son 530 800, 5,4 veces más optimización.
- **En v7, las épocas de más no aportaron.** Fuente: `train_real_v7x5v2_relative_ee_e300/eval_metrics.csv`.
  - La validación se estabilizó hacia la época 230: ADE 11,6 mm y FDE 18,4 mm sin cambios hasta la 300.
  - El F1 del done llegó a su máximo en la época 220 (0,708) y bajó hasta 0,665 en la 300.
  - Las últimas 70–80 épocas no mejoraron el comportamiento y empeoraron un poco la señal de término.
- **Consecuencia: la última época no tiene por qué ser la mejor.** La época se elige por comportamiento:
  - métricas de muestreo en validación;
  - líneas base exigentes;
  - reproducción de la ruta de despliegue (§5).
  - Los checkpoints cada 5 épocas permiten esa elección.
- **Parar antes:** si la validación queda plana durante ≥ 50 épocas, conviene parar (`STOP`) y ahorrar horas. Hay un
  costo: el LR va en coseno sobre las 400 épocas, así que al cortar a la mitad queda en ~50 % del máximo, sin
  recocido. La EMA lo atenúa. Lo decide el usuario.
- **Tiempo:** 0,178 s por paso, igual que en v7 (0,180).
  - Cada época tarda 3 min 57 s (236,5 s medidos) y cada evaluación de ~10 500 ventanas, 48 s.
  - En total, ~26 h de pasos más 80 evaluaciones (~1 h): fin estimado el 2026-11-28 hacia las 12:45, hora local.
  - Corrección del monitor: la primera estimación decía 0,200 s por paso y fin a las 14:53. Los sellos tienen
    resolución de 1 s y las filas van cada ~1,8 s, así que la mediana de los intervalos quedaba cuantizada. Ahora
    se usa la duración medida de las épocas.

## 3. Riesgos para que el modelo funcione en el robot, y cómo se revisan

- **Alcance:** el 21 % de los frames pasa el alcance del puente.
  - En las celdas lejanas y laterales, la política pedirá poses que el brazo no alcanza, y el puente las recorta.
  - En los ensayos, empezar por las celdas alcanzables (`datasets/evaluations_real_v8_xarm5/README.md`).
  - Después, la ablación con solo las 137 factibles.
- **Uso de la visión:** v8 empieza siempre en la misma vista y termina en 9 celdas × 6 orientaciones, así que la
  política está obligada a mirar. En v7 esto apenas pasaba: acertaba la dirección desde el reposo en el 64 % de los
  casos, contra el 55 % de la dirección media.
  - Cómo se comprueba: con la ablación de imagen de `tools/diagnose_policy_baselines.py`. El FDE con imágenes de
    otro episodio tiene que subir claramente, y la dirección desde el reposo tiene que ganarle a la dirección media.
- **Señal de término:** las etiquetas ya vienen recortadas en el armado v3.
  - Revisar el F1 del done en validación.
  - Calibrar el umbral × paciencia del auto-stop con la reproducción offline. En v7 quedó en 0,60 × 5.
- **Qué mide la validación:** las mismas combinaciones celda × orientación están en entrenamiento y en validación
  (3–6 demos de cada una). La validación mide interpolación dentro de lo cubierto, no la generalización a lugares
  nuevos; esa solo la mide el robot.
- **Escena:** en los ensayos, el mismo mantel y los mismos ArUco, la base en su lugar y sin el tablero ChArUco, como
  en las demos.
- **Cuaternión:** 15 demos a 180° cruzan el límite del hemisferio `home` en el estado. Afecta solo la entrada de
  condicionamiento: las acciones relativas no cambian de signo.
- **Jetson:** antes de un ensayo hay que sincronizar el giro de ±177° con `clamp_yaw_near` y la caja 0,70 / ±0,35 /
  0,70 al 97 %. Sin eso, las demos a 180° piden giros que el puente viejo recorta a ±149°.

## 4. Monitoreo

- **Lanzador:** `tools/train_with_monitor.sh <run> -- <argumentos de train.py>`.
  - Lanza el entrenamiento desacoplado (`docker exec -d`): sobrevive a tmux, a la terminal y al agente.
  - Se niega a correr si ya hay otro `train.py`.
  - Guarda los argumentos en `<run>.launch` y escribe `<run>/README.md`.
  - Crea la sesión tmux con tres ventanas: `monitor`, `log` y `sin_suspender`. Esta última bloquea la suspensión,
    también al cerrar la tapa, mientras el entrenamiento corre (`systemd-inhibit`).
  - Otros modos: `--resume`, `--monitor-only` y `--show` (abre una terminal del escritorio).
- **Monitor:** `tools/training_monitor.py --run-dir <run> [--once|--watch 30|--json] --tz-offset "$(date +%z)"`.
  - Muestra el progreso, la velocidad y la hora estimada de fin.
  - La hora estimada se calcula así: pasos restantes × mediana de segundos por paso, más evaluaciones restantes ×
    duración media de las pausas largas.
  - Muestra también la pérdida, la tabla de validación con las líneas base ("quieto" y velocidad constante), la
    mejor época por FDE y por F1 del done, la RAM y la GPU, y las carpetas de las gráficas.
  - Solo lee.
  - Comprobado con la corrida de v7: reproduce 5 h 04 min, 0,200 s por paso y 16 s por evaluación.
- **Gráficas**, refrescadas en cada evaluación:
  - `losses/training_curves.png`;
  - `evaluation/offline_eval_curves.png`;
  - al terminar, `convergence/` (criterios de parada).
- **Vigilante del agente (Claude Code):** una tarea Monitor sobre `training.log`. Avisa en cada `[Eval val]`, ante
  ERROR, Traceback, la guardia de RAM, una pérdida NaN o el fin, y si el proceso deja de existir. Dura 30 min y hay
  que volver a armarla.

## 5. Cómo elegir la época (al terminar, o antes si la validación se estanca)

1. **Candidatas, desde `eval_metrics.csv` (split `val`):**
   - FDE y ADE ejecutado más bajos;
   - F1 del done alto;
   - ganarle a la velocidad constante en FDE (`cv_fde_mm`); en v7, la época 200 ganaba desde ~0,5 s.
2. **Ablación visual y líneas base en varias épocas:**
   ```bash
   docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/diagnose_policy_baselines.py \
       --run-dir visuomotor_core/outputs/train_real_v8x5_relative_ee_e400 --epochs 100,150,200,250,300,350,400 \
       --highlight <candidata> --out-dir visuomotor_core/outputs/train_real_v8x5_relative_ee_e400/baseline_diagnostics
   ```
3. **Ruta de despliegue y auto-stop:**
   - `tools/xarm5/replay_policy_offline.py --episodes val`, para calibrar el auto-stop;
   - `tools/xarm5/check_policy_closed_loop_sim.py`.
4. **Llevarla a la Jetson**, con el OK del usuario:
   - copiar a `deploy/jetson/model/`;
   - sincronizar el puente (§3);
   - reconstruir la imagen.
5. **Ensayo en el xArm5:** solo con el pedido explícito del usuario para cada acción, y con él en la parada de
   emergencia.

- **Informe final del modelo elegido** (no lo genera `train.py`): `tools/xarm5/report_real_model.py` escribe `final_report/` con la figura y `MODEL_CARD.md` (AGENTS §7, comando 51). Con `--calibration-replay`, el panel E usa solo las demos alcanzables; el panel D raya las que no paran y marca con † las que quedan fuera de la calibración.

## 6. Resultados

**Validación, primeras épocas** (`eval_metrics.csv`, split `val`, 23 episodios, todas las ventanas):

| Época | ADE | ADE ejecutado | FDE | Rotación | F1 del done | Progreso |
|---|---|---|---|---|---|---|
| 1 | 21,1 mm | 16,0 mm | 32,3 mm | 4,49° | 0,227 | 1,24 |
| 5 | 11,7 mm | 7,2 mm | 20,2 mm | 2,05° | 0,627 | 1,04 |

Líneas base en los mismos episodios:
- quedarse quieto: ADE 14,8 mm y ADE ejecutado 8,5 mm;
- velocidad constante: ADE 5,7 mm, ADE ejecutado 2,3 mm y FDE 13,0 mm.

**Hallazgo: en v8, la velocidad constante es una vara mucho más alta que en v7.** Su FDE de validación es 13,0 mm,
contra 21,3 mm en v7, porque las trayectorias de DROID son suaves (0,9 mm de ruido contra 8,8).
- En v7, la política ganaba a la velocidad constante en FDE en parte porque extrapolar el ruido salía caro.
- En v8, extrapolar el movimiento a 0,8 s acierta en casi todas las ventanas en movimiento. Perder con ella en el
  promedio no prueba que la política sea mala: lo que la política tiene que hacer bien son las decisiones (arrancar
  desde el reposo hacia la celda correcta, dónde detenerse, cuándo marcar el final). Eso no lo mide el promedio de
  ADE/FDE.
- Para elegir la época, además del promedio:
  - la dirección desde el reposo y la ablación de imagen (`diagnose_policy_baselines.py`);
  - el error de la posición final y el auto-stop en la reproducción offline;
  - el F1 del done.

**Validación hasta la época 50:** mejora lenta y casi plana desde la época 30, con el LR todavía al ~98 %.

| Época | ADE | ADE ejecutado | FDE | Rotación | F1 del done |
|---|---|---|---|---|---|
| 10 | 11,1 mm | 6,7 mm | 19,2 mm | 1,90° | 0,692 |
| 20 | 10,7 mm | 6,5 mm | 18,6 mm | 1,81° | 0,713 |
| 30 | 10,6 mm | 6,4 mm | 18,3 mm | 1,79° | 0,733 |
| 40 | 10,5 mm | 6,3 mm | 18,3 mm | 1,78° | 0,731 |
| 50 | 10,4 mm | 6,3 mm | 18,1 mm | 1,76° | 0,734 |

**Diagnóstico de visión en la época 50** (`tools/diagnose_policy_baselines.py`, carpeta
`baseline_diagnostics_e50/` de la corrida):
- 23 episodios de validación y 10 208 ventanas.
- Tardó 1,5 min con el entrenamiento corriendo.
- La referencia de v7 es su época 200, medida con la misma herramienta.

| Medida | v7, época 200 | v8, época 50 |
|---|---|---|
| FDE de la política | 18,5 mm | 18,1 mm |
| FDE con imágenes de otro episodio (ablación) | 29,2 mm | 29,9 mm (+65 %) |
| FDE de la velocidad constante | 21,3 mm | 13,0 mm |
| Dirección desde el reposo, coseno > 0,9: política / dirección media de entrenamiento / imágenes cruzadas | 64 % / 55 % (n = 22) | 47 % / 22 % / 16 % (n = 221) |
| Coseno mediano de la dirección desde el reposo: política / dirección media | — | 0,887 / 0,706 |
| Ventanas en movimiento: dirección con coseno > 0,9, política / dirección media | — | 54 % / 18 % |

**Lectura:**
- **La política usa la imagen para decidir:**
  - Con imágenes de otro episodio, el FDE sube un 65 %.
  - Desde el reposo, acierta la dirección 2,2 veces más que "ir siempre hacia la dirección media" (47 % contra 22 %).
  - En v7, en cambio, la dirección media ya acertaba el 55 %, porque las demos iban casi todas al mismo lado. v8 sí
    obliga a mirar, y la política lo hace.
- **Lo que falta:**
  - Desde el reposo, la mitad de los arranques se desvía más de 26° de la demo.
  - En las ventanas en movimiento, la velocidad constante sigue ganando en FDE (14,6 contra 20,1 mm).
  - En lazo cerrado la imagen se actualiza y corrige el rumbo. Eso lo miden la reproducción offline y el robot,
    no este promedio.

**Meseta desde la época 65:** ADE 10,2 mm, ADE ejecutado 6,1 mm, FDE 17,7 mm, rotación 1,72° y F1 del done
0,74–0,75, con el LR al ~92 %.
- **Se deja terminar hasta la 400** (decisión explicada al usuario el 2026-11-27).
- En v7, la fase de bajada del LR (épocas 50 → 200) dejó la trayectoria casi igual (−3 % en FDE), pero subió el F1
  del done de 0,614 a 0,698. Ese F1 es justo lo que falló en el robot.
- Después bajó: 0,665 en la época 300.

**Reproducción offline de la ruta de la Jetson en la época 75** (`tools/xarm5/replay_policy_offline.py`, carpeta
`replay_e75/`):
- Parámetros de `jetson_policy_params.yaml` y auto-stop 0,60 × 5.
- Teacher forcing sobre los 23 episodios de validación; tardó 4,6 min con el entrenamiento corriendo.
- Error de comando: 10,3 mm de media (p95 20,0) y 1,79° de rotación.
- Auto-stop: se detiene en 20 de 23 episodios, con 3 paradas prematuras (> 1 s antes) y 16,7 mm de mediana entre la
  parada y la meta.

El total esconde dos grupos:

| Episodios de validación | Se detiene | Prematuras (> 1 s) | Parada → meta (mediana) |
|---|---|---|---|
| Dentro del alcance (18; celdas 1–7 y 9) | **18/18** | 1 (`episode_127`, celda 6: −2,6 s, 62 mm) | 17,0 mm |
| Marcados fuera del alcance (5; celdas 6, 8 y 9) | 2/5: no paran `episode_27`, `episode_47` ni `episode_157` | 2: las dos paradas que hubo | 43,0 mm |

- **Los fallos del auto-stop se concentran en las demos que terminan fuera del alcance del brazo.** Son las celdas
  que el robot no puede completar igual.
- **En las alcanzables, el auto-stop ya funciona en la época 75**, aunque todavía peor que en v7 (100 %, 0
  prematuras, ~8 mm en 8 episodios).
- **Barrido de umbral × paciencia** (los 23 episodios): subir la paciencia a 10 baja las prematuras a 2 y la
  distancia parada → meta a 11–13 mm, con 0,35–0,55 s de demora. Con umbral 0,8, la tasa de parada cae a 0,78–0,87.
- **Pendiente:** calibrarlo al final, con el checkpoint elegido y sobre los episodios dentro del alcance
  (`--episodes` con la lista).

**Épocas 100–200** (LR del coseno de 8,5e-5 a 5,0e-5; 0,184 s por paso). Validación, en mm salvo la rotación y el F1:

| Época | ADE | ADE ejecutado | FDE | Rotación | F1 del done |
|---|---|---|---|---|---|
| 100 | 10,07 | 6,04 | 17,55 | 1,70° | 0,754 |
| 125 | 9,99 | 5,98 | 17,44 | 1,71° | **0,761** |
| 150 | 9,97 | 5,96 | 17,43 | 1,69° | 0,745 |
| 175 | 9,92 | 5,93 | 17,34 | 1,68° | 0,754 |
| 200 | 9,92 | 5,93 | **17,31** | 1,67° | 0,743 |

Líneas base, iguales en todas las épocas: velocidad constante 5,7 / 2,3 / 13,0 mm (ADE / ejecutado / FDE) y quedarse
quieto 14,8 / 8,5 mm (ADE / ejecutado).

- **Meseta:** en 100 épocas, el FDE baja 0,24 mm (−1,4 %) y la rotación 0,03°. En el robot no se notaría.
- **F1 del done:** máximo de 0,761 en la época 125; desde la 135 baja despacio, hasta 0,743 en la 200. Con 23
  episodios de validación, 0,02 puede ser ruido: decide la reproducción offline con el auto-stop, no esta cifra.
- **Memoriza:** la pérdida de denoising de validación sube sin parar desde la época 10: 0,0127, 0,0162 en la 50,
  0,0240 en la 100 y 0,0435 en la 200. La de entrenamiento baja a 0,003.
  - En el split de entrenamiento: FDE 3,0 mm y F1 0,98. En validación: 17,3 mm y 0,74.
  - Las métricas de muestreo de validación no empeoran, así que todavía no daña el comportamiento. Pero las épocas
    extra ya no generalizan mejor: sobre todo ajustan las 207 demos de entrenamiento.
  - Por eso la pérdida de denoising de validación no sirve para elegir la época (§5).
- **Contra la velocidad constante:** pierde en los tres promedios, y así fue desde el inicio.
  - Las trayectorias de v8 (DROID, bajadas lentas) son suaves, y a mitad del movimiento la velocidad constante
    acierta casi gratis. En v7 la política sí le ganaba en FDE (18,5 frente a 21,3 mm).
  - Lo que la velocidad constante no puede hacer es arrancar desde el reposo hacia la herramienta ni detenerse. Eso
    es lo que mide la selección (§5): la ablación de imagen desde el reposo y la reproducción con el auto-stop.
- **Candidatas:** ya no solo las últimas épocas. Entran también la 125–135 (máximo del F1) y las de menor FDE.
- **Al terminar:** una espera en segundo plano corre `tools/diagnose_policy_baselines.py` sobre las épocas 100–400,
  cada 25, en `baseline_diagnostics_e100-400/` (con su `.log`).

**Épocas 200–400:** sigue la meseta. El FDE baja de 17,31 a 17,11 mm y el F1 del done de 0,743 a 0,716: el recall
baja de 0,65 a 0,61 y la precisión sube de 0,86 a 0,88, o sea, marca el final cada vez menos. La corrida terminó el
2026-11-28 a las 11:41 (26 h 17 min), sin errores.

**Diagnóstico de las épocas 100–400** (`tools/diagnose_policy_baselines.py`, carpeta `baseline_diagnostics_e100-400/`;
23 demos de validación, 10 208 ventanas, 221 de ellas desde el reposo):

| Época | FDE (mm) | FDE con imágenes cruzadas | Dirección desde el reposo (cos > 0,9) | F1 del done |
|---|---|---|---|---|
| 100 | 17,57 | 29,3 | 46 % | 0,754 |
| 125 | 17,47 | 29,1 | 49 % | **0,761** |
| 150 | 17,45 | 28,9 | 49 % | 0,745 |
| 175 | 17,37 | 28,7 | **52 %** | 0,754 |
| 200 | 17,34 | 28,6 | 51 % | 0,743 |
| 250 | 17,19 | 28,4 | 48 % | 0,737 |
| 300 | 17,13 | 28,2 | 46 % | 0,725 |
| 400 | **17,11** | 28,1 | 43 % | 0,716 |

Líneas base: la velocidad constante tiene 13,0 mm de FDE y quedarse quieto 27,2. Desde el reposo, ir siempre en la
dirección media acierta el 22 %, y la política con imágenes cruzadas el 14–18 %.

- **Usa la imagen en todas las épocas:** con imágenes cruzadas, el FDE sube un 64–67 %.
- **Contra la velocidad constante:** le gana en FDE en 1 de las 23 demos, en todas las épocas.
- **Las épocas tardías** ajustan un poco mejor la trayectoria media (−0,4 mm) y deciden peor el arranque y el final.
- Con 221 ventanas desde el reposo, sacadas de 23 demos, 52 % frente a 43 % es una tendencia, no una cifra precisa.

**Reproducción de la ruta de la Jetson en 5 candidatas** (`tools/xarm5/replay_policy_offline.py`, auto-stop 0,60 × 5,
carpetas `replay_e<N>/`). Demos de validación dentro del alcance (18):

| Época | Paran | Prematuras (> 1 s) | Parada → meta: mediana / p90 / máx (mm) |
|---|---|---|---|
| 125 | 18/18 | 1 | 17,9 / **32,6** / **38,9** |
| 175 | 17/18: no para `episode_137` (celda 6, 180°) | 1 | 18,1 / 33,9 / 43,4 |
| 200 | 18/18 | 2 | 17,4 / 33,3 / 45,3 |
| 275 | 18/18 | 2 | 16,6 / 33,5 / 45,2 |
| 400 | 18/18 | 2 | **14,4** / 33,0 / 46,8 |

- Error de comando: 10,4 mm de media en todas las épocas (p95 de 20–21 mm) y 1,8° de rotación.
- Prematuras dentro del alcance: `episode_207` (celda 1, −45°) en todas y `episode_127` (celda 6, −45°) desde la 200.
  Paran entre 1,1 y 1,4 s antes, a 34–47 mm de la meta.
- **Las 5 demos fuera del alcance fallan igual en todas las épocas.** No paran `episode_27` (9·180), `episode_47` ni
  `episode_157` (8·180), y paran antes `episode_107` (6·−90) y `episode_117` (9·180). Es un límite de los datos, no de
  la época: por eso se separan al comparar.

**Calibración del auto-stop con las 18 demos dentro del alcance** (`replay_reach_e125/` y `replay_reach_e200/`):
- En 15 de las 16 combinaciones umbral × paciencia, la 125 iguala o mejora a la 200 en tasa de parada o en prematuras.
- Con la 125:
  - 0,60 × 5, el valor actual de la Jetson: para 18/18, con 1 prematura, +0,15 s de demora y 17,9 mm;
  - 0,50 × 10: acerca la parada a 14,4 mm, también con 18/18 y 1 prematura, pero con +0,35 s;
  - con umbral 0,80, o con paciencia 10 y umbral ≥ 0,60, una demo deja de parar (0,94). Ese es el fallo peligroso.
- **Se deja 0,60 × 5.**

**Lazo cerrado ROS 2 simulado** (`tools/xarm5/check_policy_closed_loop_sim.py`, `episode_7`, carpeta
`closed_loop_e125/`): coseno de desplazamiento 0,996, 0 rechazos del puente, auto-stop neuronal activado y 20,0 Hz de
comandos (intervalo mediano 50 ms, p95 88 ms y máximo 107 ms). Corrió aislado (`ROS_LOCALHOST_ONLY=1`, dominio 77). El robot recorre el 72 % del desplazamiento de la demo: la prueba reproduce el video a la velocidad de la demo y el puente simulado limita a 0,05 m/s. Con v7 daba 76 % y 87 %, y ese modelo sí llegó en el robot: es una prueba de integración y de dirección, no de llegada.

## 7. Época elegida: 125

- **Por qué la 125:**
  - tiene el F1 del done más alto de la corrida (0,761, con recall 0,69). No reconocer el final fue el fallo
    principal de v7 en el robot;
  - en la ruta de la Jetson para en las 18 demos alcanzables, con la menor cantidad de prematuras y el menor p90 y
    máximo entre la parada y la meta;
  - de las que siempre paran, es la que menos memoriza: pérdida de denoising de validación de 0,0285, frente a
    0,0435 en la 200;
  - en FDE pierde solo 0,36 mm (2 %) frente a la mejor, que es la 400.
- **Cautelas:**
  - Entre la 125 y la 200 la diferencia es de una demo en 18 y de 0,02 en F1. Es un desempate razonado hacia el fallo
    conocido y hacia la parada segura (parar antes es seguro; no parar, no), no una certeza.
  - La reproducción usa teacher forcing: las imágenes no cambian con lo que hace la política. El lazo cerrado de
    verdad solo se mide en el robot.
  - La mediana entre la parada y la meta (17,9 mm) es peor que la de v7 (~8 mm), pero v7 se validó con 8 demos y la
    validación de v8 es más difícil: 9 celdas × 6 orientaciones.
- **Lección:** con 207 demos, más épocas no sirvieron. La meseta llegó hacia la época 65 y la mejor fue la 125 (~166
  mil pasos), el 31 % de la corrida. La corrida larga sirvió para medirlo: "más épocas" no es una receta.
- **Informe final:** `final_report/final_model_report.png` (en inglés, para el paper) y `final_report/MODEL_CARD.md`.
- **Siguiente paso** (con el OK del usuario): copiar `checkpoints/epoch_125` a `deploy/jetson/model/`, sincronizar el
  puente en la Jetson y reconstruir la imagen. El ensayo en el robot, solo con un pedido explícito para cada acción.

## 8. Análisis a fondo y comparación con v7 (2026-11-28)

Herramienta: `tools/xarm5/analyze_policy_results.py`. Figuras, `results.json` y la guía de divulgación con las leyendas
para el artículo están en `experiments/v8_policy_results/`.
- Usa las ventanas de las 23 demos de validación con 5 pasos DDIM, como la Jetson.
- Los IC del 95 % son bootstrap por demo.
- Usa `replay_policy_offline.py`, que ahora tiene `--save-traces` y `--seed`.

- **Dónde aporta la política (fig. 2):**
  - Solo le gana a la velocidad constante en el medio segundo antes de arrancar, cuando anticipa hacia dónde ir:
    16 mm, contra 21 mm de la velocidad constante y 25 mm de quedarse quieto.
  - En pleno movimiento la velocidad constante es mejor (11–13 mm contra ~22), y después de la llegada también (~5
    contra 7–8 mm).
  - Con imágenes de otra demo el error se duplica: usa la visión todo el tiempo.
  - Mientras la mano todavía está quieta (−1 a −0,6 s), ya predice algo de movimiento y es peor que las líneas base.
- **Decisiones (fig. 3):**
  - Dirección desde el reposo: 50 % [36–67], contra 22 % [9–34] de la dirección media y 13 % con imágenes de otra demo.
  - La señal de término cruza el umbral de 0,6 unos 0,1 s después de la llegada en las 18 demos alcanzables. En las 5
    fuera del alcance no pasa de ~0,4.
- **Ruta de la Jetson con 3 semillas (fig. 4):**
  - Dentro del alcance para 18/18 en las tres, con 1, 2 y 1 prematuras.
  - Parada → meta: mediana 17,9 / 14,6 / 15,7 mm, p90 33 / 29 / 31 y máximo 39 / 51 / 44.
  - Solo `episode_37` cambia de resultado entre semillas (para, prematura, para).
  - Orientación en la parada: mediana de 1,4–1,7° por grupo y máximo de 5,6°.
- **Herramienta girada, el fallo de v7 en el robot:** a ±90° paran 4/4 y a 180°, 3/3, con 12 mm de mediana.
- **El v7 desplegado sobre las mismas demos:**
  - Dentro del alcance para en 7 de 18 y en 11 nunca para (0/4 a ±90°).
  - F1 del done por ventana: 0,26 [0,08–0,42], contra 0,76 [0,61–0,86] de v8. Dirección desde el reposo: 40 % [28–56].
  - Cautela: v7 se entrenó con la extrínseca vieja y con otra definición del done, así que solo se comparan las
    decisiones. Que nunca pare no depende de eso: cada demo termina con ~2,5 s de quietud sobre la herramienta.
- **Lazo cerrado simulado:** también con `episode_137` (180°) y `episode_87` (celda 9 a 90°). 0 rechazos del puente,
  auto-stop y 20 Hz. Recorre el 83 % y el 67 % de la demo, porque la prueba no mide la llegada.
- **Suavidad:** el p95 del paso entre comandos es de 6,0 mm (12 cm/s), contra 4,3 mm de la demo. Lo absorben el
  suavizador de 1,5 Hz y el límite de velocidad del puente.
- **Errores de figura encontrados al revisarlas como lector:**
  - Una banda de n = 5 del mismo color parecía la incertidumbre de la curva principal.
  - Las demos que nunca paran parecían buenas, porque su distancia se mide al final de la demo. Ahora van rayadas o
    marcadas y fuera de la mediana.
  - En el informe del modelo faltaba la línea base exigente.

## 9. ¿Listo para la Jetson? (2026-11-28)

- **Modelo: listo y verificado offline.**
  - `config.json` es idéntico al de v7: misma arquitectura, así que la latencia medida (~69 ms con CUDA Graph y 5
    pasos) debería mantenerse.
  - Mismos parámetros de la Jetson (auto-stop 0,6 × 5, `cv2_area`, hemisferio `auto`).
  - La cámara usa el mismo YAML que la recolección.
- **Paquete:** `visuomotor_core/outputs/train_real_v8x5_relative_ee_e400/deploy_package/`, con los pasos en
  `DEPLOY_STEPS.md`.
  - Pesos con permisos 644 y `SHA256SUMS` (en el checkpoint están en 600).
  - `config.json`, `training_meta.json` y `MODEL_CARD.md`.
  - El informe y la vista de HOME3 de v8.
  - `deploy/jetson/model/` sigue con v7 hasta el OK del usuario.
- **Pendiente en la Jetson:**
  - `git pull`: la caja 0,70 / ±0,35 y el alcance al 97 % vienen del YAML montado;
  - reconstruir la imagen: el código del puente para ±177° con `clamp_yaw_near` (commit cc8e6ca) va dentro;
  - copiar los pesos y la vista de HOME3, y comparar la vista antes de armar;
  - medir la latencia;
  - ensayar primero en dry-run y después a 5 cm/s.
- **Sin medir hasta tener el robot:** la tasa de éxito real por categoría, que es la cifra central de todos los papers
  de `bio/`, y la latencia del modelo nuevo en la Jetson.

## 10. En el robot (2026-11-30)

- **Despliegue:** época 125 en la Jetson (`/ros_ws/model`, sha256 `a8beb9a…`), con la imagen reconstruida ese día.
- **Resultado:** **6/6** paradas automáticas sobre la herramienta (IC de Wilson al 95 %: 61–100 %): c5 0, c8 +90 y
  c2 ±90, en flujo normal y en flujo rápido.
  - Con la herramienta a ±90° la muñeca giró hacia el lado correcto.
  - Paradas a 26,6–32,9 s (v7: 21,4–32,0 s). El v8 arranca más despacio (17 mm en los primeros 3 s, frente a
    61 mm del v7).
  - Done máximo ~0,80; el auto-stop es 0,60 × 5.
- **El v7, en la misma sesión:** 6/7. Falló c7 (lejos a la izquierda): fue hacia la derecha con el done en
  0,003, y el usuario lo paró con la parada de emergencia. Es el mismo patrón del 2026-11-23: falla fuera de las
  zonas de sus demos.
- **Sin probar con el v8:** las celdas laterales (1, 3, 4, 6, 7 y 9), 180° y c7.
- **Detalle:** `experiments/xarm5_real_trials/2026-11-30/NOTES.md`.
