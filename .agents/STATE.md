# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2026-11-29.
>
> **Para qué sirve:** retomar el trabajo sin depender de la memoria del agente (compactación del contexto, sesión
> nueva u otro agente). En Claude Code, un hook `SessionStart` lo vuelve a cargar al iniciar, al reanudar y tras cada
> compactación (`.claude/settings.json`).
>
> **Qué no es:** no reemplaza las reglas (`AGENTS.md`) ni el detalle (`.agents/knowledge/`, `context.md`).
>
> **Mantenimiento:** corto, ≤ 150 líneas. Se reescribe lo superado en vez de acumular historia. Protocolo: skill
> `update-knowledge`, paso 0.

## 1. Qué corre ahora

- **Nada.** El entrenamiento de v8 terminó el 2026-11-28 a las 11:41 (−03): 400 épocas en 26 h 17 min, sin errores.
  La sesión tmux `train_v8` ya no hace falta (`tmux kill-session -t train_v8`).
- **Cámara y recolector:** cerrados desde el 2026-11-26.

## 2. Datasets (niveles de AGENTS §2.3)

| Nivel | Dataset | Estado |
|---|---|---|
| Crudo | `datasets/demonstrations_real_v8.zarr` + `datasets/raw_bags/demonstrations_real_v8/` | 252 episodios (0–251) en 2 sesiones. Solo crece |
| Derivado | `datasets/demonstrations_real_v8_xarm5.zarr` | Armado v3: 230 demos, 95 429 frames, poses de DROID. Lo rehace `tools/xarm5/make_v8_training_set.sh` |
| Funcional | `datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr` | Copia congelada, solo lectura. Entrenó `train_real_v8x5_relative_ee_e400` |
| Funcional | `datasets/demonstrations_real_v7_xarm5_v2.zarr` | Entrenó el modelo desplegado. Para mezclar con v8 usar `v7_xarm5_v3` (extrínseca medida) |

- **Pendientes de repetir (REPETIR), sin marcar:** `episode_237`, `episode_248` y `episode_249`, todas a 180°. Quedan
  fuera del entrenamiento solas. Marcarlas como descartadas requiere el OK del usuario.
- **Veredicto: ENTRENABLE** (`datasets/evaluations_real_v8_xarm5/README.md`). Límite geométrico: 6 combinaciones
  celda × orientación no tienen un final alcanzable (4·180, 7·+90, 7·180, 8·180, 9·−90 y 9·180). El 21 % de los
  frames pasa el alcance del puente.

## 3. Modelos

- **En la Jetson, hasta el lunes 2026-11-30:** v7, época 200 de `visuomotor_core/outputs/train_real_v7x5v2_relative_ee_e300`.
  - Ensayo real del 2026-11-23: 9/14 llegaron y se detuvieron solos.
  - Falla con la herramienta girada y junto a la base.
  - En el repo quedó en `deploy/jetson/model_v7/`, montado en `/ros_ws/model_v7`.
- **Para el ensayo del lunes** (OK del usuario, 2026-11-29): época **125** de
  `visuomotor_core/outputs/train_real_v8x5_relative_ee_e400`, ya copiada en `deploy/jetson/model/` (sha256 en
  `SHA256SUMS`). Detalle en `.agents/knowledge/20_v8_training.md` §6–9.
  - Datos: la copia congelada del 2026-11-27, con 207 demos de entrenamiento y 23 de validación (por episodio).
  - Receta: `relative_ee`, EMA y `color_jitter`; 400 épocas, con checkpoint y evaluación cada 5.
  - Validación: ADE 10,0 mm, ADE ejecutado 6,0, FDE 17,4, rotación 1,71° y F1 del done 0,761, el máximo de la
    corrida. Con imágenes cruzadas el FDE sube un 67 %: usa la imagen.
  - Ruta de la Jetson offline, con el auto-stop de `jetson_policy_params.yaml` (0,60 × 5), en las 18 demos de
    validación dentro del alcance: para 18/18, con 1 prematura. Parada → meta: mediana 17,9 mm, p90 32,6, máx 38,9.
    Las 5 fuera del alcance fallan igual en todas las épocas (3 no paran y 2 paran antes).
  - Lazo cerrado ROS 2 simulado (`episode_7`; también `episode_87`, celda 9, y `episode_137`, herramienta a 180°):
    0 rechazos del puente, auto-stop, 20 Hz. Recorre el 67–83 % de la demo porque la prueba reproduce el video a su
    velocidad con el puente a 0,05 m/s (v7: 76–87 %, y llegó en el robot): es una prueba de integración y de
    dirección, no de llegada.
  - Contra el v7 desplegado, sobre las mismas 18 demos alcanzables: v8 para 18/18 en 3 semillas; v7, 7/18 (0/4 a
    ±90°), con F1 del done por ventana 0,26 frente a 0,76. La política solo le gana a la velocidad constante antes de
    arrancar: su valor está en las decisiones. Análisis y figuras para divulgar: `experiments/v8_policy_results/`.
  - Por qué no la 400: las épocas extra solo bajaron el FDE 0,4 mm y empeoraron las decisiones que dependen de la
    imagen (dirección desde el reposo 52 % → 43 %; F1 del done 0,761 → 0,716). La pérdida de denoising de validación
    sube desde la época 10: memoriza. Entre la 125 y la 200 la diferencia es de una demo en 18: es un desempate
    razonado, no una certeza.
  - Sigue perdiendo con la velocidad constante en los promedios (FDE 13,0 mm). Su valor está en arrancar hacia la
    herramienta y detenerse, y eso solo se comprueba de verdad en el robot.
  - Informe final: `final_report/` (figura y `MODEL_CARD.md`). Lo genera `tools/xarm5/report_real_model.py` al elegir
    la época, no `train.py` (AGENTS §7, comando 51). Otras gráficas: `losses/`, `evaluation/`, `convergence/`,
    `baseline_diagnostics_e100-400/`, `replay_e<N>/`, `replay_reach_e125/` y `closed_loop_e125/`.

## 4. Pendientes, en orden

1. **Lunes 2026-11-30: desplegar el v8 y probar el flujo rápido en la Jetson.** Pasos en `deploy/jetson/README.md`,
   «Modelo v8 (época 125) y ensayos rápidos»:
   - antes de reconstruir, `docker tag` de la imagen que funcionó;
   - después `git pull`, los pesos del v7 a `model_v7/` y `scp` del v8;
   - reconstruir la imagen, que trae el puente a ±177° con `clamp_yaw_near` y el `policy_node` nuevo;
   - entre intentos, `run_trial_fast.sh home` (vale para los dos flujos);
   - **flujo rápido** (`run_trial_fast.sh`): SIN PROBAR en la Jetson. Mirar la línea `Arranque:` y el tiempo hasta la
     primera acción. Si falla, volver a `run_trial.sh`, el flujo del 2026-11-23;
   - el auto-stop se queda en 0,60 × 5. Probar despacio los bordes nuevos de la caja y no probar las 6 combinaciones
     sin final alcanzable.
   - **decisión pendiente (tope de J1 de `go_home3`):** rechaza la vuelta si la base debe girar > 0,5 rad, y en las
     celdas laterales las demos v8 terminan hasta a 0,9 rad. Propuesta: `max_home_joint_delta_rad[0]` a 1,2 rad
     (sigue frenando los giros de 2π; el YAML se lee del repo de la Jetson, sin reconstruir). Sin el cambio, empezar
     por las celdas 2, 5 y 8.
2. **Ensayo en el xArm5:** solo con un pedido explícito del usuario para cada acción y con el usuario en la parada de
   emergencia. Herramienta: `tools/xarm5/real_trials/run_trial.sh`. El piso del vigilante (brida a z ≥ 0,15 m) es
   obligatorio. No probar las 6 combinaciones sin final alcanzable.
3. **Regrabación (opcional):**
   - ~25–30 demos con el final en diagonal desde más cerca del robot, para las 6 combinaciones inalcanzables;
   - las 3 REPETIR.
   - Procedimiento: skill `v8-handheld-demo-collection`.
4. **Ablación para el paper:** las 230 demos contra solo las factibles (137, con ≤ 5 % de frames fuera del alcance).
   Un entrenamiento pesado a la vez. Con lo visto, bastan ~166 mil pasos (la época 125 de esta corrida).
5. **Próxima sesión con el robot:** grabar también infra1/infra2 (con el emisor apagado) y calibrar con Kalibr, para
   probar VIO estéreo-inercial.

## 5. Reglas del usuario vigentes (además de AGENTS.md)

- **Brazo:** nunca mover ni armar el xArm5 sin un pedido explícito para ESA acción. "Continúa" no basta.
- **Entrenamiento:** uno pesado a la vez. Hay 31 GB de RAM, y tres a la vez cerraron la sesión gráfica.
  - Usar `--num_workers 6 --prefetch_factor 2 --max_rss_gb 12`.
- **Créditos (2026-11-27):** en esperas largas, como un entrenamiento, dejar una espera silenciosa que avise una sola
  vez (al terminar o si falla), no un monitor que despierte al agente en cada evaluación. El usuario mira el avance
  en tmux.
- **Agentes (2026-11-29):** todo el razonamiento es del principal, Opus (última versión): entender el pedido,
  diagnosticar, diseñar, decidir, analizar resultados con espíritu crítico y revisar. Además valida y hace git.
  - Delega la exploración en el subagente `lector` (Haiku, solo lectura).
  - Delega la programación en el subagente `programador` (Sonnet, prueba en el contenedor y no hace git).
  - Están definidos en `.claude/agents/`.
- **Git:** commit y push directo a `main`; una rama solo para resolver merges. Git solo en el host, nunca en el contenedor.
- **Sin atribución a IA (2026-11-29):**
  - Nada de `Co-Authored-By`, "Generated with…" ni nombres de modelos como autor en commits, PRs ni documentación.
  - En LaTeX (`.tex`) y en sus PDF está **estrictamente prohibido**.
  - En Claude Code se aplica con `attribution` vacío en `.claude/settings.json`.
- **Datos:**
  - Lo que no se usa o es de prueba se borra, pero dejando registro (informe, conocimiento y memoria).
  - Antes de borrar una copia congelada, comprobar que ningún `training_meta.json` la nombra.
  - Nunca se borran los experimentos de VIO (`datasets/vio_bags`, `datasets/vio_frames`, `replay*`), porque son para el paper.
- **Recolección:**
  - La voz dice la meta oficial de la sesión que fija el usuario (`V8_GOAL`).
  - El crudo v8 se acumula entre días, y así se le explica al usuario al empezar.
- **Alcance:** el xArm5 llega a 700 mm (±0,47 m laterales a la altura de la tarea), lo que no es lo mismo que la caja
  del puente. Siempre se dan las dos cifras, y la caja la decide el usuario.
- **Respaldo:** `/mnt/wdc/backup_bc/respaldo`, verificado por SHA-256. Copiar con rsync, no con Thunar.
- **Diapositivas INFONOR:**
  - Se editan solo en `presentacion_infonor2026/` y se compilan solo cuando el usuario lo pide.
  - Términos técnicos en inglés y tono académico; nunca "esta tesis".
- **Comunicación:** en español, técnica y concisa. Nunca dar el mejor caso como certificación: dar la distribución
  (mediana, p90 y máximo).

## 6. Dónde está el detalle

- **v8 de punta a punta:** `.agents/knowledge/19_v8_handheld_dataset_pipeline.md` (§1–9).
  - Métricas y revisión: `datasets/evaluations_real_v8_xarm5/README.md`.
- **Entrenamiento v8 y elección de la época:** `.agents/knowledge/20_v8_training.md` y el `README.md` de su carpeta
  de salida.
- **Recolección a mano (procedimiento que funcionó):** `.agents/skills/v8-handheld-demo-collection/SKILL.md`.
- **Ensayos en el robot (de punta a punta, con argumentos):** skill `.agents/skills/xarm5-real-robot-trials/SKILL.md`, invocable en Claude Code como `/xarm5-real-robot-trials`.
- **xArm5 real:** `.agents/knowledge/16_xarm5_real_hardware_bringup.md`.
- **Curación de v7 y acciones relativas:** `.agents/knowledge/17_real_vio_dataset_curation_and_relative_actions.md`.
- **DROID-SLAM:** `.agents/knowledge/18_vio_estimator_selection_droid_slam.md` y la skill `droid-slam-offline-vio`.
- **Lecciones y errores:** `context.md`.

## 7. Retomar en 2 minutos

1. `git log --oneline -8` y `git status`, en el host.
2. `tmux ls` y `docker ps`: ¿corre algo? Para un entrenamiento, el monitor es el comando 50 de AGENTS §7.
3. Leer el §4 y la última instrucción del usuario. Si no está escrita aquí, preguntarla antes de actuar.
