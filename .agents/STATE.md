# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2026-12-03.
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

- **CBM (codebase-memory-mcp 0.12.1, MCP local de este repo):** indexado el 2026-12-02 en modo `full` (440 de los
  1.467 archivos de git; 7.277 nodos y 18.960 aristas); el vigilante lo refresca solo. Qué entra y por qué:
  `.cbmignore` y `.codebase-memory.json`. Decisiones de AGENTS, §3, §5 y los conocimientos 16–20 en el ADR
  (`manage_adr`; copia versionada en `.codebase-memory/adr.md`), con el mapa de programas por etapa en su §12. Segundo
  proyecto: `robo_imitate_isaac` (scripts de Isaac Sim en robo_imitate). Los PDF de `bio/` quedan fuera.
- **En el PC, solo el contenedor `visuomotor_ros2`, encendido y sin procesos** (se arrancó el 2026-12-02 para las
  pruebas). En la Jetson, quizá siga abierto el puente del usuario en su terminal (desarmado). La cámara y
  el servidor de política quedaron detenidos el 2026-11-30 a las 13:04.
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

- **En la Jetson (desde el 2026-11-30):**
  - **Modelos:** `/ros_ws/model` = v8, época 125 de `train_real_v8x5_relative_ee_e400` (`deploy/jetson/model/`), y
    `/ros_ws/model_v7` = v7, época 200 (`deploy/jetson/model_v7/`).
  - **Imagen:** `visuomotor_jetson:realsense`, reconstruida el 2026-11-30. Respaldo: `visuomotor_jetson:realsense-2026-11-23`.
  - **Repo:** `/home/hackbrian/visuomotor_ros2`, actualizado con `git bundle` porque desde `ssh` no puede leer GitHub.
  - **Ensayo del 2026-11-30:** v8 **8/8** en condición estándar (IC 68–100 %; c5 0, c8 +90, c2 ±90, c8 0) y 8/10 con todos
    (17 y 18: herramienta sostenida a mano, no terminaron); v7 6/7 (falló c7).
    - El flujo rápido funciona: de la orden a la primera acción, 32–34 s frente a 52–56 s.
    - Detalle: `experiments/xarm5_real_trials/2026-11-30/NOTES.md`.
  - **Ensayo del v7 del 2026-11-23:** 9/14. Falla con la herramienta girada y junto a la base.
- **Validación offline del v8** (época 125; detalle en `.agents/knowledge/20_v8_training.md` §6–10 y `final_report/`):
  - elegida por comportamiento (F1 del done 0,761, el máximo de la corrida), no por la pérdida, que sube desde la época 10;
  - ruta de la Jetson offline: para en 18/18 demos alcanzables (1 prematura; parada → meta, mediana 17,9 mm); el v7, 7/18;
  - pierde con la velocidad constante en el promedio (FDE 13,0 mm): su valor está en decidir hacia dónde arrancar y cuándo parar.

## 4. Pendientes, en orden

- **Pendientes hallados en la revisión del 2026-12-02 (decide el usuario):**
  - los scripts que corre Isaac Sim (`robo_imitate/xarm_bringup/isaac/headless_autorun.py`, `run_headless_stage.py`,
    `tools/`) no están versionados, y el daemon prefiere esa copia, distinta de `tools/sim/run_headless_stage.py`;
  - git ignora `docker_ros2.sh` (crea el contenedor `visuomotor_ros2`) y `patch_dataset_done_flag.py`;
  - Suite (2026-12-02, con Free-Drive): 268 + 3 saltadas. `test_vo_collector_node_sim.py` falla a veces en la suite
    completa (una prueba distinta en cada corrida; solas pasan 3/3; el archivo no cambió): carrera de tiempo previa.
    El reprocesado real de RTAB-Map va a 0,5x (`vio_measurement.yaml`): con la PC cargada pierde cuadros (141/255
    medidos); revisar `pairs` antes de usar un resultado.
- **DATASET ÚNICO (2026-12-06): `datasets/demonstrations_real_v8v9fd_xarm5.zarr`** (derivado; lo rehace
  `tools/xarm5/make_combined_training_set.sh`).
  - **Contenido:** 469 demos y 165 978 cuadros: v8 230 (copia congelada 11-27), v9 204 y Free-Drive 35.
  - **Arrays:** los de siempre más `depth` (256², mm) y `cam_pose_base`; lote de nubes `_geom.zarr`.
  - **Validación:** 48 demos (23 de v8 + 20 de v9 + 5 de Free-Drive) en `_val_episodes.json`.
  - **Congelado:** `_2026-12-06` (+ `_geom`).
  - **Evaluación:** `datasets/evaluations_real_v8v9fd_xarm5/`, con alturas de la herramienta de 0 a ~47 cm sobre la mesa base.
  - **Decisiones:**
    - Free-Drive con `--image-tolerance-s 0.05 --max-camera-gap-s 0.35`, desfase −0,0447 s (usuario);
    - v9 con `V8_REPORT_ARGS="--min-start-end-m 0.10"`: las demos altas recorren 16–25 cm;
    - alcance relajado solo para la auditoría (`xarm5_dataset_audit_relaxed.yaml`).
  - **Mesa elevada (+10,4 cm):** Free-Drive 0028–0038 y v9 en 7 bloques (`experiments/support_raise/v9_labels_final.json`,
    detector del borde amarillo + mayoría de 9). Las z de v9 se corrigen +0,104 m en las elevadas.
  - **Pendiente:** el usuario revisa a ojo `v9_start_views_all.jpg`. Hay un desfase común de ~1,5 cm (profundidad/extrínseca/mesa), documentado.
  - **Crudos de Free-Drive** en el PC (`datasets/raw_freedrive/`): ya copiados.
- **COLA DE ENTRENAMIENTOS (lanzada el 2026-12-06 08:50, usuario):** `tools/run_training_queue.sh experiments/training_queues/queue_2026-12-06_T1_T3_T6.txt`
  (proceso del host; registro en `visuomotor_core/outputs/training_queue.log`).
  - **Secuencia:** espera T1 → T3 = R2 (`train_real_v8v9fd_R2_relative_ee_e150`) → prueba corta R2 + 5b a lote 64 → T6 = R2 + 5b (`train_real_v8v9fd_R2_5b_relative_ee_e150`), ~20 h cada uno.
  - **Para cancelar lo que falta:** `touch visuomotor_core/outputs/QUEUE_STOP`.
  - **Hecho mientras entrenaba T1, con la VRAM controlada:**
    - `colcon build --symlink-install`;
    - prueba de humo con tope de VRAM (25 %), lote 16: R2 1,43 GB y R2 + 5b 1,72 GB (+0,29 GB; ~+1,1 GB a lote 64);
    - lazo cerrado simulado de R1 época 65 (`experiments/closed_loop_sim/`): episodios 7, 256 y 468, con 0 rechazos, 0 errores, auto-stop y 20 Hz.
  - **Pendiente:** latencia en la Jetson (PC fuera de la red del laboratorio).
- **5b implementado (2026-12-06, `25a5ce0`):** la nube de puntos como ENTRADA (`--point_cloud_input`). Diseño en `docs/plans/diseno_5b_nube_entrada.md`, con §11 sobre la implementación.
  - **Cómo es:** nube egocéntrica sin pose; `geometry/pointcloud.py` compartido entre el dataset y `policy_node`; codificador tipo DP3. La condición de T6 (R2 + 5b) es de 276 D.
  - **Abandono de la nube:** por muestra 0,15 y por cuadro 0,05.
  - **Compatibilidad:** e125 y v7 dan idéntico; pytest 386 passed.
  - **Pendiente:**
    - prueba de humo en GPU, cuando termine T1;
    - `colcon build` antes de `check_policy_closed_loop_sim` con un modelo 5b;
    - latencia en la Jetson con `benchmark_jetson.py`.
  - **Orden de los entrenamientos:** T1 → T3 (R2) → T6 (R2 + 5b), cada uno con el OK del usuario.
- **ENTRENANDO (2026-12-06 00:28):** `visuomotor_core/outputs/train_real_v8v9fd_R1_relative_ee_e150` (tmux `train_v8v9fd`).
  - Receta: R1 sin estado (`--state_conditioning none`), `relative_ee`, EMA, color jitter y 150 épocas, con evaluación cada 5.
  - 2303 pasos por época; fin estimado el 2026-12-06 entre ~17 y 22 h.
  - **Después:** elegir la época por conducta, compararla con e125 en las 23 de v8 + v9 / Free-Drive y, si pasa, ensayo en el robot. Luego T2 = R1 + 5a con `--aux_geometry_root` (bajar λ a ~0,1–0,2).
- **Siguiente (2026-12-03): herramienta a otras alturas y seguimiento.** Plan: `docs/plans/plan_generalizacion_altura.md`
  (Free-Drive + v8; R1 sin estado / R1+5a / R2 dropout de z / R0). Profundidad: 5a elegida (LEAP); 5b de respaldo.
  - **Hallazgo:** e125 ya se entrenó con `proprio_dropout 0.15` (todo el estado crudo en 0, sin indicador). R0 «como hoy» lo incluye; R2 = R0 + dropout de z.
  - **F0, en curso desde el 2026-12-03 (sin commit):**
    - **4) Barrido de reactividad offline:** `tools/xarm5/sweep_temporal_ensemble.py` → `experiments/reactivity_sweep/e125_v8val`. Corrida completa relanzada el 2026-12-05; las 3 comprobaciones de exactitud pasan.
    - **3a) Objetivos de 5a para v8:** `tools/xarm5/build_geometry_targets.py` + `geometry_targets_params.yaml`, con QC en `datasets/evaluations_real_v8_xarm5/geometry_targets/`. LISTOS en `datasets/demonstrations_real_v8_xarm5_2026-11-27_geom.zarr` (5,2 GB). El sesgo de altura de +22 mm de las poses de v8 se aceptó (usuario, 2026-12-05): ArUco medidos de 49,9 mm frente a 51,2/50,6 en `table_markers.yaml`; conocimiento 19 §10.
    - **3b) Modelo** (modos del estado, decodificador, Chamfer, regresión de e125, humo): el encargo está en `docs/plans/plan_generalizacion_altura_f0_modelo.md`, sin lanzar. Va DESPUÉS del barrido, porque los dos tocan `diffusion_policy.py`.

1. **Más ensayos del v8** con la skill `xarm5-real-robot-trials`, siempre con un pedido explícito por movimiento:
   - celdas laterales (1, 3, 4, 6, 7, 9), en especial c7, donde falló el v7;
   - 180°, sin probar las 6 combinaciones sin final alcanzable.
   - El tope de J1 de `home` ya es 1,2 rad (`388c8d6`).
   - **Decisión pendiente del usuario:** dejar `gripper_type: "none"` permanente en `xarm5_real_params.yaml` (no hay
     pinza). Hasta entonces, el puente se lanza con `gripper_type:=none`.
   - **Mejoras propuestas, sin aprobar:** recortar la sobrecarga que queda en el flujo rápido (~24 s de chequeo y
     copia, ~7 s para armar); que `bridge-start` o el chequeo previo detecten dos puentes; revisar los falsos
     negativos de la vista final en `real_trial_metrics.py`.
2. **Ensayo en el xArm5:** solo con un pedido explícito del usuario para cada acción y con el usuario en la parada de
   emergencia. Herramientas: `run_trial_fast.sh` (flujo rápido) o `run_trial.sh` (normal). El piso del vigilante (brida a z ≥ 0,15 m) es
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
  - Pitido antes de cada movimiento (los scripts lo hacen).
  - Un solo responsable del puente por sesión.
  - No hay pinza: `gripper_type:=none`.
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
- **Free-Drive:** `docs/xarm5_free_drive/README.md`, conocimiento 21 y skill `xarm5-free-drive-collection`.
- **Curación de v7 y acciones relativas:** `.agents/knowledge/17_real_vio_dataset_curation_and_relative_actions.md`.
- **DROID-SLAM:** `.agents/knowledge/18_vio_estimator_selection_droid_slam.md` y la skill `droid-slam-offline-vio`.
- **Lecciones y errores:** `context.md`.
- **Decisiones resumidas (ADR de CBM):** `.codebase-memory/adr.md`; si discrepa con las fuentes, mandan las fuentes.

## 7. Retomar en 2 minutos

1. `git log --oneline -8` y `git status`, en el host.
2. `tmux ls` y `docker ps`: ¿corre algo? Para un entrenamiento, el monitor es el comando 50 de AGENTS §7.
3. Leer el §4 y la última instrucción del usuario. Si no está escrita aquí, preguntarla antes de actuar.
