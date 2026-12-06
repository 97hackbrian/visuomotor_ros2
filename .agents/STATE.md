# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2026-12-06 10:20.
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

- **T3 = R2 (dropout de z) desde el 2026-12-06 10:13:** `visuomotor_core/outputs/train_real_v8v9fd_R2_relative_ee_e180`
  (tmux con ese nombre), 180 épocas a ~428 s → fin estimado ~09:25 del 7/12.
  - **Plazo duro 09:30 del 7/12 (usuario):** lo vigila `tools/training_switch.sh` (proceso del host; registro
    `visuomotor_core/outputs/training_switch.log`). Crea STOP limpio y la marca `DEADLINE_STOP`, que la cola acepta.
  - **Misma receta que e125 y v7** (lr 1e-4, warmup 500, lote 64, EMA 0,75/0,9999, `relative_ee`, hemisferio `home`,
    color jitter, `proprio_dropout` 0,15, semilla 0) + dropout de z p 0,5 con indicador.
  - **Validación:** la MISMA lista que T1 (`_2026-12-06_val_episodes.json`, 48 demos).
- **Cola:** `tools/run_training_queue.sh experiments/training_queues/queue_2026-12-06b_T3_T6.txt` (registro
  `visuomotor_core/outputs/training_queue.log`): T3 → prueba corta R2+5b (lote 64) → T6 = R2+5b
  (`train_real_v8v9fd_R2_5b_relative_ee_e150`). Cancelar lo que falta: `touch visuomotor_core/outputs/QUEUE_STOP`.
- **T1 = R1, detenido el 2026-12-06 10:12 en la época 80** por la regla del usuario. A las 10:00, en la última hora,
  ADE +0,20 % y FDE +0,15 % frente a un umbral de 1 %: ESTANCADO. En la época 75: ADE 9,26 mm, FDE 16,04, F1 0,80; la
  pérdida de validación sube desde la época 10. Reanudable: `tools/train_with_monitor.sh train_real_v8v9fd_R1_relative_ee_e150 --resume`.
- **Rearmado del dataset único** (`make_combined_training_set.sh --skip-fd-build`, `SUPPORT_LABELS` = toda v9 elevada;
  registro `experiments/combined_builds/final_v8v9fd_v9elev.log`). El lote de nubes va en CPU (4 procesos, porque la
  GPU entrena) y termina ~15:00; después reemplaza el derivado y su `_geom`, con la caja z ampliada a 0,70 m sobre la mesa.
- **Archivo al disco WD (2026-12-06, terminado y verificado):** `/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-06/`. El PC
  pasó de 25 GB libres a 211 GB. Registro: `experiments/dataset_archive/2026-12-06/README.md`. `demonstrations_v7_done_fixed.zarr`
  quedó solo en `/mnt/wdc/backup_bc/respaldo/`.
- **Jetson:** apagada. Para cargar modelos nuevos (modos del estado / 5b) necesita el código actual.

## 2. Datasets (niveles de AGENTS §2.3)

| Nivel | Dataset | Estado |
|---|---|---|
| Crudo | `demonstrations_real_v8.zarr` + `raw_bags/demonstrations_real_v8/` | 252 episodios. Solo crece |
| Crudo | `demonstrations_real_v9.zarr` + `raw_bags/demonstrations_real_v9/` | 226 episodios (2026-12-05), herramienta a otras alturas. **Toda la sesión con la mesa elevada +10,4 cm** (usuario, 2026-12-06) |
| Crudo | `raw_freedrive/demonstrations_freedrive_v1/` | 39 episodios de Free-Drive (pose de los encoders); mesa elevada en 0028–0038 |
| Derivado | `demonstrations_real_v8_xarm5.zarr`, `_v9_xarm5.zarr`, `demonstrations_freedrive_v1_xarm5.zarr` | Entradas del dataset único |
| Derivado | `demonstrations_real_v8v9fd_xarm5.zarr` (+ `_geom`) | Dataset único: 469 demos y 165 978 cuadros (v8 230, v9 204, Free-Drive 35), con `depth` y `cam_pose_base`. Lo rehace `make_combined_training_set.sh` |
| Funcional | `demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr` | **T3 y T6.** Toda v9 con +0,104 m en z (estado, acción y pose de cámara) |
| Funcional | `demonstrations_real_v8v9fd_xarm5_2026-12-06.zarr` | T1 (R1 no usa la z). Etiquetas viejas: 47 demos v9 con la z 10,4 cm baja; **no usar con modelos que reciben z** |
| Funcional | `demonstrations_real_v8_xarm5_2026-11-27.zarr` | Entrenó `train_real_v8x5_relative_ee_e400` (época 125 desplegada) |
| Funcional | `demonstrations_real_v7_xarm5_v2.zarr` | Entrenó el v7 desplegado y es la referencia de `verify_training_dataset.py`. Para mezclar con v8, `v7_xarm5_v3` |

- **Evaluación del dataset rearmado:** `datasets/evaluations_real_v8v9fd_xarm5/` (fig1–fig9; fig9 = TCP en `link_base`
  en X–Z, Y–Z y X–Y, con la mesa base y la plataforma). Los planos medidos llevan el sesgo conocido: mesa base 0,044 m
  frente a ~0,015 m medidos con cinta. Ese sesgo suma los +22 mm de v8 (ArUco) y ~1,5 cm comunes; conocimiento 19 §10.
- **La lista de validación nueva del armado cambia 16 demos v9:** el estrato de altura cambió con la corrección. Para
  comparar T1/T3/T6 se usa la de T1.
- **REPETIR v8, sin marcar:** `episode_237/248/249` (180°). Límite geométrico: 6 combinaciones celda × orientación sin
  final alcanzable.

## 3. Modelos

- **En la Jetson (desde el 2026-11-30):** `/ros_ws/model` = v8 época 125 (`deploy/jetson/model/`) y `/ros_ws/model_v7`
  = v7 época 200. Ensayo del 2026-11-30: v8 8/8 estándar (8/10 con todos), v7 6/7; detalle en
  `experiments/xarm5_real_trials/2026-11-30/NOTES.md`.
- **v8 época 125:** elegida por comportamiento (F1 del done 0,761); conocimiento 20.
- **Archivados al disco (2026-12-06):** las corridas de simulación (`train_*` viejos, `train_500_dataV7_fixed`,
  `dppo_v7_rl_finetuned`, `train_v8_*`) y los pilotos v7 de 40 épocas. `policy_params.yaml` (simulación) y
  `rl_training_params.yaml` apuntan a ellas: restaurarlas con rsync antes de usar la simulación.

## 4. Pendientes, en orden

1. **Tras T3:**
   - elegir la época de T1 (épocas 5–80) y de T3 por comportamiento: reproducción offline con la ruta de la Jetson y
     auto-stop, error de parada por altura, ablación de imagen y comparación con e125 en las 23 de v8 + v9/Free-Drive;
   - lazo cerrado simulado y latencia en la Jetson (`benchmark_jetson.py`) antes de desplegar;
   - ensayo en el robot solo con un pedido explícito por acción.
2. **T2 = R1 + 5a**, con el `_geom` nuevo (caja z 0,70 m) congelado junto al dataset; λ ~0,1–0,2. Otro entrenamiento
   requiere el OK del usuario.
3. **Más ensayos del v8 en el robot** (celdas laterales, c7, 180°), con la skill `xarm5-real-robot-trials`.
4. **Pendientes de la revisión del 2026-12-02 (decide el usuario):** scripts de Isaac Sim sin versionar;
   `docker_ros2.sh` ignorado por git; `test_vo_collector_node_sim.py` falla a veces en la suite completa.
5. **Decisión pendiente:** `gripper_type: "none"` permanente en `xarm5_real_params.yaml` (no hay pinza).
6. **Próxima sesión con el robot:** grabar también infra1/infra2 (emisor apagado) y calibrar con Kalibr.
7. **Plan de alturas:** `docs/plans/plan_generalizacion_altura.md` (T1 R1, T3 R2, T6 R2+5b, T2 R1+5a, T4 R0). 5b,
   la nube como entrada, está implementado (`25a5ce0`; diseño en `docs/plans/diseno_5b_nube_entrada.md`).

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
- **Respaldo y archivo:** `/mnt/wdc/backup_bc/respaldo` (v7_done_fixed y su modelo) y `/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-06/`
  (lo no usado ahora, 2026-12-06). Copiar con rsync o tar y verificar con sha256; nunca con Thunar.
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
