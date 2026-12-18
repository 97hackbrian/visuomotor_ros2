# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2026-12-17 noche (RL en simulación v2: configuración fijada, cadena supervisada lista para `practicas-Disc`; Isaac Sim 6.0 instalado con Docker rootless en `practicas-Disc`, RTX 4090; antes, 2026-12-14: los 7 T empaquetados en `deploy/jetson/models/`, Jetson y robot apagados, falta J0).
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

- **RL en simulación v2 (DPPO sobre `train_500_dataV7_fixed`; empezó el 2026-12-17, en curso, en el portátil `raider`).**
  Pedido: más iteraciones, métricas rigurosas para el informe final y poses fuera de v7. Decisiones del usuario: base
  con código corregido (la corrida vieja `dppo_v7_rl_finetuned` es solo referencia), éxito disperso y región dataset +
  anillo exterior sin que la herramienta caiga de la placa ni quede fuera del alcance.
  - Corrida vieja: KL sobre el límite en 195/195 iteraciones, log-prob saturado, timeout contado como éxito. Sin mejora.
  - Cobertura v7 en `link_base` (667 demos, cierre de pinza): x 0,196–0,313 m, y −0,228–0,273 m, yaw ±180° parejo. La
    placa termina justo en el borde de v7 al frente y a los lados: lo único nuevo factible es la franja hacia la base
    (x 0,13–0,20). Sondas en `experiments/rl_sim_v2/feasibility/2026-12-17/` (bordes, alcance 138/138, visibilidad 374/382).
  - **Recorte de x0:** ±1 no deja ordenar fuera de la caja de acciones de v7; el usuario eligió ±1,8, aplicado SOLO a x
    e y (`clip_sample_range_per_dim`; en z bajaría la brida bajo la placa). Antes: equivalencia en poses ID.
  - **Entorno vs. lazo de v7 (2026-12-17, detalle en el conocimiento 25):** paso de 50 ms sim, cámara nativa
    1280×720 + INTER_AREA, objetivos directo a `/target_frame`, qw ≥ 0, controlador 10/5 + `error_scale` 0,25, reset
    con las juntas a la HOME no volteada, pinza −0,005. Validación: 8/8 reproducciones de v7 agarran y levantan.
  - **Atajo en v7:** el inicio del robot (aleatorio, Halton) está correlacionado con la pose del objeto (r = 0,975 en x y
    0,941 en y): la base puede inferir el objeto desde el estado inicial. Evaluar siempre desde HOME (como octubre) y
    contarlo como limitación del dataset.
  - El portátil admite UNA instancia nativa (dos + política agotan los 8 GB).
  - **Hecho (commits del 2026-12-17 hasta `d1a0d46`):** DPPO + evaluador con CRN y sombra de recorte, poses
    preregistradas v1 (100 test + 30 val por nivel; 38/567 candidatas rechazadas por caída o giro al asentarse),
    chequeo de la pose asentada en el entorno (`spawn_check_*`, `SpawnInvalidError`), regiones `train_v1`
    (id 28 %, ood_near 27 %, ood_far 40 %, franja 5 %), guardado seguro ante cortes (`io_utils.py`, `last` -> `last.old`
    -> `iter_N`, estado cada 10 iteraciones) y supervisor `tools/sim/rl_supervisor.sh` (systemd de usuario, relanza y
    reanuda, cadena `tools/sim/jobs/`: base_test -> `dppo_v7_sim_v2` -> evaluación final de `last/`).
  - **Equivalencia del recorte (29 poses ID val, 8 pasos):** el recorte ±1 no habría cambiado ninguna de 7140 acciones
    (dif. máx. 0). Base 8/29 = 27,6 % (Wilson 14,7–45,7 %); éxitos a 11–78 s sim, fallas a 120 s.
  - **Configuración fijada para la corrida larga** (`rl_training_params.yaml`): recorte x/y 1,8, `n_action_steps` 8,
    150 macro-pasos por entorno e iteración (60 s sim), N = 3 en `practicas-Disc` (mismo N y equipo en el
    entrenamiento y las dos evaluaciones), 300 iteraciones o hasta el 2026-12-19 12:00 -03 (lo que ocurra primero).
  - **Siguiente:** prueba corta del entrenamiento en el portátil (`smoke_dppo_v2_20261217`); con el OK del usuario en
    la sesión de `practicas-Disc`, instalar la unidad (`rl_supervisor.sh install-unit --job tools/sim/jobs/eval_base_test.env`)
    -> resultados por croc -> `analyze_rl_eval.py` -> `informe_final_visuomotor_cd.tex` (sin commitear; marcas `\pend`,
    falta `Newcombe1998Improved` en `references.bib`). **Entrega: 2026-12-20.**
  - Restaurados del WD (sha256 OK, solo lectura): `train_500_dataV7_fixed`, `dppo_v7_rl_finetuned`, `benchmark_comparison`.
    Temporal que se borra con registro: `datasets/_tmp_v7_done_fixed_stride10.zarr`.
- **`practicas-Disc` (escritorio i9-13900K + RTX 4090, Docker rootless; sesión de Claude por Remote Control):**
  Isaac `isaac-sim-6.0-x11` + `visuomotor_ros2` en el mismo daemon (sin `-u 1000`); Husky en
  `/mnt/datadrive/hackbrian/isaac_assets/husky_standalone_5` (montaje ro, `ISAAC_HUSKY_DIR`). Throughput sin política:
  RTF por instancia ~0,26 con N = 2–3 (gui/nativa ≈ fast/640×360: el render no es el cuello); N = 3 usa 14,9 GB.
  **Se reinició solo el 2026-12-17 20:48 bajo carga** (journal volátil: sin causa confirmada; CPU inestable, ver abajo).
  Topes aplicados a mano (se pierden al reiniciar): P-cores 4,5 GHz, RAPL 125/180 W, GPU 350 W; valores previos en
  `/mnt/datadrive/hackbrian/power_caps_prev_2026-12-17.txt`; `tools/sim/host_power_caps.sh print-unit` da la unidad de
  arranque (sudo, decisión del usuario). Git por `git bundle` + croc (allí falta `ssh-add`); su commit local `50b930b`
  (sondas de render/RTF/latencia, montaje Husky) no está subido.
- **Familia T (offline, cerrada el 2026-12-14):** épocas elegidas T1 e35, T3 e35, T4 e40, T5 e40, T6 e40, T2 e30 y T7 e30.
  Fallas s0/s1/s2 en la ruta de la Jetson (48 demos): T7 e30 `8/7/9` (la mejor), T2 e30 `10/11/14`, T4 e40 `10/11/11`,
  T6 e40 `11/12/13`, T5 e40 `12/11/15`. Detalle: `experiments/replay_v8v9fd_T*/README.md` y
  `experiments/autostop_sweep_v8v9fd/README.md`. Carpetas completas y paquetes en `/mnt/wdc/backup_bc/train_dec_v1/`.
- **El escritorio i9-13900K es inestable** (16 de 21 replays en paralelo murieron con SIGSEGV/SIGILL). Un trabajo a la
  vez, 1 hilo de BLAS y `taskset -c 16-31` hasta revisar el CPU (BIOS/Intel Default o RMA).
- **Archivo al WD (2026-12-06):** `/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-06/`
  (`experiments/dataset_archive/2026-12-06/README.md`). `v7_done_fixed` está solo en `respaldo/`.
- **Jetson y robot:** apagados desde el 2026-12-07 (código `951c115`, brazo fuera de HOME3).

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

- Evaluación del dataset único: `datasets/evaluations_real_v8v9fd_xarm5/` (sesgo de los planos medidos: conocimiento 19 §10).
- **REPETIR v8, sin marcar:** `episode_237/248/249` (180°). Límite geométrico: 6 combinaciones sin final alcanzable.

## 3. Modelos

- **En la Jetson (desde el 2026-11-30):** `/ros_ws/model` = v8 época 125 (`deploy/jetson/model/`) y `/ros_ws/model_v7`
  = v7 época 200. Ensayo del 2026-11-30: v8 8/8 estándar (8/10 con todos), v7 6/7; detalle en
  `experiments/xarm5_real_trials/2026-11-30/NOTES.md`.
- **v8 época 125:** elegida por comportamiento (F1 del done 0,761); conocimiento 20.
- **T1 e35 y T3 e35 en el robot (2026-12-07, preliminar):** 8/8 paradas automáticas a la altura de la herramienta; con
  distractores el done cruzó en 19/31 y pasado el done la política sigue bajando (piso 0,15 m obligatorio).
  `experiments/xarm5_real_trials/2026-12-07/NOTES.md`.
- **Simulación:** `train_500_dataV7_fixed`, `dppo_v7_rl_finetuned` y `benchmark_comparison` restaurados del WD (§1);
  el resto de las corridas de simulación sigue archivado.

## 4. Pendientes, en orden

0. **Evaluación formal en el robot de los 9 modelos: listo en el PC; falta encender la Jetson (J0).** Plan
   pre-registrado `docs/plans/plan_evaluacion_robot_real.md` (§12: olas W1 T7, T1, T3, T4 → W2 T2, T6, T5 → W3 e125,
   T4, v7), programa `experiments/xarm5_real_trials/campaign_2026-12/schedule.csv` (474 intentos), modelos en
   `deploy/jetson/models/<ID>/`. J0: hora, bundle de `main`, `models-sync`, recrear el contenedor, `lab.sh check`;
   después el piloto (latencia, dry-run y 1 intento por modelo). Sin probar en la Jetson: `models-sync`,
   `server-switch` y la captura de profundidad nueva.
1. **Más pruebas de T1/T3 en el robot («otro día»):** T1 frente a T3 en posiciones fijas y escenas con distractores
   (skill `xarm5-real-robot-trials` v0.3, en tmux); después revisar el final de `episode_432/434/454/468`.
2. **Más ensayos del v8 en el robot** (celdas laterales, c7, 180°), con la skill `xarm5-real-robot-trials`.
3. **Pendientes de la revisión del 2026-12-02 (decide el usuario):** scripts de Isaac Sim sin versionar;
   `docker_ros2.sh` ignorado por git; `test_vo_collector_node_sim.py` falla a veces en la suite completa.
4. **Decisión pendiente:** `gripper_type: "none"` permanente en `xarm5_real_params.yaml` (no hay pinza).
5. **Próxima sesión con el robot:** grabar también infra1/infra2 (emisor apagado) y calibrar con Kalibr.
6. **Plan de alturas:** `docs/plans/plan_generalizacion_altura.md` (T1 R1, T3 R2, T6 R2+5b, T2 R1+5a, T4 R0). 5b, la
   nube como entrada, está implementado (`25a5ce0`; diseño en `docs/plans/diseno_5b_nube_entrada.md`).

## 5. Reglas del usuario vigentes (además de AGENTS.md)

- **Brazo:** nunca mover ni armar el xArm5 sin un pedido explícito para ESA acción ("Continúa" no basta). Pitido antes
  de cada movimiento (los scripts lo hacen), un solo responsable del puente por sesión y sin pinza (`gripper_type:=none`).
- **Entrenamiento:** uno pesado a la vez. Hay 31 GB de RAM, y tres a la vez cerraron la sesión gráfica.
  - Usar `--num_workers 6 --prefetch_factor 2 --max_rss_gb 12`.
- **Créditos:** en esperas largas, una espera silenciosa que avise una sola vez; el usuario mira el avance en tmux.
- **Agentes (2026-11-29):** el principal razona, decide, revisa, valida y hace git (Opus); delega la exploración en
  `lector` (Haiku) y la programación en `programador` (Sonnet, prueba en el contenedor y no hace git), definidos en
  `.claude/agents/`.
- **Git:** commit y push directo a `main`; una rama solo para resolver merges. Git solo en el host, nunca en el contenedor.
- **Sin atribución a IA (2026-11-29):** nada de `Co-Authored-By`, "Generated with…" ni nombres de modelos como autor
  en commits, PRs, documentación ni LaTeX/PDF; en Claude Code, `attribution` vacío en `.claude/settings.json`.
- **Datos:** lo que no se usa o es de prueba se borra, pero dejando registro (informe, conocimiento y memoria); antes de
  borrar una copia congelada, comprobar que ningún `training_meta.json` la nombra.
  - Nunca se borran los experimentos de VIO (`datasets/vio_bags`, `datasets/vio_frames`, `replay*`), porque son para el paper.
- **Recolección:** la voz dice la meta oficial de la sesión que fija el usuario (`V8_GOAL`); el crudo v8 se acumula
  entre días, y así se le explica al usuario al empezar.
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

- v8: conocimiento 19 y 20, `datasets/evaluations_real_v8_xarm5/README.md`, skill `v8-handheld-demo-collection`.
- Robot: conocimiento 16, skill `xarm5-real-robot-trials`; Free-Drive: conocimiento 21 y skill `xarm5-free-drive-collection`.
- v7 real y acciones relativas: conocimiento 17; DROID-SLAM: conocimiento 18 y skill `droid-slam-offline-vio`.
- RL en simulación: `tools/sim/RL_SIM_README.md`, conocimiento 25 (fidelidad del entorno) y 11, y `experiments/rl_sim_v2/`.
- Lecciones: `context.md`. ADR de CBM: `.codebase-memory/adr.md` (si discrepa con las fuentes, mandan las fuentes).
- Isaac Sim en Docker rootful/rootless: `docker/isaac/README.md`, `README_DOCKER_ROOTLESS.md` y conocimiento 24.

## 7. Retomar en 2 minutos

1. `git log --oneline -8` y `git status`, en el host.
2. `tmux ls` y `docker ps`: ¿corre algo? Para un entrenamiento, el monitor es el comando 50 de AGENTS §7.
3. Leer el §4 y la última instrucción del usuario. Si no está escrita aquí, preguntarla antes de actuar.
