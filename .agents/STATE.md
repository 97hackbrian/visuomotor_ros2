# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2026-12-29, noche (celda real del xArm5 clonada en Isaac Sim y funcionando con el driver oficial;
> trabajo traspasado al escritorio; opción B de DPPO en pausa). Antes, 2026-12-22: escritorio y portátil
> sincronizados; informe y diapositivas de Ciencia de Datos entregados.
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

- **TRASPASO (2026-12-29, noche):** el usuario apagó la portátil. El escritorio termina el ambiente y el escaneo según
  `docs/plans/traspaso_celda_escritorio.md`; al volver, `git pull` en la portátil y paquete del mundo por croc. Sin datos ni
  entrenamiento hasta que el usuario lo pida.
- **EN CURSO: la celda real clonada en Isaac Sim** (`docs/plans/plan_gemelo_digital_celda_xarm5.md`). xArm5 XF1305 + gripper
  AG1011 + D435i en el acople nuevo + base Husky redimensionada + mesa blanca. Objetivo por ahora: solo el mundo tal cual, sin
  validar modelos; después, datos nuevos en simulación y un modelo con la receta de T7. El procesamiento va en `practicas-Disc`.
  - Medidas y fuentes: `tools/sim/celda_xarm5/cell_params.yaml`. CAD y fotos del usuario en `misc/` (privado, nunca a git).
  - **Caja de control virtual** (`tools/sim/celda_xarm5/virtual_control_box.py`): habla el protocolo de la caja real; el driver
    oficial y `xarm5_bridge` la manejan cambiando solo `robot_ip`.
  - `HOME1` bloqueada en el puente con herramienta montada (`homes_blocked_with_tool`).
  - Escaneo de las 5 herramientas con la D435i (el usuario escanea el 2026-12-30 en la portátil): programa `tools/scan/capture/`
    (`run_capture.sh build|replay|camera|scan|join|pdf`; guía en `docs/escaneo_3d/README.md` §5), probado con datos sintéticos:
    TSDF en vivo de 0,18 mm, 3,6 GB de GPU, escala de la profundidad corregida, unión de caras con la pieza de dos lados de 0,17 mm
    (`experiments/escaneo_3d/2026-12-30_captura/`). Falta la cámara real y el refinado desde una sesión real.
    La tarea 7 (mantel y luz) la tiene la portátil: no tocar `build_cell.py`, `build_graph.py` ni `cell_params.yaml` hasta su
    aviso. La 4b (C31 en Isaac) espera por eso.
  - Mundo anterior: respaldo de solo lectura en `~/Documents/isaac_respaldos/isaac_mundo_lite6_2026-12-29`.
  - **Acople v2 a 18°** (decisión del usuario, 2026-12-29; se imprime de nuevo): CAD revisado y cargado en los parámetros.
  - **Mundo con robot listo** en los dos equipos: `celda_xarm5.usda` (`build_robot.py` + `build_cell.py`; física comprobada con
    `check_cell.py`). HOME3 nuevo para la muñeca nueva (`xarm5_wrist_v2_params.yaml`).
  - **F4 hecha en la portátil:** caja de control y tópicos de la D435i dentro del USD; el driver oficial y el puente lo manejan con
    `robot_ip:=127.0.0.5`. Va a 1,3 veces el tiempo real. Uso: `tools/sim/celda_xarm5/README.md`. `check_ros_flow.py` 7/7: llega al
    punto de sujeción de una tijera provisoria (0,24 mm) y cierra el gripper. Gripper pintado como el real (foto del usuario).
  - **Tarea nueva (usuario, 2026-12-29):** aproximarse y cerrar el gripper en el punto de sujeción de la herramienta, sin levantar.
  - En el escritorio: F5, refinado del escaneo medido con datos sintéticos. Un splat en Isaac se mueve con su cuerpo rígido, pero no
    proyecta sombra ni responde a la luz: el resultado principal será la malla con textura.
- **Velocidad de la simulación (a medias, 2026-12-29):** `experiments/rl_sim_v2/speed_probe/2026-12-29/README.md`.
- **RL en simulación v2 (DPPO sobre `train_500_dataV7_fixed`): TERMINADO** (iteración 233, 2026-12-19; informe entregado).
  Todo el detalle, en el conocimiento 26 y en `experiments/rl_sim_v2/eval_v1/analysis_final/`.
  - Test: ID 46/100 frente a 30/100 de la base (Holm p = 0,011); fuera de la zona, sin cambio. En la escena reconstruida de
    v7 la base ya logra 25/30 y DPPO no la mejora.
  - `last/` con `rl_state.pt` está en los dos equipos: se puede reanudar cambiando `TRAIN_DEADLINE` e `ITERATIONS`.
  - Opción B (DPPO desde la base en la escena reconstruida): aprobada el 2026-12-29 y puesta en pausa el mismo día.
  - Se borran con registro cuando el usuario lo pida: `smoke_dppo_v2_20261217`, `smoke2_dppo_v2_20261217`. **No borrar**
    `datasets/_tmp_v7_done_fixed_stride10.zarr`: tiene las acciones y estados completos de v7 (sirve sin el disco WD).
- **Velocidad del mundo anterior (conocimiento 25 §7):** ~0,30× con un paso de física por cuadro. La celda nueva va a 1,3×.
- **`practicas-Disc` (escritorio i9-13900K + RTX 4090, Docker rootless; sesión de Claude por Remote Control):**
  Isaac `isaac-sim-6.0-x11` + `visuomotor_ros2` en el mismo daemon (sin `-u 1000`); Husky en
  `/mnt/datadrive/hackbrian/isaac_assets/husky_standalone_5` (montaje ro, `ISAAC_HUSKY_DIR`). Throughput sin política:
  RTF por instancia ~0,26 con N = 2–3 (gui/nativa ≈ fast/640×360: el render no es el cuello); N = 3 usa 14,9 GB.
  **Se reinició solo el 2026-12-17 20:48 bajo carga** (journal volátil: sin causa confirmada; CPU inestable, ver abajo).
  Topes a mano (se pierden al reiniciar; `tools/sim/host_power_caps.sh`): P-cores 4,5 GHz, RAPL 125/180 W, GPU 350 W.
  **Perfil de energía `power-saver` desde el 2026-12-17 20:32, deliberado** (inestabilidad; no cambiarlo): los núcleos van a
  ~1 GHz bajo carga y la celda del xArm5 corre a RTF 0,46–0,57 (1,3 en la portátil). Puerto 502 para la caja virtual en
  rootless: `/etc/sysctl.d/99-puerto-502.conf` (`ip_unprivileged_port_start=502`, puesto por el usuario el 2026-12-29).
  Git por `git bundle` + croc; latencia de la base con la GPU libre: p50 28,3 ms (`9080c04`).
- **Familia T (offline, cerrada el 2026-12-14):** T1 e35, T3 e35, T4 e40, T5 e40, T6 e40, T2 e30, T7 e30 (la mejor en
  la ruta de la Jetson: fallas 8/7/9 de 48). `experiments/replay_v8v9fd_T*/README.md`; carpetas en `/mnt/wdc/backup_bc/train_dec_v1/`.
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
- **Simulación:** `train_500_dataV7_fixed`, `dppo_v7_rl_finetuned` y `benchmark_comparison` restaurados del WD; el resto, archivado.

## 4. Pendientes, en orden

- **Celda simulada:** tareas en `docs/plans/traspaso_celda_escritorio.md`. Después, con el usuario: escanear las 5 herramientas con la
  D435i en la portátil y los datos nuevos (F6). Antes del robot real: plan §5 y llevar el puente nuevo a la Jetson.
- **Ciencia de Datos: ENTREGADO** (informe y presentación). Detalle: conocimiento 26 y `experiments/rl_sim_v2/`. Menores del mundo
  anterior, sin urgencia: `timeStamp` de `/isaac/joint_states` en `lite6.usda` y `grasped` en su origen.
0. **Evaluación formal en el robot de los 9 modelos: listo en el PC; falta encender la Jetson (J0).** Plan
   pre-registrado `docs/plans/plan_evaluacion_robot_real.md` (§12: olas W1 T7, T1, T3, T4 → W2 T2, T6, T5 → W3 e125,
   T4, v7), programa `experiments/xarm5_real_trials/campaign_2026-12/schedule.csv` (474 intentos), modelos en
   `deploy/jetson/models/<ID>/`. J0: hora, bundle de `main`, `models-sync`, recrear el contenedor, `lab.sh check`;
   después el piloto (latencia, dry-run y 1 intento por modelo). Sin probar en la Jetson: `models-sync`,
   `server-switch` y la captura de profundidad nueva.
1. **Más pruebas de T1/T3 en el robot («otro día»):** T1 frente a T3 en posiciones fijas y escenas con distractores
   (skill `xarm5-real-robot-trials` v0.3, en tmux); después revisar el final de `episode_432/434/454/468`.
2. **Más ensayos del v8 en el robot** (celdas laterales, c7, 180°).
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
