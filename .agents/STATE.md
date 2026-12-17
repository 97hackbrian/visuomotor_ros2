# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2026-12-17 (Isaac Sim 6.0 instalado y verificado con Docker rootless en `practicas-Disc`, contenedor `isaac-sim-6.0-x11` `healthy`; instalador `docker/isaac/` unificado rootful/rootless con X11 por cookie; rootful intacto. Pendiente previo: evaluación en robot de los modelos T, Jetson y robot apagados).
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

- **T2 (R1+5a) y T7 (R0+5a): corridas detenidas por el cuelgue (2026-12-12 noche), evaluación offline terminada y épocas elegidas (2026-12-14).**
  - T2 quedó en la época 110 (checkpoint hasta e100; murió con `free(): corrupted unsorted chunks`) y T7 en la 110
    (checkpoint e110; cuelgue sin mensaje en el límite de la 115). El usuario eligió no reanudar y evaluar lo guardado.
  - Reproducción de la ruta de la Jetson (48 demos, auto-stop 0,60 × 5, semilla 0 en los 21 checkpoints; semillas 1 y 2
    en las ganadoras; 25 replays, todos completos). **Épocas elegidas: T2 e30 y T7 e30.** Fallas s0/s1/s2: T2 e30 =
    `10 / 11 / 14` (parada si para 17,4 / 16,6 / 18,3 mm; e20 y e10 a una falla en s0) y T7 e30 = `8 / 7 / 9`
    (17,4 / 14,1 / 17,9 mm), el T con menos fallas. Registro: `experiments/replay_v8v9fd_T2_T7/README.md` (§7–§9),
    `summary.md`/`summary.json`.
  - **El equipo de escritorio es inestable:** con 2 replays en paralelo murieron 16 de 21 con SIGSEGV/SIGILL. Es un
    i9-13900K (Raptor Lake, la familia con degradación conocida; microcódigo 0x133, BIOS 3201 del 2026-01-15).
    Workaround que completa: un replay a la vez, 1 hilo de BLAS/OpenMP y `taskset -c 16-31` (núcleos E). Hasta revisar
    el CPU (BIOS/Intel Default o RMA), no lanzar entrenamientos ni evaluaciones largas en paralelo en este PC.
  - **Archivado hecho (2026-12-14):** carpetas completas de T2 y T7 en `/mnt/wdc/backup_bc/train_dec_v1/runs/`
    (`..._R1_5a...tar`, 1 971 886 080 B; `..._R0_5a...tar`, 2 112 040 960 B; `tar -df` COMPARE OK y sha256 recomprobado
    desde el WD, con `archivo.log`). Paquetes de despliegue en `deploy_bundles/`: **T2_e30**, **T7_e30**, **T4_e40**,
    **T5_e40** y **T6_e40** (cada uno con `SHA256SUMS` verificado y README) para `lab.sh model-push`. Todo offline: nada
    de T probado en el robot. T1 e35 y T3 e35 no están en el WD.
- **Nada entrena en el equipo de escritorio (2026-12-11 19:00 -0300); `disk_watch` sigue activo en tmux.**
  - **T6 = R2+5b, T4 = R0 y T5 = R1+5b terminaron completos (150/150 épocas, `--save_every 10`)** el 2026-12-11, se evaluaron por reproducción **offline** de la ruta de la Jetson (`experiments/replay_v8v9fd_T4_T5_T6/README.md`), se archivaron verificados (`SHA256=OK`, `COMPARE=OK`) en `/mnt/wdc/backup_bc/train_dec_v1/runs/*.tar` y se borraron de `visuomotor_core/outputs/` en este equipo a pedido del usuario para liberar `$R` (~12,4 GiB libres).
  - **Reproducción offline de la ruta de la Jetson (48 demos, auto-stop 0,60 × 5, 3 semillas; época ganadora `epoch_40` en los tres):** **T4 e40** = `10 / 11 / 11` fallas (`19/20` paradas en v9; mediana si para `17,7 / 16,4 / 16,1 mm`), empata con `T3 e35`; **T6 e40** = `11 / 12 / 13` fallas (`19/20` en v9; `16,0 / 15,0 / 18,2 mm`; mejor en Free-Drive `14,4 mm` y alturas baja/media `10,1 / 15,5 mm`); **T5 e40** = `12 / 11 / 15` fallas (`16,9 / 13,4 / 19,0 mm`). En e70–e150 suben las demos sin parar de 2–4 a 5–6 por menor recall en la racha de 5 pasos.
  - **Barrido offline del auto-stop (2026-12-12, `experiments/autostop_sweep_v8v9fd/README.md`):** 24 trazas de replay (T4/T6 e40/e70/e150, T5 e40/e150; 3 semillas) sobre las 48 demos. Con selección leave-one-out solo **T6 e40 0,70 × 10** mejora (12,0 → 10,3 fallas; mediana de parada 16,4 → 13,1 mm, p90 31,9 → 24,4), a costa de más demos sin parar (4–6 → 5–7) y +0,25 s de paciencia. T4 y T5: su LOO calibrado es peor que 0,60 × 5. Calibrar con 48 demos es inestable (con T1/T3 e35 el mismo barrido empeora) y la falla offline sobrecuenta. **Nada probado en el robot**; la Jetson sigue en 0,60 × 5.
- **Épocas elegidas de toda la familia T (offline):** T1 e35, T3 e35, T4 e40, T5 e40, T6 e40, T2 e30 y T7 e30.
  Paquetes en `deploy_bundles/` del WD; T1/T3 (elegidos desde el portátil con 3 semillas y lazo cerrado simulado,
  `experiments/replay_v8v9fd_T1_T3/README.md`) no están en el WD y se probaron en el robot el 2026-12-07 (§3).
- **Dataset único rearmado (2026-12-06):** veredicto LISTO (469 demos, cuadros utilizables 99,9 %). IDÉNTICO a `06b`
  (árbol, bytes y sha256), así que su `_geom` vale para `06b`.
- **Archivo al WD (2026-12-06, verificado):** `/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-06/` (el PC pasó de 25
  a 211 GB libres; registro en `experiments/dataset_archive/2026-12-06/README.md`). `v7_done_fixed` quedó en `respaldo/`.
- **Isaac Sim 6.0 con Docker rootless en `practicas-Disc` (2026-12-17, verificado):**
  - Contenedor `isaac-sim-6.0-x11` (`healthy`, perfil `gui`, `DISPLAY=:20.0`) con imagen
    `nvcr.io/nvidia/isaac-sim:6.0.0` fijada por digest `sha256:68735a60...`; GPU RTX 4090,
    datos en `/mnt/datadrive/hackbrian/docker_rootless/` y `robo_imitate` en
    `/mnt/datadrive/hackbrian/robo_imitate`. GUI y headless (`new_world_3.usda`,
    `Stage cargado exitosamente`) probados. El rootful no se tocó (`telegraf` activo,
    `/etc/docker/daemon.json` intacto).
  - Instalador `docker/isaac/isaac_container.sh` detecta rootful/rootless: `prepare` usa
    `1234:1234` en rootful o `1234:0` + directorios `2775` en rootless; GUI por cookie X11
    (`compose.x11-cookie.yaml`, `refresh-x11`, sin `xhost +local:`); `pull` por digest.
    Documentación en `docker/isaac/README.md` y `README_DOCKER_ROOTLESS.md`; detalle en
    conocimiento 24 y lección 61 de `context.md`.
  - Limitación: con `slirp4netns --detach-netns`, Isaac rootless sale a internet pero no
    comparte DDS/multicast con el daemon rootful donde está `visuomotor_ros2`; el
    orquestador `run_headless_system.sh` completo no se probó en rootless.
- **Jetson y robot (2026-12-07, cerrada):** código `951c115` e imagen reconstruida; apagados (brazo fuera de HOME3).
  Próxima sesión: `lab.sh check`, `model-push` de los T elegidos, HOME3 con confirmación y `trial_tmux.sh up`.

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

- **Evaluación del dataset rearmado:** `datasets/evaluations_real_v8v9fd_xarm5/` (fig1–fig9). Los planos medidos llevan
  el sesgo conocido: mesa base 0,044 m frente a ~0,015 m con cinta (+22 mm de v8 por ArUco y ~1,5 cm comunes;
  conocimiento 19 §10). La lista de validación nueva cambia 16 demos v9: para comparar T1/T3/T6 se usa la de T1.
- **REPETIR v8, sin marcar:** `episode_237/248/249` (180°). Límite geométrico: 6 combinaciones sin final alcanzable.

## 3. Modelos

- **En la Jetson (desde el 2026-11-30):** `/ros_ws/model` = v8 época 125 (`deploy/jetson/model/`) y `/ros_ws/model_v7`
  = v7 época 200. Ensayo del 2026-11-30: v8 8/8 estándar (8/10 con todos), v7 6/7; detalle en
  `experiments/xarm5_real_trials/2026-11-30/NOTES.md`.
- **v8 época 125:** elegida por comportamiento (F1 del done 0,761); conocimiento 20.
- **T1 e35 y T3 e35 en el robot (2026-12-07, preliminar):** 8/8 paradas automáticas sobre la herramienta (4/4 cada uno),
  a su altura, lentos; latencia 71–72 ms. Después, con distractores, el done cruzó en 19/31 (T3 18/26, T1 1/5) y
  pasado el done la política sigue bajando 3–6 cm; el intento 30 llegó a z 0,162 m (el piso 0,15 es obligatorio).
  Detalle: `experiments/xarm5_real_trials/2026-12-07/NOTES.md`, knowledge 16 §7 y 23 §8.
- **Archivados al disco (2026-12-06):** las corridas de simulación viejas (`train_*`, `train_500_dataV7_fixed`,
  `dppo_v7_rl_finetuned`, `train_v8_*`) y los pilotos v7 de 40 épocas; `policy_params.yaml` y `rl_training_params.yaml`
  apuntan a ellas, así que hay que restaurarlas con rsync antes de usar la simulación.

## 4. Pendientes, en orden

0. **Evaluación formal en el robot de los 9 modelos: todo listo en el PC; falta encender la Jetson (J0).**
   - Plan pre-registrado: `docs/plans/plan_evaluacion_robot_real.md` (cambio del 2026-12-14 en su §12). **Olas por
     prioridad offline:** W1 T7, T1, T3, T4 → W2 T2, T6, T5 (+ T1, T3 comparadores) → W3 e125, T4 (+ v7 en H0). El
     usuario puede saltar a cualquier modelo (`MODEL=<ID> run_trial_fast.sh server-switch`; regla de conteo en §4.3).
   - Programa: `experiments/xarm5_real_trials/campaign_2026-12/schedule.csv` (474 intentos, 237 por ronda, semilla
     20261214; `tools/xarm5/real_trials/make_eval_schedule.py --check`).
   - Modelos: `deploy/jetson/models/<ID>/` (T1_e35, T2_e30, T3_e35, T4_e40, T5_e40, T6_e40, T7_e30; pesos fuera de git,
     índice en su `README.md`). En la Jetson se montan en `/ros_ws/models` (`docker-compose.yml`) y se copian con
     `JETSON_REPO=... lab.sh models-sync`.
   - **J0 al encender la Jetson:** hora, bundle de `main`, `models-sync`, recrear el contenedor con
     `docker compose -f docker-compose.yml up -d`, `models-sync` y `lab.sh check`.
     Después, el piloto (M5 latencia, dry-run y 1 intento real por modelo).
   - **Sin probar en la Jetson:** `models-sync`, `server-switch`, el chequeo servidor ↔ modelo y la captura nueva de
     profundidad y pose completa del TCP (`depth_capture.py`, `pre_depth.png`, `final_depth.png`, `tcp_pose.npy`). Se
     validan en el piloto. Las carpetas completas siguen en `/mnt/wdc/backup_bc/train_dec_v1/runs/` (`.tar` verificados).
1. **Más pruebas de T1/T3 en el robot (pedido del usuario, «otro día»)** con la skill `xarm5-real-robot-trials` v0.3
   (siempre en tmux): T1 frente a T3 en posiciones fijas (`placement=grid`, `done_mode=stop`) y escenas con distractores
   etiquetadas; opcional, barrido offline de `n_action_steps` y DDIM, y más velocidad con código nuevo (OK del usuario).
   Después, revisar la etiqueta del final de `episode_432/434/454/468`. Opcional fase G: **T6 e40 con 0,70 × 10**
   (evidencia offline débil, §1), checkpoint extraído del `.tar`.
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
- **Créditos (2026-11-27):** en esperas largas, como un entrenamiento, dejar una espera silenciosa que avise una sola
  vez (al terminar o si falla), no un monitor que despierte al agente en cada evaluación. El usuario mira el avance
  en tmux.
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
- **Lecciones y errores:** `context.md`. **Decisiones resumidas (ADR de CBM):** `.codebase-memory/adr.md`; si discrepa
  con las fuentes, mandan las fuentes.
- **Isaac Sim en Docker rootful/rootless:** `docker/isaac/README.md`, `docker/isaac/README_DOCKER_ROOTLESS.md` y
  conocimiento 24.

## 7. Retomar en 2 minutos

1. `git log --oneline -8` y `git status`, en el host.
2. `tmux ls` y `docker ps`: ¿corre algo? Para un entrenamiento, el monitor es el comando 50 de AGENTS §7.
3. Leer el §4 y la última instrucción del usuario. Si no está escrita aquí, preguntarla antes de actuar.
