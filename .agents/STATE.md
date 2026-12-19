# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2026-12-19 16:40 (DPPO terminó en la iteración 233 por el plazo de las 12:00; 2×2 de validación terminado: DPPO no se distingue de la base en ninguna escena; evaluación final en test corriendo en `practicas-Disc` hasta ~01:30 del 12-20; antes, 2026-12-14: los 7 T empaquetados en `deploy/jetson/models/`, Jetson y robot apagados, falta J0).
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

- **RL en simulación v2 (DPPO sobre `train_500_dataV7_fixed`), CORRIENDO en `practicas-Disc` desde el 2026-12-17
  21:59 (unidad systemd de usuario `visuomotor-rl-supervisor.service`, cadena `tools/sim/jobs/`).** Entrega del informe:
  **2026-12-20** (`informe_final_visuomotor_cd.tex`, compila; quedan marcas `\pend` que esperan resultados).
  - **Entrenamiento DPPO TERMINADO 2026-12-19 12:02:32 en la iteración 233 de 300** (plazo de las 12:00; la extensión
    a las 15:00 se descartó por decisión del usuario). Run `dppo_v7_sim_v2`, `train_v2`, N = 3, 0 reanudaciones, código
    `f931be0` (el `-dirty` es solo de resultados sin seguimiento). 431 episodios, 110 éxitos; registros y resumen en
    `experiments/rl_sim_v2/train_dppo_v7_sim_v2/` (README con la procedencia). `rl_state.pt` queda en `practicas-Disc`
    para reanudar después de la entrega. **`eval_final_test` corriendo desde las 12:03:20 (ETA ~01:30 del 12-20)**:
    pedir por croc `rl_test/eval_episodes.csv` y luego `analyze_rl_eval.py`.
  - **Base en test (final, `experiments/rl_sim_v2/eval_v1/base_test/`, análisis en `analysis_base/`):** id 30/100
    (Wilson 21,9–39,6 %), ood_near 2/98 válidos (0,6–7,1 %), ood_far 0/100 (0–3,7 %). 2 `sim_timeout` de la pausa
    excluidos (fallas de infraestructura); 0 `spawn_invalid`; 1 `dropped` en id. Distancia mínima en fracasos: mediana
    39 / 67 / 104 mm. RTF por episodio 0,22 (p10–p90 0,19–0,23). 190 filas con `9080c04` y 110 con `f931be0`: entre
    ambos solo cambian mensajes de log de la evaluación.
  - **Dos bugs del supervisor en el paso eval → train** (arreglados en main, NO en `practicas-Disc` hasta el fin de la
    cadena): la tmux del trabajo heredaba el fd 9 del lock y el `exec` al NEXT_JOB fallaba; y `supervisor.log` dentro
    del run hacía que `rl_sim_session.sh up` lo diera por existente. En `practicas-Disc` hay un drop-in
    (`SUPERVISOR_LOG=experiments/rl_sim_v2/chain_logs/train_supervisor.log`) y una recuperación automática de un solo
    uso para el paso train → eval_final (`OnFailure=visuomotor-rl-recover.service`, `~/.config/visuomotor/rl_recover.sh`;
    actúa solo si el log dice "sigue el trabajo …eval_final_test.env", la unidad salió con 1, una tmux retiene el lock y
    no corre `rl_train_node`; registro en `chain_logs/recover.log`).
  - Cadena: `eval_base_test` (300 poses test, 100 por nivel, N = 3; ~22 episodios/h, fin ~12:30 del 12-18) ->
    `train_dppo_v7_sim_v2` (300 iteraciones o hasta el **2026-12-19 12:00 -03**; ~5 min por iteración; 5 de calentamiento
    del crítico con el actor congelado) -> `eval_final_test` (`dppo_v7_sim_v2/last`, mismas poses y semillas; ~02:00 del
    12-20). El supervisor relanza ante cortes (reanuda desde `last/`), une los fragmentos de cada evaluación y pasa al
    siguiente trabajo; tras un reinicio del equipo vuelve a partir por el primer trabajo y salta lo terminado.
  - Seguimiento: la sesión de Claude de `practicas-Disc` informa cada ~2 h (o al instante ante reinicio, error o
    `spawn_invalid`). Resultados pesados por croc a `/mnt/datadrive/hackbrian/croc_inbox/<fecha>/` con `SHA256SUMS`.
  - Al terminar: `tools/sim/analyze_rl_eval.py --csv <base_test>/eval_episodes.csv <rl_test>/eval_episodes.csv --split
    test --reference base_clipxy1.8 --train-run rl_clipxy1.8=<run>` (McNemar exacto, Newcombe, Holm sobre los 3
    niveles, Kaplan-Meier) y el resumen del entrenamiento para el informe.
  - Configuración (`rl_training_params.yaml`): recorte de x0 ±1,8 solo en x e y, `n_action_steps` 8, 150 macro-pasos por
    entorno e iteración, lote 256, `gamma_macro` 0,999, regiones `train_v2` (pesos 2:1, id 56 %, ood_near 15 %,
    ood_far 19 %, franja 10 %; las fija el trabajo con `REGIONS`, el YAML sigue con `train_v1` 1:2 como valor por
    defecto). Cambiado el 2026-12-18 antes de empezar, con los fallos de la base en la prueba: en ID se acerca y no
    levanta; a > 5 mm del casco no se acerca, sin señal con éxito disperso. `respawn_mode always`; una semilla; se evalúa `last/`, sin elegir punto de control por resultados.
  - Salidas de prueba `smoke_dppo_v2_20261217` y `smoke2_dppo_v2_20261217` (lección 63): se borran con registro cuando
    el usuario lo pida.
  - Base en las 30 poses ID de validación (portátil): 8/30 (Wilson 14–44 %). `grasped` no mide agarre (conocimiento 25 §5).
  - Atajo en v7: el inicio del robot está correlacionado con la pose del objeto (r = 0,975 en x y 0,941 en y); se evalúa
    desde HOME y se cuenta como limitación. Entorno vs. lazo de v7 y sondas: conocimiento 25.
  - Temporal que se borra con registro (pendiente del OK): `datasets/_tmp_v7_done_fixed_stride10.zarr`.
- **Velocidad de la simulación (conocimiento 25 §7):** ~0,30–0,36× en headless y con ventana; un paso de física por
  cuadro y un hilo de render de Kit al 100 %; DLSS/eco/resolución no la cambian. Pasar a ≥ 1× (separar render y física,
  sincronizar controladores) queda para después del informe. Videos de la base (`experiments/rl_sim_v2/videos/2026-12-18/`):
  en los fracasos ID la pinza llega abierta a 10–38 mm, no cierra, sube y se aleja.
- **`practicas-Disc` (escritorio i9-13900K + RTX 4090, Docker rootless; sesión de Claude por Remote Control):**
  Isaac `isaac-sim-6.0-x11` + `visuomotor_ros2` en el mismo daemon (sin `-u 1000`); Husky en
  `/mnt/datadrive/hackbrian/isaac_assets/husky_standalone_5` (montaje ro, `ISAAC_HUSKY_DIR`). Throughput sin política:
  RTF por instancia ~0,26 con N = 2–3 (gui/nativa ≈ fast/640×360: el render no es el cuello); N = 3 usa 14,9 GB.
  **Se reinició solo el 2026-12-17 20:48 bajo carga** (journal volátil: sin causa confirmada; CPU inestable, ver abajo).
  Topes a mano (se pierden al reiniciar; `tools/sim/host_power_caps.sh`): P-cores 4,5 GHz, RAPL 125/180 W, GPU 350 W.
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

- **Prioridad hasta el 2026-12-20: informe final de Ciencia de Datos** (§1). Traer los CSV de cada etapa por croc,
  analizarlos y llenar las marcas `\pend` (resumen, RTF y latencia en el equipo final, poses rechazadas y episodios
  inválidos, iteraciones alcanzadas, curvas, tabla por nivel, figuras, discusión, presupuesto de interacción y
  conclusiones). Reportar lo que digan los datos, incluido "sin evidencia de mejora" si así sale.
  - Durante la corrida: chequeos de entrenamiento (EV, KL, éxito por nivel) y `iter_80` por croc para evaluarlo en las
    30 poses ID de validación del portátil (base 8/30 en la escena actual, 25/30 en la de v7).
  - **Escena de v7 y diseño 2×2 (aprobado por el usuario el 2026-12-18; `experiments/rl_sim_v2/eval_2x2_val/README.md`).**
    Base y DPPO `last/` × escena actual y `new_world_3_v7layout.usda` (entorno de vuelta a su posición relativa al robot
    en v7), 30 poses ID de validación en el portátil. Cadena: `run_v7layout.sh` (tmux `v7l_runner`: tras la prueba con
    GUI, vista en HOME + base en la escena de v7) → `run_2x2.sh` (tmux `x2_runner`: base en la actual; espera
    `model_ready.txt`; DPPO en las dos). Columna v7 aceptada (reja de vuelta, luminancia 45,6 vs 45,7).
    **Base en la escena de v7: 25/30; en la actual con el mismo código (`base_now`): 9/30 (16 discordantes a favor de
    v7, McNemar p = 3,1e-5).** Videos en la reconstruida: `experiments/rl_sim_v2/videos/2026-12-18_v7layout/` (6/6).
    **DPPO (it. 233): 12/30 en la actual (6 vs 3, p = 0,51) y 23/29 en la de v7 (2 vs 3, p = 1; pose 007 `sim_timeout`
    excluida): sin diferencia con la base. Con DPPO la escena también pesa: de 12 a 23 (12 vs 0).** Análisis:
    `eval_2x2_val/analyze_2x2.py` → `stats_2x2.json`; tabla en el informe (`tab:2x2`). Antes, `experiments/rl_sim_v2/eval_iter80/run_iter80.sh` (tmux
    `i80_runner`) evaluó iter_80 (determinista): **6/30 en la actual (base 9/30; 0 vs 3 discordantes, p = 0,25) y 18/30
    en la de v7 (base 25/30; 0 vs 7, McNemar exacto p = 0,016): peor que la base.** Secundario, no preregistrado:
    `run_stoch.sh` (tmux `i80s_runner`), iter_80 y base con el muestreo estocástico del rollout (eta 0,5, std 0,04) en
    la actual: **7/30 y 7/30 (3 vs 3 discordantes, p = 1)**. `last/` llegó por croc (SHA256 OK) a
    `visuomotor_core/outputs/dppo_v7_sim_v2_laptop/last/` (solo lectura).
  - Al terminar la cadena: poner al día el árbol de `practicas-Disc` con `main` (hoy solo `refs/remotes/github/main`).
  - Menores de la sesión del 2026-12-18 (videos de éxito y fracaso hechos: `experiments/rl_sim_v2/videos/2026-12-18/`):
    ver si los `_MarkSprimDirty` salen sin `VIEW_CAMERA`; `timeStamp` de `/isaac/joint_states` en `lite6.usda`;
    arreglar `grasped` en su origen; modo ≥ 1× (conocimiento 25 §7), después del informe.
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
