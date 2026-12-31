# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2026-12-31, 16:05 (mundo final comprobado de punta a punta; tijera de fruta rehecha por piezas y con bisagra: se toma por los dos mangos y se cierra; hoz y tijeras salen por sus dos caras;
> **el usuario repitió hoy que aún no se graben demostraciones**; opción B de DPPO en pausa).
>
> **Para qué sirve:** retomar el trabajo sin depender de la memoria del agente. En Claude Code, un hook `SessionStart` lo vuelve a cargar (`.claude/settings.json`).
> **Qué no es:** no reemplaza las reglas (`AGENTS.md`) ni el detalle (`.agents/knowledge/`, `context.md`).
>
> **Mantenimiento:** corto, ≤ 150 líneas. Se reescribe lo superado en vez de acumular historia. Protocolo: skill
> `update-knowledge`, paso 0.

## 1. Qué corre ahora

- **EN CURSO: la celda real clonada en Isaac Sim** (`docs/plans/plan_gemelo_digital_celda_xarm5.md`; uso: `tools/sim/celda_xarm5/README.md`).
  xArm5 + gripper AG1011 + D435i en el acople v2 de 18° + base Husky + mesa blanca, con el driver oficial (`robot_ip:=127.0.0.5`, caja de
  control virtual dentro del USD), a 1,0–1,1 veces el tiempo real en la portátil y ~0,5 en el escritorio. `check_ros_flow.py` 9/9 con las cinco.
  - **Tarea nueva (usuario, 2026-12-29):** aproximarse y cerrar el gripper en el punto de sujeción de la herramienta, sin levantar.
  - **Ambiente por demostración** (`docs/plans/plan_ambiente_exterior_celda.md`): 50 % `mesa_real` (fiel a las fotos; usuario) y 50 % `exterior`, con la mesa baja o +10,4 cm.
  - **Escaneo de las 5 herramientas: HECHO** (2026-12-30): `experiments/escaneo_3d/2026-12-30_cinco_herramientas/`. Modelos en `datasets/scans/`: `tijera_poda/refinado_v9`,
    `tijera_fruta/refinado_v6` (con bisagra), `recolector/refinado_v3`, `rociador/refinado_v3`, `hoz/refinado_v2` (con `apoyos.json`: sale por las dos caras). Todo corre en la portátil (`visuomotor_scan_refine:v1`). Pesos estimados.
  - **Agarre (usuario):** los puntos los marca el usuario (`run_capture.sh agarre`), no cambiarlos sin avisarle; hojas siempre adelante; rociador de frente, con la garra
    perpendicular al mango y cerca del cabezal (centro 64,8; 2,6; 184,3 mm: su segunda marca, 2026-12-31). **Tijera roja por un solo mango; naranja por los dos, con bisagra** (usuario, 2026-12-31). En todas, la garra empieza abierta del todo y termina cerrada.
  - **Meta (usuario, 2026-12-30): un paper de revista.** Diffusion Policy con 5 herramientas, en simulación y en el robot real. Experto elegido: el campo
    autónomo (`experts.py`); PID frente a campo, solo con pocos datos y como aporte secundario (`docs/research/controladores_expertos.md`).
  - **El usuario AÚN NO autoriza grabar demostraciones (ni de prueba) ni entrenar.** Lo que falta y qué hace cada equipo: `docs/plans/plan_restante_celda_5_herramientas.md`.
  - **Evaluador de políticas: LISTO** (`tools/sim/celda_xarm5/evaluar.sh`; diseño fijado en `docs/plans/plan_evaluacion_simulada_5_herramientas.md`). **Las posiciones v4 y v4_b ya no
    valen** (cambiaron los agarres): **las definitivas son v6 y v6_b**, sorteadas con el mundo `05a29239f9eda66e`.
  - **Agarres (`experiments/celda_xarm5/2026-12-31_agarres/`, §8 lo vigente):** forma de choque sin inflar (`colision.py`), herramienta entera sobre la mesa, sorteo que no ata factores
    (`sorteo.py`). **Recolector (usuario): boca arriba, rodado al azar, la cámara siempre en el mismo ángulo, su punto exacto y la garra abierta del todo desde el inicio.**
    **El brazo llega, se queda quieto y recién entonces cierra** (usuario, 2026-12-31): la garra lo toma girada 6° del frente de la boca para librar el gancho. Que la herramienta ruede un
    poco al cerrar está bien: es realismo (usuario). **Experto: 200 de 200** (`evaluaciones/experto_cierre_quieto`), brazo ≤ 0,25 mm al cerrar.
  - **Tijera de fruta: LISTA** (`refinado_v6`, `rehacer_tijera_fruta.sh`; `experiments/escaneo_3d/2026-12-31_tijera_y_rociador/`). Agarre por los dos mangos: `2026-12-31_agarres/`, §11. Baja 6,5 mm más
    que las otras (`despeje_m: 0.1785`), con ±1,5 mm de tolerancia. Punto B del usuario: 5 mm más abajo que su marca. **40 de 40.** **Pendiente del usuario:** bajar el límite del puente real de 0,205 a 0,198 m (hoy solo lo usa la simulación) y probar
    si la garra real cierra la tijera (fuerza del resorte estimada).
  - **Mundo final `05a29239f9eda66e`: experto 200 de 200** en `evaluacion_sim_v6`, ROS 90 de 90, ensayo del grabador 10 de 10 (`2026-12-31_agarres/`, §12). Falta el paquete (nombre nuevo) y el envío
    al escritorio. **Preguntado al usuario (16:00), sin respuesta:** rehacer la tijera de poda por piezas y limpiar el recolector antes de grabar (obligaría a repetir esas pruebas y las 200).
  - **Las dos tijeras y la hoz aparecen por sus dos caras, mitad y mitad** (usuario, 2026-12-31). Poda: 40 de 40; hoz: 38 de 38; fruta: 40 de 40.
  - **Recolector rehecho** (`refinado_v3`, `lamina_jaula.py`; `experiments/escaneo_3d/2026-12-31_jaula_recolector/`): 91,6 % de parecido contra 90,8 %, sin barras cortadas ni astillas.
    Lo confirma el escritorio con otras 53 fotos (gana en 44). **Ni el splat ni TRELLIS lo mejoran: descartados** (`2026-12-31_splat_real/`, `2026-12-31_trellis_recolector/`).
  - **Para llevar a la Jetson:** la garra cierra al 50 % y reabre bajo el 10 % (usuario, medido en `2026-12-31_umbral_garra/`; puente y `policy_node`), y el puente abre la garra al armar.
  - Reparto: la portátil, el mundo, el grabador y los push; el mundo de la portátil es `05a29239f9eda66e`; el escritorio tiene el anterior (`496e…`) y recibe el final. CAD, fotos y renders en `misc/` y el mundo en
    `isaac_worlds/`: nunca a git. Conocimiento 27.
- **RL en simulación v2 (DPPO sobre `train_500_dataV7_fixed`): TERMINADO** (iteración 233, 2026-12-19; informe entregado).
  Todo el detalle, en el conocimiento 26 y en `experiments/rl_sim_v2/eval_v1/analysis_final/`.
  - Test: ID 46/100 frente a 30/100 de la base (Holm p = 0,011); fuera de la zona, sin cambio. En la escena reconstruida de v7 la base ya logra 25/30 y DPPO no la mejora.
  - `last/` con `rl_state.pt` está en los dos equipos: se puede reanudar cambiando `TRAIN_DEADLINE` e `ITERATIONS`.
  - Opción B (DPPO desde la base en la escena reconstruida): en pausa desde el 2026-12-29. **No borrar** `datasets/_tmp_v7_done_fixed_stride10.zarr` (acciones y estados de v7).
- **`practicas-Disc` (escritorio i9-13900K + RTX 4090, Docker rootless; sesión de Claude por Remote Control):**
  Isaac `isaac-sim-6.0-x11` + `visuomotor_ros2` en el mismo daemon (sin `-u 1000`); Husky en
  `/mnt/datadrive/hackbrian/isaac_assets/husky_standalone_5` (montaje ro, `ISAAC_HUSKY_DIR`). Throughput sin política:
  RTF por instancia ~0,26 con N = 2–3 (gui/nativa ≈ fast/640×360: el render no es el cuello); N = 3 usa 14,9 GB.
  **Se reinició solo el 2026-12-17 20:48 bajo carga** (journal volátil: sin causa confirmada; CPU inestable, ver abajo).
  Topes a mano (`tools/sim/host_power_caps.sh`; se pierden al reiniciar): P-cores 4,5 GHz, RAPL 125/180 W, GPU 350 W.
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

- **Celda simulada:** plan restante (arriba); grabar cuando el usuario lo autorice (F6). Antes del robot real: plan §5 y llevar el puente nuevo a la Jetson.
- **Ciencia de Datos: ENTREGADO** (informe y presentación). Detalle: conocimiento 26 y `experiments/rl_sim_v2/`. Menores del mundo
  anterior, sin urgencia: `timeStamp` de `/isaac/joint_states` en `lite6.usda` y `grasped` en su origen.
0. **Evaluación formal en el robot de los 9 modelos: listo en el PC; falta encender la Jetson (J0).** Plan
   pre-registrado `docs/plans/plan_evaluacion_robot_real.md` (§12: olas W1 T7, T1, T3, T4 → W2 T2, T6, T5 → W3 e125,
   T4, v7), programa `experiments/xarm5_real_trials/campaign_2026-12/schedule.csv` (474 intentos), modelos en
   `deploy/jetson/models/<ID>/`. J0: hora, bundle de `main`, `models-sync`, recrear el contenedor, `lab.sh check`;
   después el piloto (latencia, dry-run y 1 intento por modelo). Sin probar en la Jetson: `models-sync`,
   `server-switch` y la captura de profundidad nueva.
1. **Más pruebas en el robot («otro día»):** v8 en celdas laterales, c7 y 180°; T1 frente a T3 en posiciones fijas y escenas con distractores
   (skill `xarm5-real-robot-trials` v0.3, en tmux); después revisar el final de `episode_432/434/454/468`.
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
- **Git:** solo en el host. Commit y push a `main` desde la portátil, también de lo del escritorio, sin preguntar cada vez (2026-12-30); diapositivas, no.
- **Sin atribución a IA (2026-11-29):** nada de `Co-Authored-By`, "Generated with…" ni nombres de modelos como autor
  en commits, PRs, documentación ni LaTeX/PDF; en Claude Code, `attribution` vacío en `.claude/settings.json`.
- **Datos:** lo que no se usa o es de prueba se borra, pero dejando registro (informe, conocimiento y memoria); antes de
  borrar una copia congelada, comprobar que ningún `training_meta.json` la nombra.
  - Nunca se borran los experimentos de VIO (`replay*`, `vio_bags`, `vio_frames`), porque son para el paper. Los dos últimos están en el WD desde el 2026-12-31
    (`experiments/dataset_archive/2026-12-31/README.md`).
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
