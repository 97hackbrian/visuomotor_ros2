# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2027-01-02, 01:50 (**entrenando en la PC de escritorio el primer modelo de las cinco herramientas, con selector**; mundo `ba55d4d1`, plan `bc61f1cc`; nada de pruebas en el robot real; opción B de DPPO en pausa).
>
> **Para qué sirve:** retomar el trabajo sin depender de la memoria del agente. En Claude Code, un hook `SessionStart` lo vuelve a cargar (`.claude/settings.json`).
> **Qué no es:** no reemplaza las reglas (`AGENTS.md`) ni el detalle (`.agents/knowledge/`, `context.md`).
>
> **Mantenimiento:** corto, ≤ 150 líneas. Se reescribe lo superado en vez de acumular historia. Protocolo: skill `update-knowledge`, paso 0.

## 1. Qué corre ahora

- **EN CURSO: la celda real clonada en Isaac Sim** (`docs/plans/plan_gemelo_digital_celda_xarm5.md`; uso: `tools/sim/celda_xarm5/README.md`).
  xArm5 + gripper AG1011 + D435i en el acople v2 de 18° + base Husky + mesa blanca, con el driver oficial (`robot_ip:=127.0.0.5`, caja de
  control virtual dentro del USD), a 1,0–1,1 veces el tiempo real en la portátil y ~0,45 en el escritorio. `check_ros_flow.py` 10/10 con las cinco.
  - **Tarea nueva (usuario, 2026-12-29):** aproximarse y cerrar el gripper en el punto de sujeción de la herramienta, sin levantar. **A 0,10 m/s y 0,67 rad/s como máximo, sin retardos de la Jetson** (usuario, 2027-01-01);
    los retardos, solo en la última evaluación antes del robot (plan restante, C2).
  - **LAS 2000 DEMOSTRACIONES ESTÁN GRABADAS Y EL DATASET, LISTO PARA ENTRENAR** (2027-01-01; grabar lo autorizó el usuario, entrenar no): 400 por herramienta, todas al primer intento, 0 con fallas.
    - **Dataset:** `datasets/demonstrations_sim_v1_xarm5_2027-01-01.zarr` (97 GB, congelado), **en la PC de escritorio**, con `…_val_episodes.json` (198; se entrena con `--val_episodes_file`, nunca con `--val_ratio`).
    - **Crudos (no se tocan ni se borran):** las 2000, completas, en la portátil: `datasets/raw_sim/catalogs_v1_<herramienta>/` (102 GB).
    - Registro y comprobaciones: `experiments/celda_xarm5/2027-01-01_catalogs/README.md`. Otra tanda: skill `sim-demo-recording`.
  - **ENTRENANDO en la PC de escritorio desde el 2027-01-02** (usuario: entrenar solo ahí, supervisar e iterar sin pedir permiso hasta tener el modelo funcional): T7 más selector en la visión y en las acciones (`--selector vision`), con las formas 3D solo
    de la pedida. Base `train_sim_v1_T7_selector_vision`, en pausa en la época 12 (e10: 58/80, 79/80 a la pedida); `…_recovery` parte de ella y aprende a volver al camino (`--recovery_p 0.5`): **40 de 40 en su época 4**; `…_tilt` y `…_seen` corrigen además la inclinación con el recolector (16 de 16; mediana 1,8° de error, antes 6,8); desde las 10:00, `…_balanced` (10 épocas), para los dos que llegan del lado contrario. Vigilante: `tools/train_watchdog.sh`. Registro: `experiments/celda_xarm5/2027-01-02_training/README.md`. **No hacer `git pull` allá mientras entrena.**
  - **Después de probarlo, y cuando el usuario lo diga:** imágenes en gris, `docs/plans/plan_grayscale_augmentation.md` (escrito, sin ejecutar).
  - **Los catálogos (usuario, 2027-01-01).** Cinco, uno por herramienta, de 400 (2000 en total), con los mismos porcentajes exactos (`demo_recipe.yaml`): mitad como su mesa real, limpia, y mitad al aire libre;
    en el 35 % de cada mitad, las cinco en la mesa y el robot va a la del catálogo. Esas son 350 escenas grabadas dos veces, para las dos herramientas al alcance: solo cambia cuál se pide. El plan, fijo para los dos equipos:
    `experiments/celda_xarm5/catalogs_v1/plan.json`. Cuántas de cada cosa: `demo_recipe.py --per-tool 400`. Dónde puede aparecer cada herramienta: README de la celda. Ensayos: `experiments/celda_xarm5/2027-01-01_catalogs/`. PDF con imágenes: `misc/demonstration_catalogs_v1/` (privado).
  - **Un solo modelo con selector (usuario, 2027-01-01), implementado el 2027-01-02:** cinco números en su propia entrada (`observation.selector`); `--selector vision` (D) o `actions` (B). Conocimiento 27, §5c.
  - **Las dos evaluaciones del artículo (usuario):** las cinco en la mesa, y que vaya a la indicada; y solo la indicada. Las mismas 200 escenas: `experiments/celda_xarm5/evaluation_v11/` (`_b`, reservada para la época elegida).
  - **Nombres en inglés** en todo lo nuevo (usuario, 2026-12-31): `pruning_shears`, `fruit_shears`, `fruit_picker`, `sprayer`, `sickle`; escenas `real_table` (mitad, fiel a las fotos) y `outdoor`.
  - **Las 5 herramientas: LISTAS** (escaneadas el 2026-12-30; rehechas pieza por pieza el 2026-12-31: `experiments/escaneo_3d/2026-12-31_parts_and_materials/`). Modelos en `datasets/scans/`:
    `tijera_poda/refinado_v10`, `tijera_fruta/refinado_v8`, `recolector/refinado_v5`, `rociador/refinado_v5`, `hoz/refinado_v3`. Se rehacen con `tools/scan/refine/rebuild_*.sh`, en la portátil. Pesos estimados.
  - **Agarre (usuario):** los puntos los marca el usuario (`run_capture.sh agarre`), no cambiarlos sin avisarle; hojas siempre adelante; rociador de frente, con la garra perpendicular al mango y cerca del
    cabezal (su segunda marca); **tijera roja por un solo mango; naranja por los dos, con bisagra**; recolector boca arriba, rodado, con la cámara siempre en el mismo ángulo y en su punto exacto. La garra
    empieza abierta del todo y termina cerrada. **El brazo llega, se queda quieto y recién entonces cierra.** Que la herramienta ruede un poco al cerrar está bien. La hoz y las tijeras, por sus dos caras.
  - **Meta (usuario, 2026-12-30): un paper de revista.** Diffusion Policy con 5 herramientas, en simulación y en el robot real. Experto elegido: el campo
    autónomo (`experts.py`); PID frente a campo, solo con pocos datos y como aporte secundario (`docs/research/controladores_expertos.md`).
  - Lo que falta y qué hace cada equipo: `docs/plans/plan_restante_celda_5_herramientas.md`.
  - **El brazo contra sí mismo (usuario, 2027-01-01): 15 mm como mínimo** entre eslabones, acople, cámara y garra. Lo cumple la cinemática inversa (`visuomotor_bringup/self_collision.py`), la misma en el experto y en los dos
    puentes; la caja de control recibe un rango por articulación al armar. El acople no se rehace; con otro, `build_collision_model.sh`. Guía: `tools/xarm5/collision/README.md`. **Falta en el robot:** `self_collision_benchmark.py` en la
    Jetson, copiar el `.npz` y ver que la caja se detiene sola. HOME2, prohibida con la muñeca nueva.
  - **Mundo `ba55d4d12d53119e` (huella completa `6932f1be2e719dc4`), el mismo en los dos equipos.** Solo cambió el programa del ambiente, que admite varias herramientas en la mesa: las escenas de una salen idénticas a las de
    antes (`f6d6004e`, respaldado en el WD). **Experto: 200 de 200 con las cinco en la mesa** (portátil; siempre a la pedida, las otras ni se mueven) **y 200 de 200 con una sola** (escritorio); con ROS, 10 casos de 10; ensayo del grabador, 250 de 250 sin guardar nada.
    Evaluador: `tools/sim/celda_xarm5/evaluar.sh` (`docs/plans/plan_evaluacion_simulada_5_herramientas.md`).
  - **El T7 en el mundo actual (`experiments/celda_xarm5/2027-01-01_real_model_T7/`):** 26 de 28 sobre la tijera roja; con la cámara como en diciembre, 10 de 10. **En el robot real, el puente a 0,10 m/s y 0,67 rad/s, no a 0,05.**
  - **Pendiente del usuario, con el robot:** bajar el límite del puente real de 0,205 a 0,198 m (hoy solo lo usa la simulación; lo pide la tijera naranja, con ±1,5 mm de tolerancia) y probar si la garra real
    cierra cada tijera (fuerza del resorte estimada).
  - **Para llevar a la Jetson:** la garra cierra al 50 % y reabre bajo el 10 % (usuario, medido en `2026-12-31_umbral_garra/`; puente y `policy_node`), y el puente abre la garra al armar.
  - Reparto: la portátil, el mundo, el grabador y los push; el escritorio tiene el mismo mundo final y rinde unas 215 demostraciones por hora (la portátil, 550). CAD, fotos y renders en `misc/` y el mundo en `isaac_worlds/`: nunca a git. Conocimiento 27.
- **RL en simulación v2 (DPPO sobre `train_500_dataV7_fixed`): TERMINADO** (iteración 233, 2026-12-19; informe entregado). Detalle: conocimiento 26 y `experiments/rl_sim_v2/eval_v1/analysis_final/`.
  - Test: ID 46/100 frente a 30/100 de la base (Holm p = 0,011); fuera de la zona, sin cambio. En la escena reconstruida de v7 la base ya logra 25/30 y DPPO no la mejora.
  - `last/` con `rl_state.pt` está en los dos equipos: se puede reanudar cambiando `TRAIN_DEADLINE` e `ITERATIONS`.
  - Opción B (DPPO desde la base en la escena reconstruida): en pausa desde el 2026-12-29. **No borrar** `datasets/_tmp_v7_done_fixed_stride10.zarr` (acciones y estados de v7).
- **`practicas-Disc` (escritorio i9-13900K + RTX 4090, Docker rootless; sesión de Claude por Remote Control):**
  Isaac `isaac-sim-6.0-x11` + `visuomotor_ros2` en el mismo daemon (sin `-u 1000`); Husky en
  `/mnt/datadrive/hackbrian/isaac_assets/husky_standalone_5` (montaje ro, `ISAAC_HUSKY_DIR`). RTF por instancia sin política ~0,26 con N = 2–3; N = 3 usa 14,9 GB.
  Se reinició solo el 2026-12-17 bajo carga. Topes a mano (`tools/sim/host_power_caps.sh`; se pierden al reiniciar): P-cores 4,5 GHz, RAPL 125/180 W, GPU 350 W.
  **Perfil de energía `power-saver`, deliberado** (inestabilidad; no cambiarlo): la celda corre a RTF 0,46–0,57 (1,3 en la portátil). Puerto 502 en rootless: `/etc/sysctl.d/99-puerto-502.conf`.
  Git por GitHub o `git bundle` + croc. Libres: 1,2 TB NVMe en `/mnt/datadrive`, 62 GB de RAM (en la portátil, 77 GB de disco).
- **Familia T (offline, cerrada el 2026-12-14):** T1 e35, T3 e35, T4 e40, T5 e40, T6 e40, T2 e30, T7 e30 (la mejor en la ruta de la Jetson: fallas 8/7/9 de 48). `experiments/replay_v8v9fd_T*/README.md`; carpetas en `/mnt/wdc/backup_bc/train_dec_v1/`.
- **El escritorio i9-13900K es inestable** (16 de 21 replays en paralelo murieron con SIGSEGV/SIGILL): un trabajo a la vez, 1 hilo de BLAS y `taskset -c 16-31` hasta revisar el CPU.
- **Jetson y robot:** apagados desde el 2026-12-07 (código `951c115`, brazo fuera de HOME3). Archivo al WD del 2026-12-06: `experiments/dataset_archive/2026-12-06/README.md` (`v7_done_fixed`, solo en `respaldo/`).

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
- **T1 e35 y T3 e35 en el robot (2026-12-07, preliminar):** 8/8 paradas automáticas a la altura de la herramienta; con distractores el done cruzó en 19/31 y pasado el done la política sigue bajando
  (piso 0,15 m obligatorio). `experiments/xarm5_real_trials/2026-12-07/NOTES.md`.
- **Simulación:** `train_500_dataV7_fixed`, `dppo_v7_rl_finetuned` y `benchmark_comparison` restaurados del WD; el resto, archivado.

## 4. Pendientes, en orden

- **Celda simulada:** terminar el entrenamiento, elegir la época y evaluarla en la celda (`evaluation_v11`). Antes del robot real: plan §5 y llevar el puente nuevo a la Jetson.
- **Ciencia de Datos: ENTREGADO** (conocimiento 26, `experiments/rl_sim_v2/`). Del mundo anterior, sin urgencia: `timeStamp` de `/isaac/joint_states` en `lite6.usda` y `grasped` en su origen.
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
- **Respaldo y archivo:** en `/mnt/wdc/backup_bc/` (`respaldo/` y `visuomotor_ros2_archivo_2026-12-06/`). Copiar con rsync o tar y verificar con sha256; nunca con Thunar.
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
