# Estado vivo del proyecto (leer justo después de AGENTS.md)

> **Última actualización:** 2026-12-12 (plan de evaluación en el robot de todos los modelos, pre-registrado en `docs/plans/plan_evaluacion_robot_real.md`; revisión del barrido del auto-stop: calibrar con 48 demos es inestable y el robot usa 0,60 × 5 para todos).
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

- **Nada entrena en el equipo de escritorio (2026-12-11 19:00 -0300); `disk_watch` sigue activo en tmux.**
  - **T6 = R2+5b, T4 = R0 y T5 = R1+5b terminaron completos (150/150 épocas, `--save_every 10`)** el 2026-12-11, se evaluaron por reproducción **offline** de la ruta de la Jetson (`experiments/replay_v8v9fd_T4_T5_T6/README.md`), se archivaron verificados (`SHA256=OK`, `COMPARE=OK`) en `/mnt/wdc/backup_bc/train_dec_v1/runs/*.tar` y se borraron de `visuomotor_core/outputs/` en este equipo a pedido del usuario para liberar `$R` (~12,4 GiB libres).
  - **Sin probar en el robot:** T4, T5 y T6 (y sus `epoch_40`) **NO se han probado en el robot**; el xArm5 y la Jetson estuvieron apagados durante todo este proceso (entrenamientos, reproducciones offline y archivado). Todo resultado de estos modelos es offline (48 demos de prueba, 3 semillas).
  - **Validación (`eval_metrics.csv`, 48 demos):** **T6** mejor `done F1` **0,819** (e75; `0,818` en e70/e150) y ADE/FDE **9,19 / 15,92 mm**; **T4** mejor `done F1` **0,806** (e40/e70) y ADE/FDE **9,14 / 15,86 mm** (e80); **T5** mejor `done F1` **0,793** (e45) y ADE/FDE **9,20 / 15,92 mm** (e105).
  - **Reproducción offline de la ruta de la Jetson (48 demos, auto-stop 0,60 × 5, 3 semillas; época ganadora `epoch_40` en los tres):** **T4 e40** = `10 / 11 / 11` fallas (`19/20` paradas en v9; mediana si para `17,7 / 16,4 / 16,1 mm`), empata con `T3 e35`; **T6 e40** = `11 / 12 / 13` fallas (`19/20` en v9; `16,0 / 15,0 / 18,2 mm`; mejor en Free-Drive `14,4 mm` y alturas baja/media `10,1 / 15,5 mm`); **T5 e40** = `12 / 11 / 15` fallas (`16,9 / 13,4 / 19,0 mm`). En e70–e150 suben las demos sin parar de 2–4 a 5–6 por menor recall en la racha de 5 pasos.
  - **Barrido offline del auto-stop (2026-12-12, `experiments/autostop_sweep_v8v9fd/README.md`):** 24 trazas de replay (T4/T6 e40/e70/e150, T5 e40/e150; 3 semillas) sobre las 48 demos, verificadas exactas contra `replay_report.json`. Con selección leave-one-out solo **T6 e40 0,70 × 10** mejora (12,0 → 10,3 fallas; mediana de parada 16,4 → 13,1 mm, p90 31,9 → 24,4), a costa de más demos sin parar (4–6 → 5–7; en v8, 3/3/5 → 6/4/5) y +0,25 s de paciencia (10 pasos frente a 5, a 20 Hz). T4 y T5: su LOO calibrado es peor que 0,60 × 5, no cambiar. **Revisión del portátil (2026-12-12):** con T1/T3 e35 el mismo barrido da T1 9,7 → 9,3 y T3 10,3 → 13,3 (0,60 × 5 → LOO). Calibrar con 48 demos es inestable: la mejora de T6 no es robusta, y "T6 calibrado < T4 calibrado" no compara modelos (T4 con 0,60 × 5 da 10,7). Con 0,60 × 5: T1 9,7 ≤ T3 10,3 ≈ T4 10,7 < T6 12,0 < T5 12,7, con diferencias dentro del ruido entre semillas. La falla offline sobrecuenta: 6–7 de las 7–9 prematuras de T1/T3 paran a ≤ 50 mm de la meta. **Nada probado en el robot**; la Jetson sigue en 0,60 × 5.
  - **T3 = R2 (portátil):** 180 épocas (2026-12-07); ADE/FDE mín. en e130 (9,05 / 15,75 mm), `done F1` máx. en e35 (0,804).
  - **T1 = R1 (portátil):** detenido en e80 (estancado; `done F1` máx. 0,802 en e35).
- **Épocas elegidas para el robot: T1 e35 y T3 e35** (reproducción de la ruta de la Jetson en las 48 demos de prueba,
  3 semillas y lazo cerrado simulado; `experiments/replay_v8v9fd_T1_T3/README.md`). Checkpoints: `.../checkpoints/epoch_35`
  de `train_real_v8v9fd_R1_relative_ee_e150` y `train_real_v8v9fd_R2_relative_ee_e180`; en las 20 demos v9, e125 no
  para en 7, T1 para en las 20 y T3 en 19. Probadas en el robot el 2026-12-07 (§3).
- **Dataset único rearmado (2026-12-06 13:00, toda v9 elevada):** veredicto LISTO; reemplazó el derivado y su `_geom`
  (469 demos, caja z 0,70 m sobre la mesa; cuadros utilizables 99,2 % → 99,9 %). El derivado es IDÉNTICO a `06b`
  (árbol, bytes y sha256 verificados), así que su `_geom` vale para `06b`: para T2 se congela junto a ella.
- **Archivo al disco WD (2026-12-06, terminado y verificado):** `/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-06/`. El PC
  pasó de 25 GB libres a 211 GB. Registro: `experiments/dataset_archive/2026-12-06/README.md`. `demonstrations_v7_done_fixed.zarr`
  quedó solo en `/mnt/wdc/backup_bc/respaldo/`.
- **Jetson y robot (2026-12-07 15:55, sesión cerrada):** código `951c115` e imagen reconstruida. El usuario apagó la
  Jetson y el xArm5 (brazo fuera de HOME3). Próxima sesión: `lab.sh check`; `model-push` de T1/T3 e35 si faltan;
  si hay un puente del usuario (5 cm/s, `free_drive_enabled`), preguntar antes de relanzarlo a 8 cm/s; HOME3 con
  confirmación; `trial_tmux.sh up`.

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
- **T1 e35 y T3 e35 en el robot (2026-12-07, resultado preliminar):** 8/8 paradas automáticas sobre la herramienta
  (4/4 cada uno, IC 95 % 51–100 %), en modo libre: mesa, herramienta en la mano y movida durante la aproximación.
  Pararon a la altura de la herramienta (TCP final 0,43–0,69 m); corrigen xy y orientación, pero lento. Latencia
  71–72 ms. Sin comparación entre T1 y T3 en una misma posición. `experiments/xarm5_real_trials/2026-12-07/NOTES.md`.
- **T3 e35, tarde (intentos 9–21):**
  - Reactividad: `te_k` 0,1 / `n` 2 fue más lento. Queda la política original (`te_k` 0, `n` 3) con el puente a 8 cm/s,
    que el usuario notó más reactiva. La política imita el ritmo de las demos (42 mm/s).
  - Modo libre (10 intentos, el usuario los termina con S): el done cruzó 0,60 × 5 en 9/10. Falló en el borde del
    alcance. Pasado el done, la política sigue bajando 3–6 cm y el done se apaga.
- **Tarde (intentos 22–42, modo libre, herramienta libre, con distractores):** en toda la sesión, el done cruzó en
  19/31 (T3 18/26, T1 1/5).
  - T3 elige la tijera frente a pinzas de otro color (3/3), pero fue a una caja naranja (34): se guía por el color.
  - Fallas del done con la herramienta a la vista (28, 37, 38, 39) y en el borde del alcance (26, 33, 42).
  - El 30 bajó a z 0,162 m (el piso de 0,15 es necesario). Detalle: NOTES.md de la sesión, segunda tanda.
- **Archivados al disco (2026-12-06):** las corridas de simulación (`train_*` viejos, `train_500_dataV7_fixed`,
  `dppo_v7_rl_finetuned`, `train_v8_*`) y los pilotos v7 de 40 épocas. `policy_params.yaml` (simulación) y
  `rl_training_params.yaml` apuntan a ellas: restaurarlas con rsync antes de usar la simulación.

## 4. Pendientes, en orden

0. **Entrenar los T restantes en el equipo de escritorio (actualizado 2026-12-11 19:00).**
   - **Completados, evaluados y archivados al WD (`/mnt/wdc/backup_bc/train_dec_v1/runs/`):** **T6** (`R2+5b`), **T4** (`R0`) y **T5** (`R1+5b`). Copias locales en `visuomotor_core/outputs/` eliminadas tras verificación (`SHA256=OK`, `COMPARE=OK`) para dejar `$R` con **~12,4 GiB libres**. Las 24 trazas del barrido de auto-stop también quedaron archivadas (`autostop_sweep_v8v9fd_traces.tar`, `SHA256=OK`, `COMPARE=OK`; las copias locales se conservan). `experiments/experiments.db` se actualiza desde el escritorio (no tocar en el portátil antes de sincronizar).
   - **Pendientes en el escritorio / robot (con OK del usuario):**
     - **T2** (`R1+5a`) y **T7** (`R0+5a`), en simultáneo: prompt del 2026-12-12, pendiente de que el usuario lo envíe. Congela `_geom` renombrándolo a `datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b_geom.zarr`, porque no hay espacio para copiar 9 GB. Repite el humo de λ sobre `06b`: la razón 0,13 de F0 se midió con el dataset v8 solo. Fija λ con la regla del §8.5 del plan de alturas: 0,5 si r ≥ 0,10. Usa la lista de validación `_2026-12-06_val_episodes.json`, la de todos los T, y no la de `06b`, que difiere en 16 demos;
     - para probar T4, T5 o T6 en el robot, extraer sus checkpoints `checkpoints/epoch_40` desde los `.tar` de `/mnt/wdc/backup_bc/train_dec_v1/runs/`, porque las salidas locales se borraron. El prompt de T2/T7 deja paquetes de despliegue con sha256 en `train_dec_v1/deploy_bundles/`.
   - **Evaluación formal en el robot de los 9 modelos (v7, e125, T1–T7):** `docs/plans/plan_evaluacion_robot_real.md` (pre-registro). Define 5 alturas, 21 configuraciones por ronda en bloques pareados, 2 rondas y repetibilidad. Éxito = parada automática con puntería ≤ 5 cm y altura en la ventana de las demos. Son ~380 intentos y ~10 sesiones de 3 h. Antes hay que preparar el software de la campaña (SW1–SW6) y el montaje físico (HW1–HW7).
1. **Más pruebas de T1/T3 en el robot (pedido del usuario, «otro día»)** con la skill `xarm5-real-robot-trials` v0.3
   (siempre en tmux). Propuesto: T1 frente a T3 en las mismas posiciones fijas (`placement=grid`, `done_mode=stop`) y
   escenas con distractores etiquetadas. Opcional: barrido offline de `n_action_steps` (2/3/4/6/8) y de los pasos DDIM
   (3/5/8) antes del robot. Más velocidad (factor de ejecución): código nuevo, con el OK del usuario. Después: revisar
   la etiqueta del final de `episode_432/434/454/468`; reanudar T6 cuando el usuario lo pida.
   - Opcional, fase G del plan de evaluación: **T6 e40 con 0,70 × 10** como brazo exploratorio (la evidencia offline es débil, ver §1). Su checkpoint no está local: se extrae de `train_dec_v1/runs/train_real_v8v9fd_R2_5b_relative_ee_e150.tar`.
2. **T2 = R1 + 5a y T7 = R0 + 5a:** ver el punto 0 (prompt del 2026-12-12). Otro entrenamiento requiere el OK del usuario.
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
