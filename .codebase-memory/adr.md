# ADR — visuomotor_ros2

Registro de decisiones de arquitectura y operación, cargado en codebase-memory-mcp (CBM). Fuentes: `AGENTS.md`,
`.agents/STATE.md` §3 y §5, `.agents/knowledge/16`–`22`, la configuración del índice (§11), el mapa del sistema por
etapa (§12), la recolección en Free-Drive (§13) y la profundidad como entrada (§14), T1/T3 en el robot (§15), Isaac Sim
rootless (§16), RL en simulación v2 (§17–§19, conocimiento 25 y 26). Estado al 2026-12-20.
Las fuentes mandan: si este ADR y una fuente discrepan, vale la fuente y se corrige la sección con
`manage_adr` (`set_sections`). Cada entrada: decisión, por qué, cómo aplicar y fuente. Copia versionada:
`.codebase-memory/adr.md` (ver ADR-100).

## 1. Arquitectura y contratos

**ADR-001 · Cinco paquetes desacoplados; `visuomotor_core` sin ROS.**
- `visuomotor_core` (redes, dataloaders Zarr, `train.py`; Python puro), `visuomotor_msgs` (`ActionChunk.msg`,
  `ObservationData.msg`, `EpisodeTrigger.srv`), `visuomotor_data_collection` (recolectores sim y real),
  `visuomotor_ros2` (`policy_node`, ejecutores, RL) y `visuomotor_bringup` (launch, URDF, configuración de brazo y cámara).
- Por qué: entrenar en cualquier clúster GPU sin ROS y aislar el hardware.
- Cómo aplicar: nunca `rclpy`/`ament` en `visuomotor_core`; lo específico del brazo o del simulador va solo en
  `visuomotor_bringup`. Fuente: AGENTS §1.

**ADR-002 · Contrato de tensores: estado 8D, acción 9D, imagen 3×256×256.**
- Estado = posición del TCP (3) + cuaternión (4) + gripper medido (1). Acción = posición (3) + cuaternión (4) +
  gripper (1) + `done` (1). Imagen RGB en [0, 1]. Horizonte 16, `n_obs_steps` 2.
- Por qué: `done` es una decisión, no un sensor; en la observación sería fuga causal y exigiría un oráculo en inferencia.
- Cómo aplicar: `done` nunca entra en `observation.state`. El signo del cuaternión sigue `quaternion_hemisphere`
  (`qw_positive` histórico/sim; `home` obligatorio con la garra del xArm5 hacia abajo), guardado en `config.json`.
  Fuente: AGENTS §3; conocimiento 17 §2.

**ADR-003 · Política: Diffusion Policy (1D U-Net + ResNet-18 GroupNorm + SpatialSoftmax + FiLM, DDIM).**
- Normalizaciones independientes del batch (GroupNorm/LayerNorm).
- En la Jetson: 5 pasos DDIM con CUDA Graph (~69 ms) y `n_action_steps` 3 (`jetson_policy_params.yaml`); el
  `config.json` del modelo trae 10 pasos y 8 acciones, que la Jetson sobrescribe. Fuente: AGENTS §1, §18.

**ADR-004 · Acciones `relative_ee` (estilo UMI), recompuestas dentro de `DiffusionPolicy`.**
- La acción [0:7] va en el marco del efector actual (`T_actual⁻¹·T_objetivo`); `actions_to_absolute` la vuelve
  absoluta con el estado observado, así que `policy_node` y `ActionChunk` no cambian.
- Por qué: piloto v7 con la misma partición, ADE 12,6 mm frente a 38,9 mm con `absolute`, que ni bate a "quedarse
  quieto" (18,6 mm). Los cuaterniones relativos quedan cerca de la identidad: sin saltos de signo en la acción.
  Fuente: AGENTS §3.B; conocimiento 17 §4.

**ADR-005 · Auto-stop desacoplado: neuronal primario, heurístico de respaldo apagado.**
- Para cuando `action[8] ≥ neural_auto_stop_threshold` durante `neural_auto_stop_patience_steps`; congela el brazo y
  retiene el gripper; logs a 1 Hz, al disparar y cada 2 s en `DONE`.
- Valores vigentes: Jetson 0,60 × 5 (con la época 125 de v8 para en 18/18 demos de validación alcanzables; los
  registros de los ensayos reales dicen «Umbral: 0.60»). Simulación (`visuomotor_ros2/config/policy_params.yaml`):
  0,05 desde el 2026-10-12 (`733fe55`). El 0,5 de `policy_node.py` solo rige si ningún YAML lo fija (todos los
  lanzadores pasan uno). Las evaluaciones en simulación (`compare_models.py`, `evaluate_convergence_checkpoints.py`)
  y la recompensa de `gym_ros2_env.py` usan su propio `neural_auto_stop_threshold`, 0,50 por defecto (el de los
  resultados previos; parámetro desde el 2026-12-02), con puerta de distancia a Home: lo leen de
  `rl_training_params.yaml` el RL y `evaluate_convergence_checkpoints.py`, y las dos herramientas aceptan
  `--neural_auto_stop_threshold`.
- Cómo aplicar: recalibrar umbral × paciencia por checkpoint con `tools/xarm5/replay_policy_offline.py`. El fallo
  peligroso es no parar, no parar antes. Fuente: AGENTS §4; conocimiento 17 §8, 20 §6.

**ADR-006 · Dataloader con copy-padding y piso de `done`.** Si la ventana de 16 pasos pasa el final del episodio se
replica el último frame; cada episodio guarda ≥ 2 s (40 frames a 20 Hz) con `done = 1`. Por qué: el corte directo
borraría todas las muestras con `done = 1`. Fuente: AGENTS §5.

**ADR-007 · Coordenadas relativas a HOME (Delta-Home).** El episodio arranca en (0, 0, 0); `policy_node` resta
`home_pos` al estado y lo suma a las acciones. En v8 el paso 0 es el desfase MEDIDO respecto de HOME3
(`start_anchor: measured`; error solo si pasa 0,20 m). Fuente: AGENTS §19; conocimiento 19 §8.

## 2. Entorno, operación y estándares

**ADR-010 · Todo corre en el contenedor `visuomotor_ros2` como `hackbrian`; git solo en el host.**
`docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "<cmd>"` (ID numérico: Docker no encuentra el nombre en la
imagen); comandos solo con orden expresa del usuario;
nunca git dentro del contenedor; tras cambiar código o YAML, recompilar con `--symlink-install` (`install/` es una
copia). Fuente: AGENTS §2.1–2.2.

**ADR-011 · Sin valores quemados.** Tópicos, umbrales, duraciones, tamaños y geometría son parámetros ROS 2 en YAML
(`policy_params.yaml`, `data_collection_params.yaml`, `xarm5_real_params.yaml`, `jetson_policy_params.yaml`). Las
herramientas analíticas reciben `dataset_name`; las curvas de pérdida llevan doble eje X (pasos y épocas).
Fuente: AGENTS §2.4, §6.16.

**ADR-012 · Logging off-ROS y registro tolerante a fallos.** `visuomotor_core.utils.logger` (`configure_logging`,
`benchmark` con tiempo en ns y VRAM pico); sin `print()` en bucles de producción; SQLite `experiments/experiments.db`
dentro de `try/except`, para que nunca detenga un entrenamiento. Fuente: AGENTS §6.2, §6.4.

**ADR-013 · Rigor estadístico.** Distribuciones (mediana, p90, máximo), nunca el mejor caso; IC de Wilson para las
tasas de éxito en el robot; comparaciones pareadas con semillas Halton QMC y Wilcoxon; partición por episodio, nunca
por frame. Fuente: AGENTS §6.6–6.9, §20; STATE §5.

**ADR-014 · El razonamiento es del agente principal.** Opus (última versión) entiende, diagnostica, diseña, decide,
revisa y hace git; `lector` (Haiku) solo explora con evidencia `ruta:línea`; `programador` (Sonnet) implementa lo
especificado y prueba en el contenedor, sin git. Fuente: AGENTS §2.6; STATE §5.

**ADR-015 · Sin atribución a IA.** Ni `Co-Authored-By`, ni "Generated with…", ni modelos como autores en commits,
PRs, documentación o código; en `.tex` y en sus PDF está estrictamente prohibido (chequeo en la skill
`scientific-latex-reporting` §2.F). `.claude/settings.json` deja `attribution` vacío. Fuente: AGENTS §2.7.

## 3. Datos

**ADR-020 · Niveles de dataset: crudo, funcional, derivado.**
- Crudo (recolector o simulación, con sus bags): solo crece (`AUMENTO`); descartes como atributo y con OK del usuario.
- Funcional (entrenó un modelo, y las copias congeladas `<dataset>_<fecha>.zarr`): intocable.
- Derivado (lo rehace un script): nombre fijo; se reemplaza completo solo si pasa la verificación.
- Por qué: la regla literal "nunca sobrescribir" dejó varias carpetas v8 sin oficial claro (2026-11-26).
- Cómo aplicar: entrenar con una copia congelada (`tools/xarm5/freeze_training_set.sh`); borrar lo no usado o de
  prueba dejando registro (informe, conocimiento y memoria) y comprobando antes que ningún `training_meta.json` nombre
  la copia; nunca borrar la evidencia de VIO (`datasets/vio_bags`, `datasets/vio_frames`, `experiments/vio_gt/*/replay*`).
  Fuente: AGENTS §2.3; STATE §2, §5; conocimiento 19 §7.

**ADR-021 · Auditar la física, no solo la integridad.** Revisar gravedad, continuidad del cuaternión, PSD/ruido,
velocidad real y volumen del puente; nunca relajar umbrales para que un dataset pase. Por qué: v7 "certificado" tenía
la extrínseca invertida 180°, 1015 saltos q → −q, ruido VIO de 8,8 mm RMS y la odometría sin reiniciar entre
episodios, y los umbrales relajados lo ocultaban. No entrenar con `demonstrations_real_v7_xarm5.zarr` (superado).
Fuente: AGENTS §21–22; conocimiento 17 §1–2.

## 4. Modelos desplegados

**ADR-030 · En la Jetson: v8 época 125 por defecto; v7 época 200 de respaldo.**
- `/ros_ws/model` = época 125 de `train_real_v8x5_relative_ee_e400` (sha256 `a8beb9a…`, `deploy/jetson/model/`),
  entrenada con la copia congelada `demonstrations_real_v8_xarm5_2026-11-27`. `/ros_ws/model_v7` = época 200 de
  `train_real_v7x5v2_relative_ee_e300` (`demonstrations_real_v7_xarm5_v2`).
- Imagen `visuomotor_jetson:realsense` (2026-11-30; respaldo `:realsense-2026-11-23`). Repo de la Jetson en
  `/home/hackbrian/visuomotor_ros2`, sincronizado con `git bundle` (desde ssh no lee GitHub).
- Robot (2026-11-30): v8 8/8 en condición estándar (Wilson 68–100 %; c5 0, c8 +90, c2 ±90, c8 0) y 8/10 con todos
  (17–18: herramienta sostenida a mano); v7 6/7 (falló c7). v7 el 2026-11-23: 9/14 (falla con la herramienta girada
  y junto a la base).
- Offline (época 125): F1 del done 0,761, el máximo de la corrida; en la ruta de la Jetson para en 18/18 demos
  alcanzables (1 prematura; parada → meta: mediana 17,9 mm, p90 32,6, máximo 38,9); el v7 para en 7/18. Pierde con la
  velocidad constante en el FDE promedio (13,0 mm): su valor está en decidir hacia dónde arrancar y cuándo parar.
- Pendiente: celdas laterales (1, 3, 4, 6, 7, 9), 180° y c7 con v8; no probar las 6 combinaciones sin final
  alcanzable. Las model cards de `deploy/jetson/model/` y `model_v7/` registran los ensayos reales (2026-12-02).
- Fuente: STATE §3; conocimiento 20 §7–10; `experiments/xarm5_real_trials/2026-11-30/NOTES.md`.

## 5. Reglas vigentes del usuario

- **ADR-040 · Brazo:** nunca mover ni armar el xArm5 sin un pedido explícito para ESA acción ("continúa" no basta);
  pitido antes de cada movimiento; un solo responsable del puente por sesión; sin pinza, `gripper_type:=none` (el YAML
  aún dice `xarm_gripper`: hacerlo permanente espera el OK del usuario); piso del vigilante (brida z ≥ 0,15 m)
  obligatorio y el usuario en la parada de emergencia.
- **ADR-041 · Entrenamiento:** uno pesado a la vez (31 GB de RAM; tres simultáneos cerraron la sesión gráfica);
  `--num_workers 6 --prefetch_factor 2 --max_rss_gb 12`.
- **ADR-042 · Créditos:** en esperas largas, una espera silenciosa que avise una sola vez (fin o falla), no un
  monitor que despierte al agente en cada evaluación; el usuario mira tmux.
- **ADR-043 · Git:** commit y push directo a `main`; rama solo para resolver merges; git solo en el host.
- **ADR-044 · Recolección:** la voz dice la meta oficial que fija el usuario (`V8_GOAL`); el crudo v8 se acumula
  entre días, y así se le explica al usuario al empezar.
- **ADR-045 · Alcance:** dar siempre las dos cifras, el alcance físico del xArm5 (700 mm; ±0,47 m laterales a la
  altura de la tarea) y la caja del puente, que decide el usuario.
- **ADR-046 · Respaldo:** `/mnt/wdc/backup_bc/respaldo`, verificado por SHA-256; copiar con rsync, no con Thunar.
- **ADR-047 · Diapositivas INFONOR:** editar solo en `presentacion_infonor2026/` y compilar solo a pedido; términos
  técnicos en inglés y tono académico; nunca "esta tesis".
- **ADR-048 · Comunicación:** español técnico y conciso; nunca el mejor caso como certificación.
- Fuente: STATE §5.

## 6. xArm5 real

**ADR-050 · Cadena de control.** `policy_node → /target_frame_raw → pose_smoother → /target_frame → xarm5_bridge →
/xarm/set_servo_cartesian` (modo 1). El puente publica la TF `link_base→xarm_tcp` y `/visuomotor/gripper_joint_states`
en la escala de la política. Lógica pura en `visuomotor_bringup/visuomotor_bringup/xarm5_interface.py` (sin ROS, con
pruebas); el nodo usa `MultiThreadedExecutor` y servicios síncronos con `threading.Event` (nunca
`spin_until_future_complete` en callbacks). Suavizador del xArm5 a 1,5 Hz (`xarm5_pose_smoother_params.yaml`; el de
simulación usa 0,1 Hz, ~1,6 s de retardo). Fuente: AGENTS §18; conocimiento 16 §2, 17 §6.

**ADR-051 · Seguridad en capas, ajustable solo por YAML (`xarm5_real_params.yaml`).**
- Arranque desarmado y `dry_run: true`; solo `~/arm` habilita movimiento.
- Caja x ≤ 0,70, |y| ≤ 0,35, z ≤ 0,75, radio ≤ 0,70 m, intersectada con el alcance hombro-muñeca (0,12–0,6214 m = 97 %
  del codo recto); ampliada el 2026-11-26 a pedido del usuario (antes 0,65 / ±0,30 / 0,65 / 95 %).
- 0,05 m/s y 0,5 rad/s; rechazo de objetivos a > 25 cm del TCP medido o con NaN/Inf; con un objetivo de más de 0,5 s
  mantiene la posición; desarme ante `err ≠ 0`, 1 s sin `robot_states` o 5 fallos seguidos de `set_servo_cartesian`
  (cuenta como fallo no responder en 0,5 s).
- Frenos y motores verificados por bits (`mt_brake`, `mt_able`), con reintento solo de la junta fallida.
- Guardia articular con los rangos del Hardware Manual v2.7.1 (J2 −117°..116°, J3 −219°..10°) y margen 0,10 rad;
  `max_home_joint_delta_rad` de J1 = 1,2 rad (`388c8d6`); `unwind_j1` solo por terminal.
- Nunca `motion_enable(8, 0)` con el brazo en el aire (cayó ~5 cm). Offset de TCP del controlador en 0 (TCP = brida).
- Fuente: AGENTS §18; conocimiento 16 §5–5s, §7.

**ADR-052 · 5 GDL: orientación `arm_plane`.** `R = Rz(φ)·Ry(pitch)·Rz(yaw−φ)·Rx(π)`, con φ el acimut del TCP;
inclinación ±1,48 rad (< π/2 por el bloqueo de cardán del rpy del controlador); giro J5 ±177° (±3,0892 rad) con
`clamp_yaw_near`: fuera de rango se usa el límite más cercano al giro ACTUAL, lo que evita casi una vuelta de muñeca
cerca de ±π. Los datasets reales se proyectan con el mismo modo (`convert_vio_dataset_to_xarm5.py`). Fuente: AGENTS
§18; conocimiento 16 §5m, 19 §6.

**ADR-053 · HOME1/HOME2/HOME3.** HOME1 = Zero Position (transporte); HOME2 = Initial Position del fabricante
[0, 0, 0, −90°, 0]; HOME3 = pose de trabajo del usuario y home de la política. Valor vigente en
`jetson_policy_params.yaml`: TCP (0,150; 0,000; 0,750) m, centrado en y = 0 el 2026-11-20 y medido tras `go_home3`
el 2026-11-24 (a < 0,1 mm; la orientación medida queda a 0,85° de la del YAML, lectura previa al centrado que se
conserva porque con ella se hicieron datasets y modelos), garra inclinada ~−24,6°, juntas `home3_joints_rad` en
`xarm5_real_params.yaml`. Desde HOME3 las demos solo pueden bajar o alejarse. Si HOME3 cambia,
reconvertir el dataset. Fuente: conocimiento 16 §5i–5p.

**ADR-054 · Ensayos: flujo rápido con `policy_node` como servidor.** `episode_mode:=service`: carga y captura del
CUDA Graph una vez por sesión; `~/start_episode` y `~/stop_episode`, estado latched en `~/episode_state`, RESET
adaptativo al llegar a HOME. Medido en la Jetson: primera acción a 0,64–0,73 s del inicio del episodio; de la orden a
la primera acción, 32–34 s frente a 52–56 s del flujo normal (`run_trial.sh`, respaldo). `lab.sh` y `stack.sh` nunca
arman. Compatibilidad con Humble + Python 3.8: compilar con un intérprete 3.8 real (imagen
`x86_64-ros2_humble-image:latest`, Humble sobre 20.04 como la Jetson); `ast.parse(feature_version=(3, 8))` no basta,
porque no detecta las f-strings de 3.12. Fuente: AGENTS §18; conocimiento 16 §7; skill `xarm5-real-robot-trials`.

**ADR-055 · Red.** Robot real: `ROS_DOMAIN_ID=42` + `rmw_cyclonedds_cpp`, DDS por `wlan0`
(`deploy/jetson/config/cyclonedds.xml`, `DDS_PEER` unicast); con el brazo conectado, simulación y políticas solo con
`ROS_LOCALHOST_ONLY=1`. Recolección local aislada (dominio 0, solo localhost). Fuente: AGENTS §18, §20.

## 7. Curación de v7 y receta de entrenamiento

**ADR-060 · v7 corregido: `demonstrations_real_v7_xarm5_v2` (76 episodios, 23 731 frames).** Extrínseca
`tcp_to_camera_rpy_rad: [π, −π/2, 0]` (gravedad del VIO + ArUco); filtro Hampel (7 muestras, 3σ) + Butterworth de
orden 4 a 1,5 Hz con `filtfilt`; hemisferio `home`; piso de std solo en dimensiones constantes; 7 episodios
descartados (giros de ~180° y pérdidas). Para mezclar con v8 usar `v7_xarm5_v3`, con la extrínseca medida
(`camera_link` a (62,9; −16,3; 18,5) mm del TCP; residuo 3,1 mm / 0,27°). Fuente: AGENTS §18, §22; conocimiento 17 §1–2.

**ADR-061 · Receta de entrenamiento.** `relative_ee`; EMA de pesos (potencia 0,75, máx. 0,9999); warmup de 500 pasos
y coseno hasta 1e-6 desde LR 1e-4; batch 64; ColorJitter en GPU; `proprio_dropout` 0,15; partición por episodio
(`--val_ratio`); evaluación offline por muestreo DDIM completo (ADE, ADE ejecutado, FDE, rotación, F1 del done,
progreso) con líneas base; `--resume` atómico y `--max_rss_gb`. Fuente: conocimiento 17 §5, 20 §1.

**ADR-062 · La época se elige por comportamiento, no por la pérdida.** En v7, los criterios de parada por pérdida
(AGENTS §14) recomendaban la época ~8 y el comportamiento mejoró hasta la ~200; en v8 la pérdida de denoising de
validación sube desde la época 10 (memorización) sin que empeore el muestreo. Usar métricas de muestreo en validación,
líneas base exigentes (velocidad constante, imágenes cruzadas, dirección desde el reposo frente a la dirección media),
la reproducción offline de la ruta de despliegue y el lazo cerrado simulado. Batir a "quedarse quieto" no basta.
Fuente: AGENTS §22; conocimiento 17 §8–9, 20 §5–7.

## 8. Estimador de pose de la cámara

**ADR-070 · DROID-SLAM RGB-D offline para las poses del dataset; RTAB-Map solo en vivo.**
- Decisión (2026-11-25): poses del dataset con DROID-SLAM RGB-D (`filter_thresh` 1,0, profundidad ×0,986) sobre los
  bags MCAP crudos; RTAB-Map `rgbd_odometry` con `OdomF2M/BundleAdjustment: "1"` solo para guiar al operador y para
  el control de calidad en vivo.
- Evidencia (8 aproximaciones de v7 ejecutadas por el xArm5 como referencia; ATE anclada, mediana entre corridas /
  p90 / máximo): DROID 10,9 / 14,7 / 17,0 mm, 0 % de pérdidas, error al volver a HOME3 ≤ 2,6 mm (con ×0,986, dejando
  una corrida fuera: 7,9 / 11,5 / 15,0); RTAB-Map con ajuste de haces 13,0 / 20,9 / 49,6 mm (1,5 % de pérdidas);
  configuración de la grabación v7 21,7 / 58,9 / 95,4 mm (4,6 %). ORB-SLAM3 se pierde cerca de la mesa y sus modos
  inerciales no inicializan; Open3D deriva; DPVO no cabe en 8 GB.
- Por qué: correspondencia densa aprendida y ajuste de haces denso diferenciable con pesos de confianza, sin estado
  binario de "perdido" sobre el mantel blanco; aristas de largo alcance que corrigen la deriva al volver a HOME3; la
  profundidad fija la escala métrica (con el sesgo de ~1,4 % de la D435i, corregible).
- Límites: el robot fue a 3,5 cm/s y la mano va 2–3 veces más rápido; `filter_thresh` se eligió viendo la corrida 51;
  el factor de profundidad es de la misma sesión; ~9 mm de incertidumbre de la extrínseca cámara-brida. Costo: ~2 min
  por demo y 3,9 GB de GPU (no junto a un entrenamiento).
- Fuente: AGENTS §17; conocimiento 18 §1–5; skill `droid-slam-offline-vio`.

**ADR-071 · Anclar el inicio con la pose real (ArUco + IMU).** PnP (SQPnP + LM) con los ArUco de la mesa
triangulados en `link_base` (`table_markers.yaml`) e inclinación del acelerómetro; si discrepan > 3°, el episodio
queda en HOME y se marca. Contra el robot: 11,2 mm / 0,63° de mediana (máximo 33,6 mm / 0,89°); en 8 inicios en
HOME3, 5,2 mm / 0,55°. Conversor v3 con `--start-poses`. v7 no se reancla (256 px, sin IMU). Vale mientras no se
muevan los ArUco ni el robot respecto de la mesa. Fuente: conocimiento 18 §8.

## 9. Pipeline del dataset v8

**ADR-080 · Demos a mano con la D435i y grabación cruda completa.** `vo_collector_node` v3.x: bag MCAP crudo desde
ARMING (color, profundidad alineada, IMU a 200 Hz); inicio automático por la vista de HOME3; guardado automático con
quietud de traslación y de giro (`qa_hold_motion_source: imu`, que pasa `tools/hardware/run_v8_session.sh`; el YAML
trae `odometry`); programa de 9 celdas × 6 orientaciones en rondas balanceadas; grilla dibujada sobre la mesa con la
homografía de los ArUco; final con la cámara alineada y las hojas arriba (decisión del usuario). Fuente: AGENTS §17;
conocimiento 19 §1, §8.

**ADR-081 · Validación por demo y armado con DROID (armado v3).** Por demo: trayectoria de DROID completa, saltos no
físicos que el IMU no respalda, dispersión de la inicialización, recorrido inicio–fin ≥ 0,25 m y pose real de inicio.
Armado: poses ópticas → `camera_link`, referencia = mediana pasados 0,5 s, escala ×0,986, interpolación lineal + SLERP
a 20 Hz y `done` del tramo final quieto (≥ 2 s) recortado a ≤ 3 cm de la pose final (`trim_done_to_radius`).
Fuente: conocimiento 19 §2–3, §9.

**ADR-082 · Poses de DROID obligatorias en todo dataset que se entrena.** `build_dataset_from_bags.py` se detiene si a
una demo válida le falta la trayectoria; `verify_training_dataset.py --require-pose-source droid_rgbd` no da LISTO sin
ellas. Fuente: AGENTS §23; conocimiento 19 §7.

**ADR-083 · Derivado de nombre fijo, rehecho completo.** `tools/xarm5/make_v8_training_set.sh`, sin argumentos: DROID
en las demos nuevas, poses de inicio, informe, armado, conversión y verificación contra `v7_xarm5_v2`; reemplaza
`datasets/demonstrations_real_v8_xarm5.zarr` solo si pasa, y se niega si un entrenamiento usó el nombre fijo sin
congelarlo. Así todas las demos pasan por el mismo código. Trazabilidad por episodio: `raw_dataset`, `raw_episode` y
`raw_bag`. Fuente: conocimiento 19 §5, §7.

**ADR-084 · Conservar todas las demos; la factibilidad se decide con el criterio físico.** Conversión sin
`--drop-flagged` (decisión del usuario); el conversor marca solo las demos con > 50 % de frames fuera del alcance (25
de 230). Para la ablación "todas frente a factibles" usar ≤ 5 % de frames fuera (137 demos). Fuente: AGENTS §23;
conocimiento 19 §4, §8.

**ADR-085 · Estado del dataset v8.** Crudo con 252 episodios (0–251, dos sesiones). Derivado y copia congelada
`_2026-11-27`: 230 demos y 95 429 frames, veredicto ENTRENABLE. El 21 % de los frames pasa el alcance del puente; 6
combinaciones celda × orientación sin final alcanzable (4·180, 7·+90, 7·180, 8·180, 9·−90, 9·180). REPETIR sin marcar
(requiere el OK del usuario): `episode_237`, `episode_248` y `episode_249`, todas a 180°. No mezclar con `v7_xarm5_v2`.
Fuente: STATE §2; conocimiento 19 §8–9.

## 10. Entrenamiento v8

**ADR-090 · Corrida `train_real_v8x5_relative_ee_e400` y época 125.** Copia congelada `_2026-11-27`; 207/23 demos por
episodio (semilla 42); 400 épocas = 530 800 pasos (5,4 veces los de v7) con la receta de ADR-061. Meseta desde la
época ~65. La 125 tiene el mayor F1 del done (0,761), para en 18/18 alcanzables con la menor cantidad de prematuras y
el menor p90 y máximo entre parada y meta, y es la que menos memoriza de las que siempre paran; en FDE pierde 0,36 mm
frente a la 400. Auto-stop 0,60 × 5. Fuente: conocimiento 20 §1, §6–7.

**ADR-091 · En v8 la velocidad constante es la vara alta.** FDE de validación 13,0 mm (v7: 21,3) porque las
trayectorias de DROID son suaves (0,9 mm de ruido frente a 8,8). La política la pierde en el promedio y gana en las
decisiones: dirección desde el reposo 50 % [36–67] frente a 22 % [9–34] de la dirección media; con imágenes de otra
demo el FDE sube 64–67 % (usa la visión). Fuente: conocimiento 20 §6, §8.

**ADR-092 · "Más épocas" no es una receta.** Con 207 demos la mejor fue la 125 (~166 mil pasos, el 31 % de la
corrida); para la ablación del paper bastan ~166 mil pasos. Monitoreo con `tools/train_with_monitor.sh` (entrenamiento
desacoplado con `docker exec -d`, tmux y `systemd-inhibit`) y `tools/training_monitor.py` (solo lectura).
Fuente: conocimiento 20 §2, §4, §7; STATE §4.

## 11. Índice CBM

**ADR-100 · Qué indexa CBM y por qué (2026-12-02).**
- `.gitignore` y las exclusiones globales de Git ganan siempre: un `!` en `.cbmignore` no re-incluye lo que git ignora
  (probado con CBM 0.12.1). Por eso los PDF de `bio/` quedan fuera; además CBM 0.12.1 no extrae texto de PDF (sufijo
  binario) y son ~124 MB de material de terceros. Su contenido útil ya está destilado en `.agents/knowledge/`.
- `.cbmignore`: fuera los binarios de `experiments/` (png, pdf, npz, npy, db) y sus datos en texto (tum, txt, csv,
  jsonl, log, done y ~2 300 claves JSON por corrida); quedan sus `.md` y `.yaml`. Fuera las mallas STL. Re-incluidos
  `deploy/` (CBM lo excluye por defecto) y `.claude/` (salvo `settings.local.json` y el symlink `skills/`; CBM no indexa
  `settings.json`).
- `.codebase-memory.json` (`extra_extensions`): `.xacro` → xml y `.rviz` → yaml; `.msg`, `.srv`, `.txt` y `.tex` como
  texto (markdown) para que entren en `search_code`, porque CBM no trae gramática de LaTeX ni del IDL de ROS.
- Resultado: 440 de los 1 467 archivos de git indexados (7 277 nodos, 18 960 aristas). `check_index_coverage` no
  muestra vacíos en código, `.md`, YAML, launch ni scripts: lo demás queda fuera a propósito (cbmignore, gitignore,
  sufijo binario) o no tiene parser (LICENSE, SHA256SUMS, `.gitkeep`, marcadores de `resource/`, `.dockerignore`).
  `parse_partial` benignos: `tools/hardware/v8_announcer.sh:53` y `tools/xarm5/real_trials/run_trial_fast.sh:26`
  (gramática de bash; no se pierde ninguna función) y `d435i_settings.yaml:1` (cabecera `%YAML:1.0` de OpenCV).
  `isaac_script.txt` es Python, pero se indexa como texto.
- Segundo proyecto CBM, `robo_imitate_isaac` (2026-12-02): `~/Documents/gits/robo_imitate/xarm_bringup/isaac/`, los
  scripts que Isaac Sim ejecuta para `tools/sim/run_headless_system.sh` (`headless_autorun.py`, `run_headless_stage.py`
  y copias de `tools/sim/`). Están sin versionar en robo_imitate. Consultarlo con `project: robo_imitate_isaac`.
- Dónde vive este ADR: en la base de CBM (`~/.cache/codebase-memory-mcp/<proyecto>.db`), fuera de git y en una carpeta
  de caché. Copia versionada: `.codebase-memory/adr.md`. Si se borra la base: `index_repository` en modo `full` y
  recargar el ADR con `manage_adr` (`update`) desde la copia. Mantener ambas iguales.
- CLI: `codebase-memory-mcp cli --quiet <herramienta> --<parámetro> <valor>`. Las salidas largas se cortan por
  `output_budget` (`has_more`): paginar o subir `--max-output-tokens` antes de concluir que algo no está indexado.
- Cómo aplicar: tras cambiar estas reglas, `index_repository` en modo `full`; actualizar este ADR por secciones con
  `manage_adr` (`set_sections`) y copiarlo a `.codebase-memory/adr.md`.

## 12. Sistema de punta a punta: programas por etapa

**ADR-110 · Mapa verificado (2026-12-02).** Todo programa versionado de cada etapa está en el proyecto CBM principal;
lo que no, va marcado con ⚠ y su motivo. Entre corchetes, el número de comando de AGENTS §7. Sin carpeta, los scripts
de las etapas 2–5 están en `tools/xarm5/`.

- **Entorno.** PC: contenedor `visuomotor_ros2` (Jazzy, repo montado en `/ros`), creado con `docker_ros2.sh init`
  (⚠ en la raíz, ignorado por git) y las funciones de `~/ros/ros2-cont` (⚠ fuera del repo); compilar con
  `colcon build --symlink-install` [1]. Cámara: `tools/hardware/run_vo_container.sh` y `setup_realsense_udev.sh`.
  Jetson: `deploy/jetson/` (imágenes, compose, `entrypoint.sh`, `scripts/setup_host.sh`). Simulación: contenedor
  `isaac-sim-6.0-wayland`.
- **1. Toma de demostraciones, real (D435i a mano).** Sesión: `tools/hardware/run_v8_session.sh` [41], con
  `v8_tmux.sh`, `v8_announcer.sh`, `v8_watch.sh` y `run_data_collection.sh` [15]. Nodo:
  `visuomotor_data_collection/visuomotor_data_collection/vo_collector_node.py` (+ `vo_episode_logic.py`,
  `vo_raw_recorder.py`, `vo_start_guide.py`, `vo_schedule.py`, `reach_monitor.py`, `start_anchor.py`). Launch:
  `visuomotor_bringup/launch/realsense_d435i_vio_collection.launch.py` y `realsense_d435i_vio.launch.py`,
  `visuomotor_data_collection/launch/vo_collector.launch.py`. Config: `visuomotor_data_collection/config/vo_data_collection_params.yaml`
  y `visuomotor_bringup/config/realsense/` (cámara, RTAB-Map, vista de HOME3, celdas, ArUco). Preparación:
  `tools/hardware/make_collection_schedule.py` [26], `make_v8_cells.py` [42], `adjust_v8_grid.py` [43],
  `make_home3_view_reference.py` [30], `read_camera_auto_settings.py` [27], `check_board_view.py` [31]. Control de la
  tanda: `tools/hardware/audit_v8_episodes.py`. Skill: `v8-handheld-demo-collection`.
- **1b. Toma de demostraciones, simulación (Lite6 en Isaac Sim).** `tools/sim/run_headless_system.sh` [10] →
  `visuomotor_data_collection/visuomotor_data_collection/pickup_approximate.py` (+ `utils/pid_controller.py`,
  `sim_collector_node.py`), `visuomotor_data_collection/launch/pickup_approximate.launch.py`,
  `visuomotor_data_collection/config/data_collection_params.yaml`, `visuomotor_bringup/launch/lite6_cartesian.launch.py`,
  `tools/sim/isaac_sim_daemon.py`, `tools/sim/sim_client.py` y la fusión `tools/merge_zarr_batches.py`. Dentro de
  Isaac: ⚠ `robo_imitate/xarm_bringup/isaac/headless_autorun.py` y `run_headless_stage.py`, sin versionar (proyecto
  CBM `robo_imitate_isaac`). El daemon prefiere esa copia de `run_headless_stage.py`
  (`tools/sim/isaac_sim_daemon.py:51`), que no es igual a la versionada `tools/sim/run_headless_stage.py`.
- **1c. Toma de demostraciones, real (xArm5 en Free-Drive; sin probar con hardware).** Desde el PC:
  `tools/xarm5/freedrive/fd_session.sh` [54–55], con `fd_announcer.sh` y `make_fd_beeps.py`. En la Jetson:
  `visuomotor_bringup/scripts/xarm5_freedrive_recorder.py` (+ `visuomotor_bringup/visuomotor_bringup/freedrive_logic.py`),
  `visuomotor_bringup/config/xarm5/xarm5_freedrive_recorder_params.yaml`, los servicios `~/free_drive_on/off` de
  `xarm5_bridge.py` y `deploy/jetson/docker-compose.freedrive.yml`. Armado: `build_freedrive_dataset.py`,
  `make_freedrive_training_set.sh` y `estimate_time_offset.py`; programa: `make_freedrive_schedule.py`. Pruebas sin
  hardware [53]: `check_freedrive_bridge.py`, `check_freedrive_pipeline.sh`, `fake_d435i_camera.py`,
  `make_synthetic_episodes.py` y `tests/test_freedrive_*.py`. Skill: `xarm5-free-drive-collection`.
- **2. Preparación de datos.** Orquestador `make_v8_training_set.sh` [45]: validación con DROID por demo
  (`validate_v8_batch.sh`, `validate_v8_episodes.py` [44], `tools/xarm5/vio_gt/export_bag_frames.py` [36] y
  `tools/xarm5/vio_gt/frameworks/learned/run_droid.py` en la imagen `visuomotor_learned_vo:v1` [37]) →
  `estimate_start_poses.py` [40] → `build_dataset_from_bags.py` → `convert_vio_dataset_to_xarm5.py` [16, 40] (con
  `visuomotor_bringup/config/xarm5/xarm5_dataset_alignment.yaml` y
  `visuomotor_core/visuomotor_core/dataset/trajectory_filters.py`) → `verify_training_dataset.py` [46] y
  `tools/verify_zarr_dataset.py`. Congelar: `freeze_training_set.sh` [47]. Calidad: `analyze_v8_dataset_quality.py`
  [48], `review_v8_trainability.py`, `analyze_vio_dataset_quality.py` [22], `analyze_xarm5_workspace.py` [20].
  Calibraciones que usa la conversión: `calibrate_hand_eye.py` [24], `tools/xarm5/vio_gt/calibrate_table_markers.py`
  [39] y la medición de la odometría en `tools/xarm5/vio_gt/` [32–38]. Skill: `droid-slam-offline-vio`.
- **3. Entrenamiento.** `visuomotor_core/train.py` [17, 47] con `visuomotor_core/visuomotor_core/`
  (`models/diffusion_policy.py`, `models/config.py`, `dataset/zarr_dataset.py`, `dataset/normalize.py`,
  `training/evaluation.py`, `utils/logger.py`). Lanzador y monitor: `tools/train_with_monitor.sh` [49] y
  `tools/training_monitor.py` [50]. Elección de la época: `tools/diagnose_policy_baselines.py` [19],
  `replay_policy_offline.py` y `check_policy_closed_loop_sim.py` [18], `analyze_policy_results.py` [52],
  `report_real_model.py` [51]. RL en simulación: `visuomotor_ros2/visuomotor_ros2/rl_train_node.py` (+ `gym_ros2_env.py`,
  `visuomotor_core/visuomotor_core/models/dppo_adapter.py`, `dppo_buffer.py`) y `visuomotor_ros2/launch/rl_training.launch.py`.
  ⚠ Los README (con el comando) y los informes de cada corrida quedan en `visuomotor_core/outputs/`, que git ignora;
  lo de los modelos desplegados está versionado en `deploy/jetson/model*/`.
- **4. Preparación de la inferencia en la Jetson.** Procedimiento: `deploy/jetson/README.md`. Imágenes
  `deploy/jetson/Dockerfile.realsense_base` y `Dockerfile.jetson` (xarm_ros2 fijado por commit), `docker-compose.yml` y
  `docker-compose.realsense.yml`. Modelos: `deploy/jetson/model/` (v8) y `deploy/jetson/model_v7/` (`config.json`,
  `training_meta.json`, `MODEL_CARD.md`, `SHA256SUMS`; los pesos no van a git), copiados con `lab.sh model-push`
  [25c]. Configuración: `deploy/jetson/config/jetson_policy_params.yaml`, `cyclonedds.xml`,
  `visuomotor_bringup/config/xarm5/xarm5_real_params.yaml` y `xarm5_pose_smoother_params.yaml`. Medición:
  `deploy/jetson/scripts/benchmark_jetson.py`. El repo de la Jetson se sincroniza con `git bundle`.
- **5. Inferencia y ensayos en el robot.** Nodos: `visuomotor_ros2/visuomotor_ros2/policy_node.py` (+
  `action_executors.py`), `visuomotor_bringup/scripts/pose_smoother.py`, `visuomotor_bringup/scripts/xarm5_bridge.py`
  (+ `visuomotor_bringup/visuomotor_bringup/xarm5_interface.py`) y `xarm5_teleop_marker.py`. Launch:
  `visuomotor_bringup/launch/xarm5_real.launch.py`, `d435i_camera.launch.py`, `xarm5_rviz.launch.py` y
  `visuomotor_ros2/launch/inference.launch.py`. Desde el PC: `tools/xarm5/real_trials/run_trial_fast.sh` [25b],
  `run_trial.sh` [25], `lab.sh` [25c] y `make_beeps.py`; métricas con `real_trial_metrics.py` y `plot_real_trial.py`;
  RViz remoto con `run_remote_rviz.sh`. En la Jetson: `tools/xarm5/real_trials/jetson/` (`stack.sh`,
  `policy_server.sh`, `preflight.py`, `go_home3.py`, `grab_home3.py`, `monitor.py`, `run_attempt*.sh`,
  `run_dry_run*.sh`, `record_dry_run.py`). Pruebas sin brazo: `check_xarm5_bridge.py` y `check_xarm5_teleop.py` (con
  `fake_xarm_driver.py`). Skill: `xarm5-real-robot-trials`.
- **Externo, fuera de CBM:** xarm_ros2 (imagen de la Jetson, `/opt/xarm_ws`), librealsense 2.59.1 y realsense-ros
  4.59.1, RTAB-Map, `imu_filter_madgwick`, DROID-SLAM (imagen `visuomotor_learned_vo:v1`), ORB-SLAM3 y Open3D (imágenes
  de `tools/xarm5/vio_gt/frameworks/`), Isaac Sim 6.0 y las escenas `.usda` de robo_imitate.
- **Fuera a propósito, ignorado por git y no forma parte del sistema:** scripts de una vez en la raíz (`fix_*.py`,
  `update_yaml.py`), notas (`COMANDOS_INFERENCIA_FAST.txt`, `plan_pose_smoother.md`) y
  `patch_dataset_done_flag.py` (⚠ generó `demonstrations_v7_done_fixed.zarr`, el dataset funcional de simulación).

## 13. Recolección en Free-Drive

**ADR-120 · Demos moviendo el xArm5 a mano en Free-Drive, con la pose de los encoders (2026-12-02).**
- El operador mueve el brazo en el modo 2 del controlador (Manual Mode, gravedad compensada) con la D435i en la
  brida; el recolector de la Jetson graba imagen, profundidad y `/xarm/robot_states` (~100 Hz).
- Por qué: sin DROID, sin extrínseca cámara-TCP y sin pérdidas ni deriva visuales; toda pose grabada es una pose real
  del brazo (en v8, el 21 % de los frames pasaba el alcance del puente) y la cámara ve lo mismo que en inferencia.
- Cómo aplicar: crudo por episodio (`npz` + `json` + `sha256`) en la Jetson → `fd_session.sh pull` (rsync sin
  sobrescribir + `sha256sum -c`) → crudo maestro `datasets/raw_freedrive/<ds>/` (ignorado por git; nunca se altera) →
  derivado `datasets/<ds>_xarm5.zarr` con las convenciones de v8 y `pose_source: xarm5_encoders`
  (`make_freedrive_training_set.sh`; lo reemplaza solo si pasa la verificación) → copia congelada para entrenar.
  Fuente: AGENTS §6.25; conocimiento 21 §1–3.

**ADR-121 · El puente es el dueño del modo y de la seguridad; Free-Drive apagado por defecto.**
- `free_drive_enabled: false` en `xarm5_real_params.yaml`; `fd_session.sh up` lo habilita por sesión
  (`free_drive_enabled:=true` por `BRIDGE_EXTRA_ARGS` → `lab.sh` → `stack.sh`). Los ensayos y el recolector v8 no cambian.
- Entrada (`~/free_drive_on`): desarmado, fuera de dry-run, estado fresco, sin error, juntas lejos del límite y carga
  del TCP medida (`free_drive_payload_measured`). Vigilante: latido de 1 s, error, salida del modo 2, 180 s, junta
  cerca del límite, estado perdido. Durante el modo se rechazan `~/arm` y los HOME.
- Toda salida debe CONFIRMAR `mode == 0`; si no, el puente conserva la bandera (sigue rechazando `~/arm`) y reintenta.
  El recolector vigila también la frescura de `~/status`: un `Bool` TRANSIENT_LOCAL conserva el último valor si su
  publicador muere; sin `~/status` durante 3 s para con `bridge_lost`.
- Cómo aplicar: nunca desactivar estas protecciones; ajustarlas en el YAML. Para salir del modo:
  `fd_session.sh emergency-exit` (con respaldo directo al driver). Fuente: conocimiento 21 §1, §4; manual
  `docs/xarm5_free_drive/README.md`, sección d.

**ADR-122 · Guardar crudo con los sellos de cada flujo y alinear al armar.** Imagen y robot llevan sus propios sellos;
el PC arma la rejilla de 20 Hz y corrige el desfase de relojes (`estimate_time_offset.py`; la mediana del piloto va en
`FD_ROBOT_TIME_OFFSET_S`). Los huecos que invalidan un episodio se miden con los sellos de los datos, no con la hora de
llegada. El recolector usa `SingleThreadedExecutor`: con 8 hilos el proceso se paraba 0,3–0,8 s. Fuente: conocimiento
21 §1, §3–4; `context.md`, lección 58.

**ADR-123 · Estado: probado en el brazo el 2026-12-03; la J5 no se libera en modo 2, y no se recolecta hasta
resolverlo.**
- *Sin hardware:* puente 43/43, cadena 56/56 y pytest 29/29.
- *En el brazo, sin recolector:* deriva 0 mm, 63 s moviendo a mano sin error, salto al salir 0,00 mm, latido perdido
  → modo 0 a 0,83 s.
- *C37* si el brazo está agarrado al entrar. Regla: manos fuera, más `hands_off_delay_s` y `entry_settle_s` en el
  recolector y `free_drive_settle_s` en el puente.
- *Frenos:* el operador los confirma con [B] (RViz: Release/Engage brakes).
- *Bloqueante:* la J5 se mantiene sostenida en modo 2 (2 valores distintos en 63 s). Diagnóstico con `fd_j5_test.sh`:
  sensibilidad 3 y 5, y luego Studio.
- *Pendiente:* carga pesada, desfase y 3 demos hasta LISTO.

Fuente: conocimiento 21 §5–7; STATE §4.

## 14. La profundidad como entrada de la política

**ADR-130 · No cambiar el modelo desplegado por la profundidad sin una ablación offline.** DP3 (cámara fija, L515)
no prueba la cámara en la muñeca. Con cámara móvil, iDP3 gana en generalización, no en su escena de entrenamiento.
La profundidad como 4.º canal tiene evidencia en contra (DP3, Point Cloud Matters). Los huecos de la D435i en la
herramienta al final de la demo (9 %, p90 18 %) son el riesgo principal (Rasool et al. 2026). Cómo aplicar:
- derivado con profundidad desde la caché de DROID (230/230 demos por `image_stamp`), con nombre fijo, verificado y
  congelado;
- brazos (desde el 2026-12-03, solo representaciones aprendidas: los rasgos escalares quedaron fuera por decisión
  del usuario): RGB, RGB + nube (marco de la cámara, tamaño fijo para el CUDA Graph), solo nube y supervisión
  auxiliar solo en entrenamiento (tipo LEAP);
- siguiente trabajo: la herramienta a otras alturas (datos de Free-Drive + ablación del estado), en
  `docs/plans/plan_generalizacion_altura.md`. El usuario eligió 5a (supervisión tipo LEAP, solo en entrenamiento)
  y dejó 5b (nube como entrada) de respaldo;
- se adopta solo si mejora el F1 del done o la dirección desde el reposo (IC bootstrap por demo) sin empeorar el ADE,
  y con la latencia medida en la Jetson.
Toda entrada nueva va en su propia clave `observation.*`, nunca en el estado de 8 D.
Fuente: conocimiento 22; AGENTS §6.26.

## 15. T1 e35 y T3 e35 en el robot real (2026-12-07)

**ADR-140 · Para la herramienta a otras alturas: T1 e35 (R1, sin estado) y T3 e35 (R2, dropout de z), entrenados con
v8 + v9 + Free-Drive.** e125 sigue en `/ros_ws/model` (no se reemplazó). T1 y T3 se suben por sesión con
`lab.sh model-push` a `/tmp/vtrials/models/` (se pierden al apagar la Jetson).
- Época 35 elegida por la reproducción offline de la ruta de la Jetson: menos fallas y, a igualdad, menor error de
  parada. Las épocas < 35 no se evaluaron.
- Con parada por el done (intentos 1–11): 11/11 paradas automáticas sobre la herramienta, a su altura.
- En modo libre (`DONE_MODE=free`, 12–42), el done cruzó 0,60 × 5 en 19/31 (T3 18/26, T1 1/5). Pasado el done, la
  política sigue bajando: la parada por el done es la que sostiene la pose.
- Límites:
  - se guía por el color: T3 fue a una caja naranja y el done la aceptó, aunque eligió la tijera frente a pinzas
    (3/3);
  - en el borde del alcance (x ≈ 0,65–0,70 m) el done no llega;
  - un intento bajó a z = 0,162 m.

**ADR-141 · Operación de ensayos.**
- Todo intento va en tmux, con `trial_tmux.sh` + `stop_key.sh` (S = parada suave).
- El piso del vigilante, 0,15 m, es obligatorio.
- El puente va a 8 cm/s y 0,8 rad/s, por argumento de lanzamiento; su techo duro es 0,20 m/s y 1,5 rad/s.
- La política se usa original: `te_k` 0 y `n_action_steps` 3. `te_k` > 0 o `n` 2 la hacen más lenta.
- Hay un solo puente: si el usuario lanzó el suyo, preguntar antes de detenerlo.
- Pendiente: T1 frente a T3 en las mismas posiciones fijas con la parada por el done, y un barrido offline de
  `n_action_steps` y de los pasos DDIM.

Fuente: `experiments/xarm5_real_trials/2026-12-07/NOTES.md`; AGENTS §6.27; context.md, lección 60; conocimiento 16 y
23 §8; skill `xarm5-real-robot-trials` v0.3.

## 16. Isaac Sim 6.0 en Docker rootful y rootless (2026-12-17)

**ADR-142 · El instalador de Isaac Sim (`docker/isaac/`) sirve para Docker rootful y rootless y usa siempre
X11 por cookie, sin `xhost +local:`.** La instalación verificada está en `practicas-Disc` con Docker rootless
29.10.1, GPU RTX 4090, datos en `/mnt/datadrive/hackbrian/docker_rootless/` y contenedor `isaac-sim-6.0-x11`
(`healthy`). El daemon rootful no se modifica (`telegraf` activo, `/etc/docker/daemon.json` intacto).
- Detección: `docker info --format '{{.SecurityOptions}}'` contiene `name=rootless`.
- Permisos de cachés: rootful `chown -R 1234:1234`; rootless `chown -R 1234:0` + directorios `2775`
  comprobado dentro del contenedor (en host queda `166769:bd 2775`). Nunca usar `1234:1234` en rootless.
- X11: `compose.x11-cookie.yaml` con `ISAAC_HOSTNAME` (debe coincidir con `xauth list`) y `ISAAC_XAUTH_COPY`
  (modo `640`, dueño `1234:0` en rootless o `1234:1234` en rootful); `refresh-x11` trunca dentro de un
  contenedor desechable para conservar el inodo del bind mount.
- Imagen: `pull` fija el digest `nvcr.io/nvidia/isaac-sim@sha256:68735a60...` y verifica `RepoDigests`
  (no comparar `.Id` en Docker 29); `create` no borra ni reemplaza y rechaza si el proyecto compose
  `isaac-sim-6` ya tiene otro contenedor para el mismo servicio.
- Limitación rootless: `slirp4netns --detach-netns` da internet pero no multicast/DDS ni puertos entrantes
  hacia el host/LAN/rootful; `visuomotor_ros2` debe estar en el mismo daemon rootless para DDS con Isaac.
- Configuración del host rootless (paquetes, `daemon.json` de usuario, `nvidia-config.toml` con
  `no-cgroups = true`, override de systemd con guarda `mountpoint`) documentada en
  `docker/isaac/README_DOCKER_ROOTLESS.md`; el instalador no la crea.

Fuente: conocimiento 24; `docker/isaac/README.md` y `README_DOCKER_ROOTLESS.md`; AGENTS §6.28; context.md,
lección 61.


## 17. RL en simulación v2 (DPPO, 2026-12-17)

- **Decisión:** ajustar con DPPO la DP base `train_500_dataV7_fixed` (entorno corregido, conocimiento 25), con éxito
  disperso, poses de entrenamiento en la caja de v7 más un anillo exterior (pesos 2:1, `experiments/rl_sim_v2/regions/train_v2.yaml`;
  el 1:2 de `train_v1` se cambió el 2026-12-18 antes de empezar: la base no se acerca a más de ~5 mm del casco y esas poses no dan señal)
  y recorte de x0 ±1,8 solo en x e y (`clip_sample_range_per_dim`).
- **Diseño experimental:** poses de evaluación preregistradas (`experiments/rl_sim_v2/eval_poses/v1/eval_poses.json`:
  100 test + 30 val por nivel id / ood_near / ood_far, validadas en simulación), números aleatorios comunes por
  (semilla, pose, paso), McNemar exacto, Newcombe pareado y Holm sobre los 3 niveles (`tools/sim/analyze_rl_eval.py`).
  Una semilla de entrenamiento; se evalúa `last/`.
- **Condición de comparación:** mismo equipo (`practicas-Disc`, RTX 4090) y mismo N = 3 en el entrenamiento y en las dos
  evaluaciones, porque la simulación no espera a la política (RTF ~0,22 con la política).
- **Operación:** `tools/sim/rl_supervisor.sh` (systemd de usuario) encadena `tools/sim/jobs/eval_base_test.env` ->
  `train_dppo_v7_sim_v2.env` (300 iteraciones o hasta el 2026-12-19 12:00 -03) -> `eval_final_test.env`; relanza y
  reanuda desde `last/`.
- **Resumen para el informe:** `tools/sim/summarize_rl_training.py` (episodios por nivel, poses rechazadas, KL, macros
  LaTeX, figura 2x2).
- **Métrica descartada:** `grasped` (`is_clamped`) se activa al cerrar en el aire; no se reporta como agarre.
- **Informe:** `informe_final_visuomotor_cd.tex`, entrega 2026-12-20. Detalle: `.agents/STATE.md` §1, conocimiento 25,
  `tools/sim/RL_SIM_README.md`, lección 63 de `context.md`.

## 18. Velocidad de la simulación y decisión de no cambiarla antes del informe (2026-12-18)

- Medido (portátil, una instancia, sin política; `experiments/rl_sim_v2/speed_probe/2026-12-18/`): 0,30× con el lanzador
  actual, 0,33× sin los flags RTX forzados, 0,32× con la ventana de Isaac. Cada actualización de Kit avanza un paso de
  física de 1/60 s; el límite es el hilo "Render Async" de Kit (CPU al 100 %), no la GPU. DLSS-FG, eco, resolución y
  `useFixedTimeStepping` no cambian el RTF. La recolección headless de v8 ya iba a 0,261× (`experiments.db`).
- Decisión del usuario (opción A): la cadena del informe (base, entrenamiento, evaluación final) sigue con la
  configuración y el código de `f931be0` en `practicas-Disc`, para que la base y el modelo afinado se midan igual.
- Camino a ≥ 1× (después): física 3 pasos por imagen (cámara a 20 Hz), reloj/juntas/comandos en `OnPhysicsStep`, avance
  sincronizado con el controlador cartesiano y pausa durante la inferencia; corregir antes el `timeStamp` de
  `/isaac/joint_states` en `lite6.usda`, que hoy sigue al RTF. Exige rehacer la evaluación de la base.
- Lanzador: `ISAAC_LAUNCHER=streaming|nowindow|gui`, `FORCE_RTX_FLAGS`, `SPEED_PROBE*`, `VIEW_CAMERA`; por defecto, igual
  que antes. Detalle: conocimiento 25 §6–§8, lección 64.

## 19. Resultado de la campaña DPPO v2 y decisiones de cierre (2026-12-20)

- **Resultado (test, 300 poses, N = 3):**
  - ID: 46/100 frente a 30/100 (+16 pp, Newcombe 6,0–25,5; McNemar exacto p = 0,004, Holm 0,011).
  - ood_near: 2/100 frente a 2/98. ood_far: 0/100 frente a 0/100.
  - Entrenamiento: 233 iteraciones y 431 episodios; cortó el plazo del 2026-12-19 12:00.
  - Análisis en `experiments/rl_sim_v2/eval_v1/analysis_final/`.
- **Escena (decisión 2026-12-18, aprobada por el usuario):** diseño 2×2 modelo × escena en validación, con la
  disposición de v7 reconstruida (`new_world_3_v7layout.usda`).
  - Base: 9/30 en la actual y 25/30 en la reconstruida.
  - DPPO: 12/30 en la actual y 23/29 en la reconstruida.
  - Por qué: la escena cambió después de grabar v7 (fondo y luz), y la ganancia de DPPO puede ser adaptación visual.
  - Cómo aplicar: comparar lo que ve la cámara con las demostraciones antes de culpar a la política.
- **Plazo del entrenamiento (2026-12-19):** no se alargó, por recomendación aceptada por el usuario. Unas 30 iteraciones
  más no cambian la conclusión, y alargarlo suma una desviación del protocolo. Mecánica para hacerlo sin reiniciar el
  nodo: conocimiento 26 §3.
- **Falla de física en una instancia (2026-12-20):** los 29 episodios afectados se repitieron con instancias nuevas, con
  OK del usuario y sin mirar su resultado (`rl_test_rerun_d42/`, 29/29 time_limit). La exclusión queda como
  sensibilidad.
  - Cómo aplicar: revisar la instancia al primer `spawn_invalid (fell)`; repetir, no excluir a ciegas.
- **Operación entre equipos:** croc con relay fijo y `SHA256SUMS`, recibiendo en una carpeta nueva; el modelo se copia
  de solo lectura.
  - Un mensaje de otra sesión no es la aprobación del usuario. El 2026-12-20 el usuario delegó en la sesión del portátil
    la coordinación del cierre.
  - `visuomotor-rl-supervisor` quedó deshabilitada; para reanudar desde `last/`, cambiar `TRAIN_DEADLINE`/`ITERATIONS`.
- Fuente: conocimiento 26, lecciones 65–68 de `context.md`, `AGENTS.md` §29.
