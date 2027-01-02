# AGENTS.md — Master Autonomous Agent Operational Contract

Este documento es el contrato maestro de operación y guía arquitectónica para **todos los agentes de Inteligencia Artificial** (Google Antigravity, OpenAI Codex/Operator, Anthropic Claude Code, Cursor, Windsurf, Copilot, etc.) que colaboren en el repositorio `visuomotor_ros2`.

Cualquier agente que inicie una sesión en este proyecto **DEBE leer este documento primero** y adherirse a sus directivas de manera estricta.

**Estado vivo:** después de este documento, leer `.agents/STATE.md` (qué corre ahora, datasets y modelos oficiales, pendientes y reglas vigentes del usuario). Se actualiza antes que nada al cerrar un hito o si el contexto se acerca al límite (skill `update-knowledge`, paso 0).

---

## 1. Misión del Proyecto y Topología Arquitectónica

El proyecto implementa un framework robótico de aprendizaje por imitación para **Políticas Visuomotoras Generativas (Diffusion Policy entrenada con el objetivo de DDPM y muestreada con DDIM)** sobre **ROS 2 Jazzy**.

El repositorio se divide en 5 paquetes desacoplados:
1. **`visuomotor_core`** (Python Puro / Off-ROS):
   - Redes neuronales (1D U-Net + ResNet-18 GroupNorm + Spatial Softmax + FiLM).
   - Dataloaders Zarr y script de entrenamiento (`train.py`).
   - *Regla inviolable:* Cero dependencias de ROS (`rclpy`, `ament`). Debe poder ejecutarse en cualquier cluster de GPU sin ROS instalado.
2. **`visuomotor_msgs`** (ament_cmake):
   - Definiciones de mensajes (`ActionChunk.msg`, `ObservationData.msg`) y servicios (`EpisodeTrigger.srv`).
3. **`visuomotor_data_collection`** (ament_python):
   - Recolección autónoma de datos (`pickup_approximate.py`) mediante generador experto FSM + PID Cartesiano + Respawn estocástico (Halton Quasi-Monte Carlo).
   - Generación de datasets en formato Zarr (`demonstrations_vX.zarr`).
4. **`visuomotor_ros2`** (ament_python):
   - Nodo de inferencia en tiempo real (`policy_node.py`).
   - Sincronización sensorial, normalización, inferencia por lotes y ejecutores de acción (`ActionExecutor`).
5. **`visuomotor_bringup`** (ament_cmake):
   - Launch files y descripciones URDF/hardware específicas (único silo donde se permiten particularidades del brazo o simulador).

---

## 2. Reglas Operativas del Entorno (No Negociables)

1. **Entorno Docker Obligatorio (Usuario `hackbrian` y Consentimiento Expreso):**
   - Todo lo relacionado con Python, ROS 2, scripts, entrenamiento, datasets y compilación opera dentro del contenedor Docker `visuomotor_ros2` (montado en `/ros`).
   - **Índice de contenedores y recetas Docker:** `docker/README.md` (qué contenedor, imagen y receta hay en cada máquina; un contenedor por función).
   - NUNCA ejecutes comandos de instalación o compilación de ROS directamente en el host Linux del usuario si alteran el entorno.
   - **Permisos de Usuario Obligatorios (`hackbrian@robot_dev`):** Los comandos dentro del contenedor DEBEN ejecutarse siempre bajo el usuario `hackbrian` (UID y GID 1000), indicado con su ID numérico (`-u 1000`), para preservar los permisos y evitar que los archivos generados queden como propiedad de `root`:
     ```bash
     docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "<comando>"
     ```
     Con el nombre (`-u hackbrian`) Docker responde `unable to find user hackbrian`: busca el nombre en el `/etc/passwd` de la imagen `osrf/ros:jazzy-desktop-full`, donde el 1000 se llama `ubuntu`. Dentro del contenedor, que monta el `/etc/passwd` y el `/etc/group` del host (`ros2-init` de `~/ros/ros2-cont`), el 1000 sí es `hackbrian`, y los archivos quedan como `hackbrian:hackbrian`. `./docker_ros2.sh exec` también entra con el ID numérico (`-u $(id -u):$(id -g)`); `-u 1000` suma además los grupos secundarios del 1000 en la imagen (video, dialout, plugdev, …).
   - **Condición de Consentimiento:** La IA ÚNICAMENTE ejecutará comandos en la terminal cuando el usuario lo exprese directamente en su instrucción. NUNCA ejecutes comandos proactivamente sin orden previa.
2. **Gestión de Git Exclusiva en el Host Local:**
   - **NUNCA ejecutes comandos de Git (`git status`, `git add`, `git commit`, `git config`, etc.) dentro del contenedor Docker.**
   - El control de versiones Git lo gestiona exclusivamente el usuario desde su entorno local en el Host.
3. **Protección de Datasets (alcance aclarado por el usuario el 2026-11-26):**
   - **Crudos** (lo que graba el recolector o la simulación, con sus bags; p. ej. `demonstrations_v7.zarr`, `demonstrations_real_v8.zarr` y `datasets/raw_bags/`): NUNCA se sobrescriben, borran ni alteran. Solo crecen (modo `AUMENTO`) y, con el OK explícito del usuario, se marcan episodios descartados (atributo, sin borrar datos).
   - **Funcionales** (los que entrenaron un modelo; p. ej. `demonstrations_real_v7_xarm5_v2.zarr` y las copias congeladas `<dataset>_<fecha>.zarr`): intocables. Para entrenar con un derivado, antes se congela una copia (`tools/xarm5/freeze_training_set.sh`) y se entrena con ella.
   - **Derivados** (los rehace un script desde el crudo; p. ej. `demonstrations_real_v8_xarm5.zarr`): nombre fijo, sin sufijos de versión. Su script los rehace completos y los reemplaza solo si pasan la verificación.
   - Una corrección de un crudo o de un funcional genera una copia explícita (ej. `demonstrations_v7_done_fixed.zarr`). Borrar un dataset que no sea derivado requiere el pedido explícito del usuario. Regla del usuario (2026-11-27): los datos que no se usan o son de prueba (p. ej. copias congeladas con las que nunca se entrenó) se borran, pero dejando registro (informe, conocimiento y memoria). Antes de borrar una copia congelada, comprobar que ningún `training_meta.json` la nombra.
   - **Archivo en el disco WD (2026-12-06, pedido del usuario):** lo que no se usa ahora está en `/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-06/`. Incluye datasets de prueba y de simulación (`demonstrations_v8.zarr`), `real_v7_xarm5` v1 y los modelos de simulación y pilotos. `demonstrations_v7_done_fixed.zarr` quedó SOLO en `/mnt/wdc/backup_bc/respaldo/`. Los zarr grandes van como `.tar` verificado miembro a miembro. Lista, método y comandos para restaurar: `experiments/dataset_archive/2026-12-06/README.md`. Restaurar antes de usar la simulación: `policy_params.yaml` y `rl_training_params.yaml` apuntan a corridas archivadas.
   - Los nuevos datasets crudos usan modo `"AUTO"`, que genera versiones incrementales (`demonstrations_v8.zarr`, etc.).
4. **Prohibición Total de Hardcoding:**
   - Ningún tópico de ROS, umbral numérico, duración de reset, tamaño de imagen o geometría de gripper debe estar quemado en código Python.
   - Todo debe declararse como parámetro ROS 2 y leerse de `visuomotor_ros2/config/policy_params.yaml` o `visuomotor_data_collection/config/data_collection_params.yaml`.
5. **Idioma de Comunicación:**
   - La comunicación con el usuario debe ser en **Español**, clara, técnica y concisa.
6. **Subagentes en Claude Code (2026-11-29, pedido del usuario):**
   - **Todo el razonamiento es del agente principal (Opus, última versión):** entender el pedido, diagnosticar, diseñar, decidir, analizar resultados con espíritu crítico y revisar; además valida y hace git. Los subagentes ejecutan tareas acotadas y no toman decisiones de diseño.
   - `lector` (Haiku, `.claude/agents/lector.md`): solo lectura y exploración, con evidencia `ruta:línea`.
   - `programador` (Sonnet, `.claude/agents/programador.md`): implementa lo planificado y lo prueba en el contenedor; no hace git.
   - En implementaciones y mejoras, la exploración la hace `lector` y la programación `programador`; el principal revisa el diff y las pruebas antes de cada commit.
7. **Sin atribución a IA (pedido del usuario, 2026-11-29):**
   - Ni `Co-Authored-By`, ni "Generated with…", ni nombres de modelos o asistentes como autores en commits, PRs, documentación o código.
   - En LaTeX (`.tex`) y en sus PDF está **estrictamente prohibido** (ver §6.7).
   - Claude Code lo aplica con `attribution` vacío en `.claude/settings.json`; los demás agentes deben respetarlo igual.

---

## 3. Especificación de Tensores y Dimensiones

### A. Observación Propioceptiva (`observation.state`) — 8 Dimensiones
Modela exclusivamente lo que los sensores físicos miden en el instante $t$:
* `state[0:3]`: Posición cartesiana actual del TCP $[X, Y, Z]$ en metros (referencia `link_base`).
* `state[3:7]`: Orientación del TCP como cuaternión $[q_x, q_y, q_z, q_w]$. Signo según `quaternion_hemisphere`: `qw_positive` ($q_w \ge 0$, histórico/simulación) u `home` ($\mathbf{q}\cdot\mathbf{q}_{\text{home}} \ge 0$, obligatorio con la garra del xArm5 hacia abajo, donde $q_w \approx 0$ y $q_w \ge 0$ es discontinuo). El checkpoint guarda la convención en `config.json`.
* `state[7]`: Estado medido de apertura del gripper (leído de `/joint_states`).

> [!CRITICAL]
> **Prohibición de Fuga Causal (Causal Leakage):**
> La 9ª dimensión (`done`) **JAMÁS debe formar parte de `observation.state`**. La observación es un sensor físico; la señal de parada es una decisión. Si se agrega a la entrada, la red aprende una dependencia circular y en inferencia requeriría un oráculo externo.

### B. Espacio de Acciones (`action`) — 9 Dimensiones
Modela la trayectoria futura predicha por la U-Net ($16 \times 9$):
* `action[0:3]`: Coordenadas objetivo $[X, Y, Z]$.
* `action[3:7]`: Cuaternión objetivo $[q_x, q_y, q_z, q_w]$ (normalizado en inferencia).
* `action[7]`: Comando de gripper ($0.0$ abierto, $\le -0.005$ cerrado).
* `action[8]`: **`done_flag` / Auto-Stop Neuronal** ($0.0$ = tarea en curso, $1.0$ = tarea completada).
* `action_representation` (en `config.json`): `absolute` (pose en el marco del estado) o `relative_ee` (pose relativa al efector actual, estilo UMI; `DiffusionPolicy` la recompone a absoluta con el estado observado, así que `policy_node` y `ActionChunk` no cambian).

### C. Observación Visual (`observation.image`)
* Formato: $[3, 256, 256]$ RGB normalizado en $[0, 1]$.
* ResNet-18 con `GroupNorm` + `SpatialSoftmax` (reduce a 64 keypoints latentes).

---

## 4. Mecanismo de Auto-Stop Desacoplado

El nodo de inferencia implementa dos capas independientes de detención:
1. **Auto-Stop Neuronal (Primario):**
   - Parámetros: `enable_neural_auto_stop: true` y `neural_auto_stop_threshold`, que fija cada YAML: `0.05` en simulación (`visuomotor_ros2/config/policy_params.yaml`, desde el 2026-10-12) y `0.60` durante 5 pasos (`neural_auto_stop_patience_steps`) en el xArm5 real (`deploy/jetson/config/jetson_policy_params.yaml`, que la Jetson monta como `policy_params.yaml`). El `0.5` de `policy_node.py` solo rige si ningún YAML lo fija.
   - Las evaluaciones en simulación (`tools/compare_models.py`, `tools/evaluate_convergence_checkpoints.py`) y la recompensa de `gym_ros2_env.py` no leen ese YAML: usan su propio `neural_auto_stop_threshold`, `0.50` por defecto (el valor de los resultados previos), con una puerta de distancia a Home. El RL y `evaluate_convergence_checkpoints.py` lo leen de `visuomotor_ros2/config/rl_training_params.yaml`, y las dos herramientas aceptan `--neural_auto_stop_threshold` (p. ej. `0.05`, para medir lo que haría `policy_node`).
   - Se activa cuando la red predice `action[8] >= neural_auto_stop_threshold`.
   - Congela el brazo en su posición final y retiene el gripper en su estado.
2. **Auto-Stop Heurístico (Respaldo):**
   - Parámetros: `enable_heuristic_auto_stop: false`, `auto_stop_variance_threshold: 1.0e-7`, `auto_stop_patience_steps: 20`.
   - Se activa si la varianza del movimiento del brazo cae por debajo del umbral durante la ventana de paciencia.
3. **Monitoreo en Logs:**
   - Durante inferencia regular: Log a 1 Hz reportando acción XYZ, estado del gripper y valor de la 9ª dimensión vs umbral.
   - Al activarse: Log explícito con el valor exacto de la 9ª dimensión que disparó la parada.
   - En estado congelado (`DONE`): Log periódico cada 2 s reteniendo el valor y motivo exacto que detonó la parada.

4. **Telemetría y Métricas en Tiempo Real (rqt_plot) y Offline (CSV + Matplotlib):**
   - **Tópicos de Inferencia (`/policy/metrics/`):** `done_flag`, `done_threshold`, `gripper_cmd`, `gripper_state`, `tracking_error_xyz`, `tcp_speed_m_s`, `action_variance`, `dist_to_home`, `tcp_cmd_xyz`, `tcp_actual_xyz`.
   - **Tópicos de RL (`/rl/metrics/`):** `instant_reward`, `episode_reward`, `critic_value`, `done_flag`, `pseudo_force`, `dist_hover`, `dist_target`, `r_approach`, `r_orient`, `r_grasp`, `r_transport`, `iter_mean_reward`, `iter_policy_loss`, `iter_critic_loss`, `iter_approx_kl`.
   - **Guardado Offline:** Ambas modalidades generan archivos `.csv` tabulares y curvas en `.png` y `.pdf` renderizadas con backend headless (`Agg`) de `matplotlib` para evitar conflictos con entornos sin display X11.

---

## 5. Dataloaders e Ingesta de Datos

1. **Horizon Truncation Bug & Solución Copy-Padding (`zarr_dataset.py`):**
   - Debido a que la red predice $H_{act} = 16$ pasos hacia el futuro, un slicing directo descartaría los últimos 16 frames de cada demostración.
   - En datasets con señal de término al final, esto borraría el 100% de las muestras de `done = 1.0`.
   - *Solución obligatoria:* Implementar siempre **Copy-Padding** replicando el último frame hasta completar los 16 pasos cuando la ventana supere el fin del episodio.
2. **Recolección en `pickup_approximate.py`:**
   - Mantener `record_done_flag: true`.
   - En la fase `HOLD_TARGET` (3.5 segundos en destino), el flag se inyecta en `1.0`.
   - Al guardar el episodio, asegurar un piso garantizado de mínimo 2.0 segundos (40 frames a 20 Hz) con `done = 1.0`.

---

## 6. Metodología Científica, Benchmarking y Logging Off-ROS

1. **Los Dos Ejes Fundamentales de Investigación (Papers):**
   - **Eje 1 (Demostrador Experto de Datasets):** Comparación sistemática de datasets generados por el PID cartesiano (piloto actual) frente a demostradores SOTA (Model Predictive Control / cuRobo GPU MPC, y Cartesian Impedance Control / CRISP).
   - **Eje 2 (Paradigma de Aprendizaje):** Comparación empírica formal de **Solo Diffusion Policy (Behavior Cloning)** frente a **Diffusion Policy + RL Fine-Tuning (DPPO)**.
   - *Matriz Factorial:* Toda serie experimental cruzará $(D_{\text{experto}}) \times (\text{Algoritmo})$ evaluada sobre $N \ge 100$ episodios bajo semillas idénticas Halton QMC.
2. **Estándar de Logging y Benchmarking Off-ROS (`visuomotor_core`):**
   - Todo módulo Off-ROS implementa obligatoriamente `visuomotor_core.utils.logger`:
     - `configure_logging(level=logging.DEBUG, log_file="run.log")`: `coloredlogs` enriquecido con milisegundos, número de línea e hilo.
     - `@contextmanager def benchmark(name, log, track_gpu=True)`: timing nanosegundo (`time.perf_counter_ns()`), formato legible (`humanize.precisedelta`) y monitoreo de VRAM pico GPU (`torch.cuda.max_memory_allocated()`).
     - Prohibición estricta de `rclpy` en `visuomotor_core` y de `print()` informales en bucles de producción.
3. **Calibración Propioceptiva y Respawn Determinista:**
   - Umbral de agarre calibrado: `pseudo_force_clamped_threshold: 0.000700` ($0.7\text{ mm}$).
   - Certificación en vuelo: $\Delta z \ge 8\text{ cm}$ con garra cerrada valida `is_clamped = True` incondicionalmente.
   - Respawn bifásico: pulso con elevación ($Z+4\text{ cm}$, $\pm 0.5\text{ mm}$ jitter) para invalidar el filtro `last_lin_processed` de Isaac Sim, seguido de 2.0s de estabilización gravitacional en Home y purgado de semáforo de cámara.
4. **Base de Datos Relacional SQLite Fail-Safe (`experiments/experiments.db`):**
   - Conexión automática no intrusiva en `train.py`, `rl_train_node.py`, `pickup_approximate.py` y `evaluate_policy.py`.
   - Protección integral con `try/except` para garantizar que fallos en la base de datos nunca detengan el entrenamiento ni el guardado de checkpoints.
   - Consulta instantánea en terminal: `python3 tools/experiment_tracker.py summary`.
5. **Modelo Cinemático TCP y Offset de Pinza ($79.0\text{ mm}$):**
   - En `GymROS2Env`, la proximidad se calcula desde el Tool Center Point proyectando la orientación $\mathbf{q}$:
     $$\mathbf{v}_z = [2(q_x q_z + q_w q_y), 2(q_y q_z - q_w q_x), 1 - 2(q_x^2 + q_y^2)], \quad \mathbf{p}_{\text{tcp}} = \mathbf{p}_{\text{ee}} + \mathbf{v}_z \cdot 0.079$$
   - Esto evita mediciones artificiales de $\sim 80\text{ mm}$ desde la brida y reporta el contacto físico real ($0.88 - 7.14\text{ mm}$ en agarres exitosos).
6. **Protocolo de Benchmarking Pareado y Tratamiento de Outliers:**
   - Comparación determinista pareada (Solo DP vs. DP + RL) bajo semillas Halton QMC compartidas (`tools/compare_models.py`).
   - Generación de panel gráfico $2 \times 3$ en alta resolución (PNG 300 DPI y PDF) con escala logarítmica en distancia mínima de contacto, zoom inteligente en rango nominal para error terminal y duración, y badges explícitos para outliers.
   - Herramienta desacoplada sin simulación: `tools/replot_benchmark.py`.
   - Habilidad operativa documentada en `.agents/skills/visuomotor-benchmark-evaluator/SKILL.md`.
7. **Estándar Editorial Científico, Diagramación TikZ y Estadística No Paramétrica:**
   - Erradicación de sesgos y metalenguaje de IA (*"según la rúbrica"*, *"entrega final"*, hipérboles) en favor de prosa académica humana, sobria y directa en tercera persona o pasiva refleja.
   - *Sin atribución a IA en LaTeX (estrictamente prohibido):* ni `Co-Authored-By`, ni "Generated with…", ni nombres de asistentes o modelos en el `.tex` (texto, comentarios, metadatos) ni en el PDF compilado. Comprobación en la skill `scientific-latex-reporting` §2.F.
   - Consistencia aritmética y dimensional en esquemas vectoriales de redes neuronales ($2 \times 64\text{D} + 16\text{D} = 144\text{D}$ para $T_{\text{obs}}=2$) y resolución geométrica de colisiones en aristas (`[midway, right=4pt]`).
   - Fundamentación estadística formal del test de rangos con signo de Wilcoxon para distribuciones asimétricas y *outliers* cinemáticos en robótica manipuladora.
   - Reconciliación empírica con telemetría real: justificación de dinámicas de divergencia KL discretas acotadas por el recorte de PPO y la regularización hacia la política base ($\lambda_{\text{BC}}$; en sim v2, recorte de 0,001 a 0,01 y MSE contra la U-Net base, sin demostraciones: conocimiento 26 §10), diferenciación entre retornos por lote y episodios individuales, y cita de DPPO fundacional (Allen Z. Ren et al., ICLR 2025).
   - Habilidad operativa documentada en `.agents/skills/scientific-latex-reporting/SKILL.md` y memoria modular en `.agents/knowledge/06_scientific_latex_reporting_and_tikz.md`.
   - *Bibliografía de documentos oficiales (pedido del usuario, 2026-12-22):* nunca citar arXiv ni otros preprints (TechRxiv,
     SSRN, bioRxiv, OSF, Research Square), ni por DOI ni por URL. Si el trabajo tiene versión publicada (revista, congreso
     o informe institucional), se cita esa, con su DOI o su URL oficial. Si no la tiene, se excluye, y la afirmación se
     respalda con otra fuente oficial o se retira.
   - *Escritura científica general (skill v2.0, 2026-12-20; alias `scientific-writing-architect`):* CARS/OCAR, Gopen y Swan, protocolos por sección (IMRaD), coherencia longitudinal, revisión por pares, respuesta a árbitros, presentaciones y reglas ES/EN, en `references/scientific_writing_protocol.md` de la misma skill (registrada en `.claude/skills/`). Las reglas del repo mandan sobre el protocolo general (su §0).
8. **Evaluación Avanzada SOTA y Cuantificación de Incertidumbre en Políticas Generativas:**
   - Superación del dilema multimodalidad vs. incertidumbre epistémica (Diff-DAgger / consistencia de score y desacuerdo en campo de velocidades).
   - Predicción Conforme (PlanCP) para tubos de trayectoria con garantía matemática de cobertura libre de distribución ($1 - \alpha = 95\%$).
   - Escalado en tiempo de inferencia (*Test-Time Scaling / Best-of-N*) con el Crítico $V_\phi$ como verificador de trayectorias generadas en paralelo.
   - Diagnóstico interpretable de modos de fallo mediante AdaBoost con tocones de decisión sobre telemetría tabular.
   - Memoria modular documentada en `.agents/knowledge/07_sota_visuomotor_evaluation_and_uncertainty.md`.
9. **Visión 3D (DP3) y Rigor Metodológico en Machine Learning:**
   - Transición hacia 3D Diffusion Policy (DP3) con nubes de puntos dispersas ($512/1024$ pts por FPS), `DP3Encoder` sin T-Net ni BatchNorm (con LayerNorm), recorte espacial de volumen de trabajo y predicción de muestra ($x_0$).
   - Rigor en datos secuenciales: prohibición de partición por fotogramas (*data leakage* temporal), partición estricta por episodios completos (split 80/20), test de sanidad de sobreajuste (Ley de Kolter) y normalizaciones independientes de batch size (`LayerNorm` / `GroupNorm`).
   - Memoria modular documentada en `.agents/knowledge/08_3d_diffusion_policy_and_ml_rigor.md`.
10. **Transferencia Sim-to-Real: Few-Shot Fine-Tuning y Políticas Residuales (ResiP/TRANSIC):**
   - Espacio de acción cartesiano de alto nivel ($16 \times 9$) absorbe el $90\%$ de discrepancias inerciales y de torque motor, focalizando la brecha en visión y contacto mecánico.
   - SOTA en Fine-Tuning: prevención de olvido catastrófico mediante Co-Fine-Tuning ($20\%$ real, $80\%$ sim) y LoRA en capas visuales.
   - SOTA en Residual Policy Learning: desacoplamiento en macro-planificador congelado $\pi_{\text{sim}}$ y residuo reactivo $\pi_{\text{res}}$ acotado con $\pm \delta_{\max} \tanh(\cdot)$ para micro-contacto y cumplimiento fino (ResiP / TRANSIC).
   - Memoria modular documentada en `.agents/knowledge/10_sim_to_real_finetuning_and_residual_policies.md`.
11. **Aceleración Headless con Real-Time 2.0 (RTPT) + NVIDIA DLSS Performance (x2) y Eco Mode:**
   - En Isaac Sim 6.0, el modo "Real-Time 2.0" de la GUI mapea al backend nativo `RealTimePathTracing` (`RTPT`).
   - Parámetros canónicos inyectados en Kit CLI y `carb.settings`:
     - Eco Mode: `/rtx/ecoMode/enabled = true`
     - Super Resolution: `/rtx/post/aa/op = 3` (`DLSS`)
     - Modo DLSS: `/rtx/post/dlss/execMode = 0` (`Performance`)
     - Frame Generation (x2): `/rtx/dlss/frameGeneration = true`, `/rtx-transient/dlssg/enabled = true`, `/rtx-transient/internal/dlssg/rtpt/interpolatedFrameCount = 1`
   - *Protección crítica de Hydra (Zero-Crash):* Prohibición absoluta de invocar `CreateAttribute` sobre prims de texturas de render activo en tiempo de carga (`_MarkSprimDirty` crash en `changeTracker.cpp`); actualización en memoria RAM restringida a prims y atributos existentes.
12. **Calibración Cinemática Óptima ($0.20\text{ m/s}$), Tiempos FSM y Realidad de `frameSkipCount`:**
   - *Velocidad cartesiana calibrada:* `max_speed_m_s: 0.20` representa la frontera Pareto óptima entre dinamismo y estabilidad (suprime oscilaciones inerciales en `ALIGN_ROTATION` y amortigua el contacto fino durante `SETTLE`, logrando un ciclo de ~56 s de pared).
   - *Tiempos de FSM y Piso de Término:* `wait_time_s: 0.8`, `reset_joints_duration_s: 1.5`, `settle_time_s: 0.1` y `hold_target_time_s: 2.0` (garantizando exactamente 40 frames de `done = 1.0` a 20 Hz).
   - *Realidad de `frameSkipCount`:* En Isaac Sim 6.0, `frameSkipCount` en `OgnROS2CameraHelper` está deprecado y solo descarta la publicación en DDS post-render, sin reducir pasadas de Hydra en GPU (el RTF físico se mantiene en $0.33\times$). La aceleración real se deriva de headless, DLSS Performance, reajuste en RAM a 256x256 y cinemática optimizada.
   - Habilidad operativa estandarizada en `.agents/skills/headless-experimentation-workflow/SKILL.md`.
13. **Recolección Concurrente Paralela Dual (2 Instancias), Watchdog Auto-Heal y Fusión Atómica Zarr:**
   - Para saturar de forma eficiente la GPU (RTX 4060 Laptop 8GB VRAM al ~60%) y duplicar el rendimiento de recolección, `run_headless_system.sh collect --instances 2` despliega 2 instancias de Isaac Sim Headless + ROS 2 desacopladas (`ROS_DOMAIN_ID=42` / Kit 8211 y `ROS_DOMAIN_ID=43` / Kit 8212).
   - *Aislamiento por Procesos:* Las rutinas de limpieza y reinicio filtran `/proc/$pid/environ` por `ROS_DOMAIN_ID` para no afectar instancias hermanas.
   - *Watchdog Auto-Heal (140 s):* Reinicia en caliente instancias desfasadas o divergentes sin detener la recolección paralela.
   - *Fusión Atómica Zarr (`tools/merge_zarr_batches.py`):* Cada instancia graba en shards temporales (`_batch_1.zarr`, `_batch_2.zarr`). Al finalizar, un merge indexa y aplana los episodios consecutivamente (`episode_0` .. `episode_N-1`), garantizando compatibilidad 100% con los dataloaders estándar sin partición jerárquica.
14. **Determinación de Convergencia y Criterios de Parada SOTA (Stopping Criteria):**
   - En entrenamiento supervisado de políticas de difusión, el ruido intrínseco del mini-batch ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, $k \sim \mathcal{U}(0, K-1)$) genera fluctuaciones estocásticas ($\sigma/\mu \sim 15\%$). Los criterios de parada deben evaluar la dinámica sobre la curva suavizada ($\text{EMA}, \alpha=0.05$) o sobre pérdidas por época.
   - *Desacoplamiento de Dos Regímenes:*
     - *Régimen 1 (Codo Kneedle / Curvatura Máxima):* Marca la adquisición de macro-trayectorias (Época $\sim 2.60$, Paso 390, Loss $\sim 0.134$).
     - *Régimen 2 (Consenso Asintótico Pareto):* Convergencia fina y destreza de agarre sostenida por Gradiente Plano ($|d\mathcal{L}/dt| < 3\times 10^{-5}$), Varianza $RSD < 2.5\%$, Prechelt $P_k < 25$, Mejora Relativa $\Delta \mathcal{L}/\mathcal{L} < 0.5\%$ y Gap EMA $< 3\%$ (Época $\sim 19.57$, Paso 2,935, Loss $\sim 0.0336$).
   - *Sincronización Dual Sincronizada:* $\text{epoch} = \text{step} / N_{\text{steps\_per\_epoch}}$. Prohibición de offsets de índice ordinal que reporten épocas ficticias fuera del rango total ejecutado.
   - *Módulo y Memoria:* `visuomotor_core/visuomotor_core/analysis/stopping_criteria.py` y `.agents/knowledge/12_training_convergence_and_stopping_criteria.md`.
15. **Evaluación Multi-Checkpoint, Corrección Geométrica de Auto-Stop y Frente de Pareto Físico:**
   - *Calibración de Evaluación:* Umbral de auto-stop ajustado a $\le 5\text{ cm}$ para objetos sujetos (`arrival_thresh`), descuento formal de los $79\text{ mm}$ del efector final ($\mathbf{p}_{\text{obj\_target}} = \mathbf{p}_{\text{home}} - [0, 0, 0.079]$) y criterio ampliado para sujeción física firme (`is_clamped = True`).
   - *Fenomenología y Frente de Pareto (`train_v8_300data`):* Identificación empírica de 3 fases: sub-ajuste (época 10, $0\%$), meseta de destreza y mínima latencia (épocas 50 a 200, $33.3\%$ éxito, $E^* = 50$, época 150 con tiempo récord de $99.5\text{ s}$), y sobreajuste motor severo (épocas 250 a 300, $0\%$ éxito por desincronización de garra).
   - *Memoria Modular:* `.agents/knowledge/13_multicheckpoint_evaluation_and_pareto_convergence.md`.
16. **Prohibición de Datasets Hardcodeados, Doble Eje X Obligatorio y Protección de Pesos:**
   - *Dataset Dinámico Obligatorio:* Ninguna herramienta analítica o de visualización puede asumir o tener quemado en strings el nombre del dataset (ej. `demonstrations_v8.zarr`). Toda función debe parametrizar `dataset_name` y reflejar el dataset real evaluado en títulos y leyendas.
   - *Doble Eje X Sincrónico:* Todo gráfico de pérdida temporal debe mostrar de forma explícita el eje X inferior en **Pasos de Optimización** y el eje X superior en **Épocas de Entrenamiento** ($1\text{ Época} = N\text{ Pasos}$).
   - *Inviolabilidad de Pesos:* Las herramientas de análisis, graficado y re-evaluación operan estrictamente en modo de solo lectura sobre los checkpoints y `model.safetensors`.
   - *Memoria Modular:* `.agents/knowledge/14_historical_convergence_and_noise_floor.md`.
17. **Odometría Visual e Inercial con RTAB-Map, RealSense D415 (VO) y D435i (VIO):**
   - *Arquitectura Desacoplada:* Captura manual de aproximación (*approaching*) en hardware real. Soporta dos modalidades independientes y coexistentes:
     - **D415 (VO puro):** [d415_camera_params.yaml](file:///home/hackbrian/Documents/gits/visuomotor_ros2/visuomotor_bringup/config/realsense/d415_camera_params.yaml) + [realsense_d415_vo.launch.py](file:///home/hackbrian/Documents/gits/visuomotor_ros2/visuomotor_bringup/launch/realsense_d415_vo.launch.py). Medido en reposo: $30.63\text{ Hz}$, jitter $0.394\text{ mm}$, $300.5\text{ inliers}$. Que los puntos se anclen al patrón IR no está verificado; si ocurriera, sería un defecto, porque el patrón se mueve con la cámara.
     - **D435i (odometría RGB-D con el marco inicial alineado a la gravedad por el IMU BMI085):** [d435i_camera_params.yaml](file:///home/hackbrian/Documents/gits/visuomotor_ros2/visuomotor_bringup/config/realsense/d435i_camera_params.yaml) + [rtabmap_vio_params.yaml](file:///home/hackbrian/Documents/gits/visuomotor_ros2/visuomotor_bringup/config/realsense/rtabmap_vio_params.yaml) + `imu_filter_madgwick` + [realsense_d435i_vio.launch.py](file:///home/hackbrian/Documents/gits/visuomotor_ros2/visuomotor_bringup/launch/realsense_d435i_vio.launch.py). `rgbd_odometry` F2M (GFTT/ORB sobre la imagen RGB, PnP + RANSAC, subpíxel 5×5/15, Kalman), con `GuessMotion: false` y `BundleAdjustment: 1` (era 0; el ajuste de haces ganó al medirlo con el xArm5 el 2026-11-24, lección 47 de `context.md`; pendiente validar en vivo). El IMU solo alinea el marco inicial con la gravedad (`wait_imu_to_init`): no es un VIO acoplado. Origen en la cámara (`Odom/AlignWithGround: false`). **Precisión sin medir contra referencia:** las cifras de jitter y 0 % de pérdidas se tomaron en reposo y no representan la toma real (ver §20 y `context.md` lección 43).
   - *Recolector FSM a 20 Hz:* `vo_collector_node.py` v3 (2026-11-24; v2 del 2026-11-23):
     - rejilla regular de 20 Hz con sellos de tiempo, pose interpolada y la imagen de sello más cercano;
     - la odometría nula de RTAB-Map se marca como perdida (nunca se guarda como pose);
     - `reset_odom` al empezar cada episodio;
     - done verificado (quieto y ≥ `min_hold_duration_s`, sin forzarlo en frames en movimiento);
     - control de calidad que bloquea el guardado: [D] descartar o [F] forzar;
     - metadatos de trazabilidad;
     - **v3:** guía de inicio a la vista de HOME3. Compara los ArUco de la mesa con `home3_view_reference.yaml`,
       generado desde los intentos reales. Muestra la imagen `~/start_guide` y no empieza fuera de tolerancia;
       [I] empieza igual y queda registrado.
     - **v3, opcionales:** inicio automático (vista alineada y quieta), guardado automático (quieta al final), aviso de
       velocidad > 0,15 m/s y programa de celdas × orientaciones (`schedule_file`).
     - **v3.1 (2026-11-25):** el bag crudo empieza en ARMING (`raw_bag_preroll_arming: true`), con la cámara QUIETA mientras se reinicia la odometría. Con las demos A MANO, es la única pausa natural, y da los frames y el acelerómetro para la pose REAL de inicio (`estimate_start_poses.py`).
     - **v3.2 (2026-11-26):** el guardado automático en modo `imu` espera también a que el GIRO esté quieto (antes guardaba con la traslación quieta y el giróscopo rechazaba la demo completa: 4 de 46 intentos; después, 0 de 82); el aviso de alcance se calla con la cámara quieta y con la demo esperando [S]/[D] (`reach_mute_when_still`); la voz anuncia la meta de la sesión (`V8_GOAL=112 tools/hardware/v8_tmux.sh collect`).
     - **Logs en rclpy:** nunca `(warn if x else info)(msg)` en una misma línea. Si la severidad cambia entre
       llamadas, rclpy lanza `ValueError` y se cae el ejecutor; al recolector v2 le pasaba con el primer frame perdido.
     - **Recompilar tras cambiar el código o el YAML:** `install/visuomotor_data_collection` es una copia.
     - **Medición de la odometría** (sin robot): tablero ChArUco A3 9×7 de 36 mm y bags MCAP.
       - El tablero se usa solo en las corridas de medición, en el centro de la mesa.
       - Las demos v8 se graban sin tablero, con la misma escena que v7 y que los ensayos.
       - `check_board_view.py` comprueba que se vean las 48 esquinas desde HOME3.
       - `record_vio_bag.sh` graba las corridas.
       - `evaluate_pose_estimates.py` compara contra el tablero.
       - `replay_odometry_candidates.py` reprocesa los mismos bags con cada candidato.
       - `make_synthetic_vio_bag.py` genera un bag con verdad conocida para probar la cadena.
       - Plan en `docs/plans/plan_d435i_herramienta_demostraciones.md`, sección "Trabajo sin el robot".
     - **Otros frameworks (2026-11-25, `tools/xarm5/vio_gt/frameworks/`, cada uno en su imagen Docker):** sobre los 8
       bags con el robot como referencia, gana **DROID-SLAM RGB-D** (`filter_thresh` 1,0). Mediana 10,9 mm, p90 14,7,
       máx 17,0, 0 % de pérdidas y 100 % de frames a ≤ 20 mm, incluso donde RTAB-Map y ORB-SLAM3 se pierden.
       - Con un factor de profundidad de 0,986 (validado dejando una corrida fuera) baja a 7,9 / 11,5 / 15,0 mm.
       - Solo offline: 3,9 GB de GPU y ~2 min por demo. La guía en vivo sigue con RTAB-Map.
       - ORB-SLAM3 se pierde cerca de la mesa (y sus modos inerciales no inicializan con el robot lento); Open3D
         deriva; DPVO no cabe en 8 GB.
       - Detalle en `context.md`, lección 48. Decisión con argumento práctico y teórico, y registro de experimentos para el paper: `.agents/knowledge/18_vio_estimator_selection_droid_slam.md`. Uso: skill `.agents/skills/droid-slam-offline-vio/SKILL.md`.
     - **Anclaje con la pose REAL de inicio (2026-11-25):** el conversor ya no tiene por qué suponer que cada demo empieza en HOME3 (en v7: 32° ± 6° frente a 24,6°). `estimate_start_poses.py` usa PnP con los ArUco de la mesa (triangulados con el robot en `table_markers.yaml`) y la inclinación del acelerómetro; el conversor v3 la aplica con `--start-poses`. Contra el robot: 11 mm / 0,6°, y 5 mm / 0,55° en 8 inicios en HOME3. v7 no se reancla (256 px y sin IMU). Lección 49 de `context.md`; comandos 39–40.
     Imagen 256×256 RGB; estado 8D sin fuga causal; acción 9D. Lanzadores de recolección dedicados: [realsense_d415_vo_collection.launch.py](file:///home/hackbrian/Documents/gits/visuomotor_ros2/visuomotor_bringup/launch/realsense_d415_vo_collection.launch.py) y [realsense_d435i_vio_collection.launch.py](file:///home/hackbrian/Documents/gits/visuomotor_ros2/visuomotor_bringup/launch/realsense_d435i_vio_collection.launch.py).
   - *Lanzador y Permisos USB/Sysfs:* `tools/hardware/run_vo_container.sh` con passthrough dinámico de `/dev`, `/sys` y `/dev/bus/usb`, y preservación estricta de propiedad de archivos (`hackbrian:hackbrian`, UID 1000). Script de configuración udev: `tools/hardware/setup_realsense_udev.sh` (con desactivación de `iio-sensor-proxy` para evitar contención del sensor inercial).
   - *Memoria Modular:* `.agents/knowledge/15_visual_odometry_rtabmap_realsense.md`.
18. **Manipulador Real xArm5 (UFACTORY, 5 GDL) en Jetson Orin Nano:**
   - *Cadena:* `policy_node` → `target_frame_raw` → `pose_smoother` → `target_frame` → `xarm5_bridge` → `/xarm/set_servo_cartesian` (modo 1). TF `link_base→xarm_tcp` y `/visuomotor/gripper_joint_states` (escala de la política) los publica el puente.
   - *Seguridad obligatoria:* el puente arranca **desarmado** y con `dry_run: true`; solo `~/arm` habilita movimiento. Caja de trabajo, límites de velocidad, rechazo de objetivos lejanos, watchdog y desarme ante error del controlador. Nunca desactivar estas protecciones en código; ajustarlas en `visuomotor_bringup/config/xarm5/xarm5_real_params.yaml`.
   - *5 GDL:* orientación 6D no alcanzable. `orientation_mode: arm_plane` (defecto) = inclinación solo en el plano vertical del brazo (±`arm_plane_pitch_*`, 1.48 rad ≈ 85°; tope < π/2 por bloqueo de cardán del rpy del controlador) + giro J5, interpolado en (pitch, yaw); con pitch 0 equivale a `top_down_yaw`. Giro J5 acotado a ±177° (`yaw_min/max` ±3,0892 rad desde el 2026-11-26; antes ±2,6) y, si el pedido cae fuera, al límite más cercano al giro ACTUAL (`clamp_yaw_near`): cerca de ±π el pedido salta de signo y antes la muñeca intentaba casi una vuelta.) RViz2: anillo verde (inclinación, eje según acimut, ajuste al soltar) y azul (giro de la herramienta).
   - *Dataset real → xArm5:* entrenar SOLO con la salida de `tools/xarm5/convert_vio_dataset_to_xarm5.py`, que lleva la cámara en `odom` al TCP en `link_base` (home = HOME3 de `jetson_policy_params.yaml`, extrínseca en `xarm5_dataset_alignment.yaml`), proyecta con el modo del puente y audita. Escribe una copia nueva y nunca sobrescribe.
   - *Teleop RViz2 remota:* Jetson corre `xarm5_real.launch.py` (driver + puente + `robot_state_publisher` + `xarm5_teleop_marker`); el otro equipo solo `xarm5_rviz.launch.py`. `ROS_DOMAIN_ID=42` + `rmw_cyclonedds_cpp` para el robot real (mismo dominio que la simulación: con el brazo conectado, simulación y políticas solo con `ROS_LOCALHOST_ONLY=1`); DDS por `wlan0` (`deploy/jetson/config/cyclonedds.xml`).
   - *Frenos:* tras habilitar motores, todos los ejes deben reportar freno liberado (bit 1 en `mt_brake`) y motor habilitado (bit 1 en `mt_able`) o no se envía movimiento; `~/check_brakes` solo lee. No usar `motion_enable` data=0 con el brazo en el aire (caída de ~5 cm medida).
   - *Base móvil:* el xArm5 va montado sobre una base móvil tipo Husky A200, con una Kinect 360 en el frente (este proyecto no la usa). En HOME3, la cámara de la brida ve abajo el frente amarillo de la base, la Kinect y los salientes de las ruedas (~18 % de la imagen); también salen en el primer frame de las demos v7, grabadas con la base frente a la mesa. Grabar las demos con la base en su lugar (`docs/plans/plan_d435i_herramienta_demostraciones.md`, "Riesgos nuevos").
   - *Cámara en la brida, MEDIDA con el robot (2026-11-24):* calibración cámara-brida con el tablero (13 paradas, residuo 3,1 mm / 0,27°). `camera_link` está a (62,9, −16,3, 18,5) mm del TCP y a 2,3° de la rotación nominal, ya escrito en `xarm5_dataset_alignment.yaml`. Con traslación 0, v7_xarm5_v2 deja el final de las demos ~44 mm más bajo (mediana). Usar `demonstrations_real_v7_xarm5_v3.zarr` (75 episodios) para los próximos entrenamientos; el modelo desplegado se entrenó con v2. Si se desmonta el soporte de la cámara, volver a medir (`tools/xarm5/vio_gt/`, comandos 32–35).
   - *Odometría medida contra el robot (2026-11-24, RTAB-Map actual, 8 aproximaciones de v7, mediana entre corridas [peor]):* ATE anclada 21,7 mm [40], máximo por corrida 95 mm [149], escala 3,2 % [7,2], pérdidas 4,6 % [33]. Deriva al bajar sobre el mantel blanco. Detalle en `context.md`, lección 47.
   - *HOME1/HOME2 (fabricante, modelo XF1305):* HOME1 = Zero Position [0,0,0,0,0] (pose de transporte UFACTORY), HOME2 = Initial Position por defecto del xArm 5 [0,0,0,-90°,0]; HOME3 = pose de trabajo del usuario (redefinida 2026-11-20 y centrada ese día en y = 0 girando J1 y J5 −0,035 rad: TCP (0.150, 0.000, 0.750) m, medido tras `go_home3` el 2026-11-24; garra inclinada ~−24.6°; juntas leídas del brazo) y home de la política; servicios `~/go_home1`/`~/go_home2`/`~/go_home3` y menú RViz2 en inglés (doble clic). `unwind_j1` solo por terminal. El marcador ofrece X/Y/Z, giro y (con `arm_plane`) inclinación en el plano del brazo; volumen = caja (x ≤ 0.70 m, |y| ≤ 0.35 m, radio ≤ 0.70 m, z ≤ 0.75 m; ampliada el 2026-11-26 a pedido del usuario, antes 0.65 / ±0.30 / 0.65) ∩ alcance hombro–muñeca (`workspace_max_reach_m` 0.6214 = 97% del codo recto, antes 95%; `workspace_min_reach_m` 0.12), válido también con la garra inclinada; la altura máxima baja con el radio (0.75 m cerca de la base, 0.37 m a 0.65 m).
   - *Límites articulares:* el puente no arma con una junta a < `joint_limit_margin_rad` de su límite y se detiene antes del C23; J1 en ±2π se corrige solo con `~/unwind_j1` (manual, giro de base de 360°). Rangos del Hardware Manual v2.7.1 para XF1305 (`bio/xarm5_ufactory_XF1305/`): J1 ±360°, J2 -117°..116°, J3 -219°..10°, J4 -97°..180°, J5 ±360° (más estrechos que la URDF/manual V2.3.0 usados hasta el 2026-11-22).
   - *Alcance vs. caja:* alcance nominal 700 mm (rango cartesiano X/Y ±700 mm) = radio máximo alrededor del eje de J1 a la altura del hombro (J2, 0.267 m); a la altura de aproximación de las demostraciones (brida ~0.28 m, garra vertical) el alcance lateral cinemático es ±0.47 m a la profundidad de los objetos. La caja del puente (`|y| <= 0.35 m` desde el 2026-11-26, antes 0.30) es una decisión de seguridad de la celda, no un límite del brazo; comprobar en la celda los bordes nuevos antes de ejecutar políticas. Herramienta: `tools/xarm5/analyze_xarm5_workspace.py`.
   - *Driver:* `xarm_ros2` rama `humble` fijado por commit y compilado en `/opt/xarm_ws` dentro de `deploy/jetson/Dockerfile.jetson`. `xarm_msgs` no es dependencia rosdep (no se declara en `package.xml`).
   - *Cámara e inferencia en la Jetson (2026-11-23):*
     - driver D435i en `Dockerfile.realsense_base` (librealsense 2.59.1, realsense-ros 4.59.1, RSUSB), imagen base de `docker-compose.yml` (`visuomotor_jetson:realsense`, sin variante sin cámara); cámara con `d435i_camera.launch.py`;
     - inferencia con CUDA Graph y 5 pasos DDIM: 69 ms medidos (205 ms con 10 pasos sin grafo) y 20 Hz de comandos;
     - `benchmark_jetson.py` y `check_policy_closed_loop_sim.py` miden lo que hace `policy_node`;
     - detalle en `context.md`, lección 44.
   - *Ensayos rápidos (2026-11-29; ensayado en el xArm5 el 2026-11-30: v8 6/6 (IC 61–100 %) y v7 6/7, flujo rápido probado (primera acción a 0,64–0,73 s del inicio del episodio; −31 s por intento); detalle en `experiments/xarm5_real_trials/2026-11-30/NOTES.md`):* `policy_node` con `episode_mode:=service` carga el modelo y captura el CUDA Graph una vez por sesión. Cada intento usa `~/start_episode` y `~/stop_episode`, el estado sale en `~/episode_state` y el RESET termina al llegar a HOME (`reset_adaptive`). En el PC pasan ~0,6 s del inicio del episodio a la primera acción. Todo lo nuevo está apagado por defecto: el flujo anterior (`run_trial.sh`) es el respaldo. El modelo v8 está en `deploy/jetson/model/` y el v7 en `deploy/jetson/model_v7/` (`MODEL_DIR=/ros_ws/model_v7`). Procedimiento: `deploy/jetson/README.md`, «Modelo v8 (época 125) y ensayos rápidos». Skill para correr los ensayos de punta a punta: `.agents/skills/xarm5-real-robot-trials/SKILL.md`.
   - *Memoria Modular:* `.agents/knowledge/16_xarm5_real_hardware_bringup.md`.
19. **Unificación de Coordenadas Relativas (Modo SOTA UMI / Delta-Home):**
   - *Invariante Arquitectónica:* Para eliminar la dependencia de marcos globales arbitrarios o de la cota del piso en RTAB-Map (`Odom/AlignWithGround: false`), todo episodio arranca en el origen estricto: $\mathbf{p}_{\text{rel}} = (0.0, 0.0, 0.0)$ en el paso $t=0$.
   - *Recolección Real e Isaac Sim:* Activado mediante `relative_coordinates: true` en `vo_data_collection_params.yaml` y `data_collection_params.yaml`. En simulación resta la pose inicial Home ($\mathbf{p}_t - \mathbf{p}_{\text{home}}$); en recolección manual resta la pose inicial del lente ($\mathbf{p}_t - \mathbf{p}_{\text{start}}$). Certificado en metadatos Zarr (`ep.attrs['relative_coordinates'] = True`) y auditado por `tools/verify_zarr_dataset.py`.
   - *Inferencia en Robot:* `policy_node.py` resta `home_pos` a `observation.state[0:3]` y suma `home_pos` a las trayectorias predichas en `action[0:3]` (soporta vectores 1D y chunks 2D) antes de publicarlas hacia `ActionChunk` / `xarm5_bridge`, manteniendo consistencia sim-to-real idéntica sin requerir tags en la mesa. Estabilización estricta de cuaternión en semiesfera superior ($q_w \ge 0$) y norma unitaria. Test suite: `tests/test_relative_coordinates.py` (15/15 passed).

20. **Odometría de la D435i (sin certificar), Recolección con Auto-Incremento y Topología de Red Dual (Local vs. Jetson Orin):**
    - *Odometría SIN certificar (revisión 2026-11-23):* 2.307 mm fue el mejor de 9 retornos a la marca de la conf 4: mediana 21.6 mm, máximo 59.7 mm, solo 1 de 9 ≤ 3 mm. El jitter en reposo tiene mediana 3.0 mm (1.6–6.1). El error de retorno no mide ni la trayectoria ni la escala. La grabación v7 tiene poses nulas guardadas como poses (ep. 23 y 24), 784 discontinuidades > 2 cm en 71/83 episodios y ningún sello de tiempo (`analyze_vio_dataset_quality.py --raw-diagnostics`). Toda cifra de precisión se reporta como distribución medida contra una referencia (xArm5 o tablero ChArUco), nunca como el mejor intento. Plan: `docs/plans/plan_d435i_herramienta_demostraciones.md`.
    - *Topología de Red Aislada (Zero-Latency Local):* Para recolección de demostraciones expertas a mano alzada en la estación de trabajo, el stream de video de $46\text{ MB/s}$ de la RealSense y la odometría se confinan a Memoria Compartida (SHM) / loopback local (`lo`) bajo `ROS_DOMAIN_ID=0` con aislamiento estricto `ROS_LOCALHOST_ONLY=1` y `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`. Esto blinda la estación de trabajo para que ningún otro equipo con ROS 2 en la misma red Wi-Fi o laboratorio pueda ver o interferir con los tópicos, erradicando al 100% la saturación de red y garantizando frecuencia canónica a $20.0\text{ Hz}$ sin latencia interna.
    - *Topología de Red Remota (Jetson Orin xArm5):* El despliegue de inferencia y teleoperación remota con el manipulador xArm5 en la Jetson Orin opera bajo `ROS_DOMAIN_ID=42` vía CycloneDDS Unicast (`DDS_PEER=<ip_jetson>` o `deploy/jetson/config/cyclonedds.xml`), transmitiendo únicamente telemetría ligera de control (`ActionChunk`, `/target_frame`, `/policy/metrics` a $< 50\text{ KB/s}$) sin interferir con el bus de video local.
    - *Flexibilidad de Recolección Zarr:* `vo_collector_node` y `run_data_collection.sh` aceptan `dataset_path`:
      - Modo `AUTO`: Genera automáticamente `demonstrations_real_vX.zarr` incremental escaneando versiones existentes.
      - Modo `AUMENTO`: Normaliza la ruta hacia `datasets/` (ej. `demonstrations_real_v5`), detecta episodios previos y añade episodios nuevos consecutivamente (`episode_N`).
    - *Desacoplamiento de Gripper:* Vector de estado 8D y acción 9D se preservan con `0.0` para pinza (sin sesgo en entrenamiento, compatible sim-to-real con `demonstrations_v8.zarr`), tecla interactiva `[G]` para alternar abierto/cerrado, y lectura automática opcional de `/visuomotor/gripper_joint_states`.
    - *Memoria Modular:* `.agents/knowledge/15_visual_odometry_rtabmap_realsense.md` y `.agents/knowledge/16_xarm5_real_hardware_bringup.md`.
21. **Calibración, Conversión SOTA y Certificación del Dataset Real v7 para xArm5:**
    - *Dataset Compilado Obligatorio:* `datasets/demonstrations_real_v7_xarm5.zarr` (81 episodios limpios, $26,868$ pasos a 20.0 Hz). Los 2 episodios anómalos de pérdida de tracking ($v > 2.3\text{ m/s}$) fueron excluidos con `--drop-flagged`.
    - *Parámetros de Calibración en `xarm5_dataset_alignment.yaml`:*
      - `extrinsic_calibrated: true`, `tcp_to_camera_xyz_m: [0.0, 0.0, 0.0]`, `tcp_to_camera_rpy_rad: [0.0, -1.5707963, 0.0]` (montaje en brida hacia $+Z_{\text{tcp}}$ con pitch $-90^\circ$).
      - `speed_tolerance_ratio: 12.0` (hasta $0.60\text{ m/s}$ y $6.0\text{ rad/s}$ para absorber movimientos manuales sin sesgo).
      - `max_orientation_deviation_rad: 1.50` (proyección matemática al plano vertical alcanzable `arm_plane`).
      - `max_workspace_violation_frames: 550` (despegue continuo desde HOME3: $X=0.15009\text{ m}, Z=0.75000\text{ m}$).
    - *Certificación de Tensores:* Compatible al 100% con PyTorch DataLoader (batch de 16: imágenes $[16, 2, 3, 256, 256]$, estado $[16, 2, 8]$, acción $[16, 16, 9]$) y paso forward+backward de `DiffusionPolicy` verificado en CUDA (Loss DDIM: $1.1839$).
    - *Suite de Evaluación y Registro SQLite:* `tools/evaluate_real_dataset.py` genera paneles multicanal 2x3 a 300 DPI y PDF 100% en inglés académico (`demonstrations_real_v7_xarm5_sota_panel.png/.pdf` y `demonstrations_real_v7_sota_panel.png/.pdf`). Subfigura D (Eficiencia Geométrica: $D = 0.60\text{ m}$ vs $L_{\text{eff}} = 1.12\text{ m}$, tortuosidad $1.88 \pm 0.40$), Subfigura E (Espacio de Fases: $\mathbf{v}(d_{\text{target}})$ con desaceleración en zona de contacto $d \le 5\text{ cm}$), y registro relacional en `experiments/experiments.db`.
    - *Cláusula de Estado Operativo:* **Hasta esta fase, el dataset está 100% certificado y listo, pero el modelo aún NO ha sido evaluado en el robot físico ni se tienen resultados de despliegue en hardware real.**
    - *Memoria Modular:* `.agents/knowledge/16_xarm5_real_hardware_bringup.md` §5r.
    - **SUPERADO por el punto 22:** la auditoría física de la Fase 22 encontró la extrínseca invertida 180°, saltos de signo del cuaternión, ruido VIO de ~8.8 mm RMS y umbrales de auditoría relajados. No entrenar con `demonstrations_real_v7_xarm5.zarr`.

22. **Curación Física del Dataset Real v7, Acciones Relativas (UMI) y Entrenamiento para el xArm5 (Fase 22):**
    - *Dataset obligatorio:* `datasets/demonstrations_real_v7_xarm5_v2.zarr` (76 episodios, 23,731 frames, conversor v2). Extrínseca `tcp_to_camera_rpy_rad: [pi, -pi/2, 0]` determinada con la gravedad del VIO y los ArUco de la mesa (arriba de la imagen = lejos de la base en HOME3), filtro de trayectoria (Hampel + Butterworth 1.5 Hz de fase cero), `quaternion_hemisphere: home`, 7 episodios descartados (giros de muñeca ~180° y pérdidas de tracking).
    - *Reglas de datos reales:* una "certificación" de integridad/tensores no basta: auditar la física (gravedad, continuidad del cuaternión, PSD/ruido, velocidad real, volumen del puente). La odometría de `vo_collector` no se reinicia entre episodios: usar solo movimiento relativo dentro del episodio. Nunca relajar umbrales de auditoría para que un dataset "pase".
    - *Entrenamiento:* `--action_representation relative_ee` (piloto en validación: ADE 12.6 mm vs 38.9 mm con `absolute`), EMA de pesos, warmup, `--val_ratio` (split por episodio) con evaluación offline por muestreo completo (ADE/FDE/rotación/F1 done/progreso vs línea base "quedarse quieto"), `--color_jitter` (GPU), `--resume`, `--max_rss_gb`.
    - *Recursos del host (31 GB RAM):* UN entrenamiento pesado a la vez (máx. dos con `--num_workers 6 --prefetch_factor 2`). Tres simultáneos provocaron un OOM global que cerró la sesión gráfica del usuario.
    - *Despliegue:* `policy_node` con `quaternion_hemisphere: auto|home`, `image_resize_method: cv2_area`, `neural_auto_stop_patience_steps`; `xarm5_real.launch.py` con `xarm5_pose_smoother_params.yaml` (1.5 Hz). Verificación sin hardware: `tools/xarm5/replay_policy_offline.py` y `tools/xarm5/check_policy_closed_loop_sim.py`. Recompilar `install/` con `--symlink-install` y reconstruir la imagen de la Jetson.
    - *Modelo entregado:* época 200 de `visuomotor_core/outputs/train_real_v7x5v2_relative_ee_e300` (300 épocas), hoy en `deploy/jetson/model_v7/` (estuvo en `deploy/jetson/model/` hasta el 2026-11-30, cuando lo reemplazó el v8). Validación (8 episodios): ADE 11.6 mm, ADE ejecutado 7.6 mm (línea base 11.0), FDE 18.5 mm, 1.74°, F1 done 0.70, progreso 1.00. Auto-stop calibrado 0.60 x 5 pasos (100% paradas, 0 prematuras, ~8 mm). Lazo cerrado ROS 2 simulado: coseno 0.99, 0 rechazos.
    - *Selección de checkpoints:* los criterios de parada basados en la pérdida (punto 14) recomendaban la época ~8; las métricas de comportamiento mejoraron hasta ~200. En DP se elige con métricas de muestreo completo y reproducción de la ruta de despliegue, no con la pérdida.
    - *Líneas base exigentes (obligatorio):* "quedarse quieto" es una vara baja. `evaluate_sampling` reporta además "velocidad constante" (`cv_ade_mm`, `cv_ade_exec_mm`, `cv_fde_mm`; desfase acción/estado estimado del dataset). Época 200 en validación: la política pierde con la velocidad constante en los 3 pasos ejecutados (3.6 vs 1.3 mm) y gana desde ~0.53 s (FDE 18.5 vs 21.3 mm). Ablación visual (`tools/diagnose_policy_baselines.py`): con imágenes de otro episodio el FDE sube a 29.2 mm (la política sí usa la imagen); desde el reposo acierta la dirección en el 64 % frente al 55 % de "ir siempre hacia la dirección media" (n = 22): los datos v7 apenas obligan a usar la visión.
    - *Estado (2026-11-23):* **evaluado en el xArm5 físico (14 intentos, 5 cm/s).**
      - 9/14 llegaron y se detuvieron solos sobre la herramienta (IC de Wilson al 95 %: 39–84 %).
      - 7/14 terminaron con la vista de las demos (IC 27–73 %).
      - Funciona con las tijeras rectas en las zonas que cubren las demos v7.
      - Falla con las tijeras giradas (intentos 9 y 10) y junto a la base (11).
      - El intento 12 (centro, tijeras rectas) reconoció el final una sola inferencia (done 0,66) y siguió bajando.
      - El intento 14 tenía otra escena (mantel corrido y sin ArUco): la señal de término no pasó de 0,11.
      - **Cuando la política no reconoce el final, sigue bajando.** El piso del vigilante (brida a z ≥ 0,15 m) la
        detuvo 4 veces: es obligatorio en todo ensayo.
      - No usar la altura de las demos vecinas como criterio: la altura de parada humana sobre un mismo lugar varía
        ±7 cm.
      - Resultados en `experiments/xarm5_real_trials/2026-11-23/`, herramienta `tools/xarm5/real_trials/run_trial.sh`; detalle en `context.md`, lección 45.
    - *Memoria Modular:* `.agents/knowledge/17_real_vio_dataset_curation_and_relative_actions.md`.

23. **Dataset Real v8 (demos a mano con la D435i, poses de DROID) para el xArm5 (2026-11-25/26):**
    - *Datasets (nombres fijos desde el 2026-11-26, decisión del usuario; ver §2.3):*
      - **Crudo:** `datasets/demonstrations_real_v8.zarr` + `datasets/raw_bags/demonstrations_real_v8/` (bags MCAP). Cada sesión agrega sus demos a ese mismo crudo.
      - **Entrenamiento:** `datasets/demonstrations_real_v8_xarm5.zarr` (+ `_conversion_report.json`). Lleva las poses de DROID-SLAM, OBLIGATORIAS en cada episodio (el armado se detiene si a una demo válida le falta su trayectoria y la verificación lo exige), más la pose real de inicio, la extrínseca medida y la muñeca a ±177°. Lo rehace completo `tools/xarm5/make_v8_training_set.sh`.
      - **Estado (2026-11-26, dos sesiones):** 230 demos (114 + 116), 95 429 frames, todas con poses de DROID; verificado LISTO y `verify_zarr_dataset.py` 230/230. Quedan 3 para repetir, todas a 180° (#66, #106 y #116 del programa v3, `episode_237/248/249`): no están marcadas (OK del usuario pendiente) y quedan fuera del entrenamiento solas. Las 180° son el caso débil de DROID (girar media vuelta mirando el mantel blanco): hacer el giro arriba, al principio, con los ArUco a la vista.
      - **Métricas como las de v7:** `datasets/evaluations_real_v8_xarm5/README.md` (tabla v7 vs v8; `tools/xarm5/analyze_v8_dataset_quality.py`). DROID: 0 saltos > 30 mm y 0 discontinuidades (en vivo 709/652; v7 926/784); altura final del TCP con IQR de 2,2 cm (v7 9,7). **Alcance:** el 21 % de los frames pasa el alcance del puente y el 15 % el codo recto (80 de 230 demos; v7 con la misma extrínseca: 3,3 % y 0,8 %). Por tercios de la demo quedan fuera el 10 %, 26 % y 21 % de los frames: la mano avanza alta antes de bajar y, en celdas lejanas o laterales con la cámara girada, el final mismo queda fuera, porque la cámara va ~6 cm por delante del TCP. Solo 129 demos quedan enteras dentro del alcance (137 con ≤ 5 % fuera).
      - **Revisión de entrenabilidad (2026-11-27, `tools/xarm5/review_v8_trainability.py`, README de las métricas):** ENTRENABLE. En 215 de 220 demos el eje óptico final cae en su celda; altura final de 26–32 cm; las 230 vistas finales con la herramienta centrada y las hojas arriba; imágenes más nítidas que en v7. **Llegada corregida en el armado v3:** el done ya no incluye frames a más de 3 cm de la pose final (antes 44 demos se movían hasta 30 cm dentro del done). **Copia para entrenar:** `datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr`; la `_2026-11-26` (armado v2) quedó superada y se borró a pedido del usuario el 2026-11-27 (nunca se entrenó con ella; queda su informe de conversión como registro). Límite geométrico: 6 combinaciones celda × orientación sin final alcanzable (4·180, 7·+90, 7·180, 8·180, 9·−90, 9·180). Regrabarlas con final en diagonal desde más cerca del robot solo si deben funcionar en el robot.
      - **Caché de DROID (se conserva):** `datasets/vio_frames/demonstrations_real_v8/` (cuadros de cada bag) y `experiments/v8_validation/demonstrations_real_v8/droid/` (trayectorias).
        Desde el 2026-12-31, `datasets/vio_frames/` y `datasets/vio_bags/` están en el disco WD (comprobados y con sus comandos para restaurar en
        `experiments/dataset_archive/2026-12-31/README.md`); las trayectorias siguen aquí.
      - **Para entrenar:** `tools/xarm5/freeze_training_set.sh` congela una copia con fecha y de solo lectura; se entrena con ella.
      - **Borrados a pedido del usuario (2026-11-26):** `_droid` y `_droid_v2` (intermedios), `_xarm5` (v1, muñeca a ±149°) y `_xarm5_v2` (reemplazado por el de nombre fijo). Historial en `experiments/v8_validation/demonstrations_real_v8/historial_2026-11-26/`.
    - *Verificado contra el dataset del modelo que funcionó en el robot* (`train_real_v7x5v2_relative_ee_e300` se entrenó con `demonstrations_real_v7_xarm5_v2.zarr`): mismos arreglos, convenciones, lote de `ZarrDataset` y desfase acción/estado; paso de entrenamiento en la GPU finito. Veredicto LISTO (`tools/xarm5/verify_training_dataset.py`).
    - *Marcadas por el conversor (se conservan; 25 de 230 con los límites nuevos; el criterio es > 50 % de los frames fuera, ver métricas):* por alcance (la mano avanza alta antes de bajar; finales en el borde en celdas lejanas). Para la comparación "todas vs factibles" usar el criterio físico de las métricas (137 con ≤ 5 % de frames fuera del alcance), no estas marcas. Las demos con las hojas a 180° (cámara alineada, hojas arriba: decisión del usuario) piden ±180° de J5: el puente pasó a ±177° con `clamp_yaw_near` (ver §18); llevar ese cambio a la Jetson antes de ejecutar políticas entrenadas con ellas. No mezclar con `v7_xarm5_v2` (extrínseca vieja); usar `v7_xarm5_v3`.
    - *Para sumar demos:* `tools/xarm5/make_v8_training_set.sh`, sin argumentos. Corre DROID en las nuevas, la pose de inicio, el informe, el armado, la conversión y la verificación contra `v7_xarm5_v2`, y reemplaza el dataset solo si pasa. Marcar las REPETIR como descartadas requiere el OK del usuario.
    - *Memoria Modular:* `.agents/knowledge/19_v8_handheld_dataset_pipeline.md`.

24. **Entrenamiento de DP con v8 (2026-11-27):**
    - *Corrida:* `visuomotor_core/outputs/train_real_v8x5_relative_ee_e400`, sobre la copia congelada `demonstrations_real_v8_xarm5_2026-11-27.zarr`.
      - 207 demos de entrenamiento y 23 de validación, partidas por episodio.
      - 400 épocas, a pedido del usuario: 530 800 pasos, 5,4 veces los de la corrida de v7.
      - Misma receta que el modelo que funcionó (`relative_ee`, EMA, `color_jitter`), con checkpoint y evaluación cada 5 épocas.
      - Terminó el 2026-11-28, en 26 h 17 min.
    - *Criterio:* la época se elige por comportamiento (validación contra la velocidad constante, F1 del done, ablación de imagen, reproducción offline y auto-stop), no por la última época ni por la pérdida. En v7 las métricas se estancaron hacia la época 230.
    - *Resultado (2026-11-28):* **época 125** (`checkpoints/epoch_125`), elegida para reemplazar al modelo v7 en la Jetson; desplegarla requiere el OK del usuario. F1 del done 0,761, el máximo de la corrida. En la ruta de la Jetson (auto-stop 0,60 × 5) para en las 18 demos de validación alcanzables, con 1 prematura y 17,9 mm de mediana entre la parada y la meta; el lazo cerrado simulado no tuvo rechazos. Las épocas siguientes solo bajaron el FDE 0,4 mm y empeoraron las decisiones que dependen de la imagen (la dirección desde el reposo y el final): memorizan las 207 demos. Sigue perdiendo con la velocidad constante en los promedios.
    - *Análisis y comparación (2026-11-28):* sobre las mismas 18 demos de validación alcanzables, v8 para 18/18 en 3 semillas y el v7 desplegado, 7/18 (0/4 a ±90°); F1 del done por ventana 0,76 frente a 0,26. La política solo le gana a la velocidad constante antes de arrancar (anticipa hacia dónde ir): su valor está en las decisiones (dirección desde el reposo 50 % frente a 22 % de la dirección media; término). Figuras para divulgar y su guía: `experiments/v8_policy_results/`. Paquete de despliegue listo, sin desplegar: `visuomotor_core/outputs/train_real_v8x5_relative_ee_e400/deploy_package/`.
    - *En el robot (2026-11-30):* época 125 desplegada en la Jetson (`/ros_ws/model`; v7 en `/ros_ws/model_v7`). **v8 6/6**
      (c5 0, c8 +90, c2 ±90, en flujo normal y rápido; IC 61–100 %) y v7 6/7 (falló c7). Sin probar: celdas laterales,
      180° y c7 con el v8. Detalle: `experiments/xarm5_real_trials/2026-11-30/NOTES.md`.
    - *Herramientas:*
      - `tools/train_with_monitor.sh`: entrenamiento desacoplado, sesión tmux con monitor, log y bloqueo de suspensión, `README.md` con el comando, y `--resume`.
      - `tools/training_monitor.py`: progreso, hora de fin, validación con líneas base, GPU y RAM, y rutas de las gráficas. Solo lee.
    - *Estado vivo:* `.agents/STATE.md`, que el hook `SessionStart` de `.claude/settings.json` vuelve a cargar.
    - *Memoria Modular:* `.agents/knowledge/20_v8_training.md`.

25. **Demostraciones en Free-Drive con el xArm5 (2026-12-02; probado en el brazo el 2026-12-03: funciona, pero la J5 no se libera en modo 2 y no se recolecta hasta resolverlo; conocimiento 21 §7):**
    - *Qué:* el operador mueve el brazo a mano en el modo manual del controlador (modo 2, gravedad compensada) con la
      D435i en la brida. El recolector de la Jetson (`visuomotor_bringup/scripts/xarm5_freedrive_recorder.py`) graba
      imagen, profundidad y la pose de los ENCODERS (`/xarm/robot_states`, ~100 Hz) en episodios crudos
      (`npz` + `json` + `sha256`), y el PC los arma con las convenciones del dataset v8 (`pose_source: xarm5_encoders`):
      sin DROID ni extrínseca, y la cámara ve lo mismo que en inferencia.
    - *No afecta lo existente:* Free-Drive apagado por defecto en el puente (`free_drive_enabled: false`); se habilita
      por sesión con `free_drive_enabled:=true` (lo hace `fd_session.sh up`). El recolector v8 y los ensayos no cambian;
      `deploy/jetson/docker-compose.freedrive.yml` solo agrega el volumen de los crudos.
    - *Seguridad (puente):* `~/free_drive_on` exige puente desarmado, fuera de dry-run, estado fresco, sin error, juntas
      lejos del límite y la carga del TCP medida (`free_drive_payload_measured`). El vigilante sale del modo por latido
      perdido (1 s), error, salida del modo 2, 180 s o junta cerca del límite, y toda salida confirma `mode == 0` (si no,
      conserva la bandera y reintenta). `~/arm` y los HOME se rechazan durante el modo. Nunca desactivar estas
      protecciones; ajustarlas en `xarm5_real_params.yaml`.
    - *Datos:* crudo maestro en `datasets/raw_freedrive/<ds>/` (en `.gitignore`; nunca se altera); derivado
      `datasets/<ds>_xarm5.zarr` (lo rehace `tools/xarm5/freedrive/make_freedrive_training_set.sh` y lo reemplaza solo si
      pasa la verificación); copia congelada para entrenar.
    - *Operación (2026-12-03):* manos FUERA del brazo al entrar al modo 2 (si no, C37); confirmar los frenos con [B]
      (RViz: Release/Engage brakes); poner en hora la Jetson (sin internet arranca en 1970).
    - *Pruebas sin hardware:* `check_freedrive_bridge.py` (43/43), `check_freedrive_pipeline.sh` (56/56) y
      `tests/test_freedrive_*.py` (comando 53).
    - *Antes de recolectar:* piloto P0–P9 de `docs/xarm5_free_drive/README.md` (carga medida, deriva < 5 mm, latido,
      salto al salir, desfase de relojes, 3 demos hasta el veredicto LISTO). La profundidad en el modelo (parte 2) se
      evaluó en el punto 26; el crudo ya la guarda.
    - *Memoria Modular:* `.agents/knowledge/21_xarm5_free_drive_demonstrations.md`; skill
      `.agents/skills/xarm5-free-drive-collection/SKILL.md`.

26. **La profundidad como entrada de la política (evaluada el 2026-12-03; sin implementar):**
    - *Conclusión:* DP3 usa una cámara FIJA y no tiene experimentos con cámara en la muñeca. Con cámara móvil, el SOTA
      (iDP3) usa la nube en el marco de la cámara, con más puntos y horizonte largo. La ganancia está en generalizar
      (escena, objeto, vista), no en la escena de entrenamiento. La profundidad como 4.º canal tiene evidencia en contra.
      Los huecos dañan más que el ruido (Rasool et al. 2026).
    - *Datos v8:* las 230 demos se emparejan con su profundidad (caché de DROID, por `image_stamp`). En la herramienta,
      al final, hay 9 % de huecos (p90 18 %). El ruido es 0,3 mm a 28 cm y 2,1 mm en HOME3; el relieve de la herramienta,
      18 mm.
    - *Regla:* no cambiar el modelo desplegado. Antes, ablación offline con criterio de adopción y latencia medida en la
      Jetson. Una entrada nueva va en su propia clave (`observation.*`), nunca en el estado de 8 D (§3).
    - *Decisión del usuario (2026-12-03):* solo soluciones end-to-end. Nada de rasgos calculados a mano ni guardias
      heurísticas para resolver el problema. La profundidad entra con representaciones aprendidas.
    - *Siguiente trabajo:* generalizar a otras alturas de la herramienta y seguirla. Demos de Free-Drive sumadas a v8,
      y ablación del estado: sin estado, dropout de z y estado completo. Profundidad: 5a, supervisión geométrica solo en
      entrenamiento (tipo LEAP), con 5b (nube como entrada) de respaldo. Plan en `docs/plans/plan_generalizacion_altura.md`.
    - *Memoria Modular:* `.agents/knowledge/22_depth_input_evaluation.md`.

27. **T1 e35 (R1) y T3 e35 (R2) en el xArm5 real (2026-12-07, 42 intentos; dataset v8 + v9 + Free-Drive):**
    - *Con parada por el done:* 11/11 paradas automáticas sobre la herramienta, a su altura; e125 no paraba con la
      herramienta elevada.
    - *Reactividad:*
      - puente a 8 cm/s con la política original (`te_k` 0, `n_action_steps` 3);
      - `te_k` > 0 o `n` 2 la hacen más lenta;
      - techo duro del puente: 0,20 m/s y 1,5 rad/s.
    - *Modo libre* (`DONE_MODE=free`):
      - el done cruzó en 19/31 (T3 18/26, T1 1/5);
      - pasado el done, la política sigue bajando;
      - con distractores, T3 elige la tijera frente a pinzas, pero fue a una caja naranja.
    - *Regla de operación:* todo intento se lanza en tmux (`trial_tmux.sh`) con la tecla S de parada suave; el piso
      0,15 m es obligatorio (un intento llegó a 0,162 m). Skill `xarm5-real-robot-trials` v0.3
      (`placement=grid|free`, `done_mode=stop|free`).
    - *Detalle:* `experiments/xarm5_real_trials/2026-12-07/NOTES.md`; conocimiento 16 §7 y 23 §8.

28. **Isaac Sim 6.0 en Docker rootful y rootless (2026-12-17, `practicas-Disc`):**
    - *Instalador unificado:* `docker/isaac/isaac_container.sh` detecta el daemon con
      `docker info --format '{{.SecurityOptions}}'` (`name=rootless`) y adapta `prepare`:
      rootful `chown -R 1234:1234` si el UID no es 1234; rootless comprueba dentro de un
      contenedor desechable y aplica `chown -R 1234:0` + `find -type d -exec chmod 2775`
      (en el host el UID 1234 es subuid y el GID 0 es el grupo del usuario). No usar
      `chown 1234:1234` en rootless: rompe la escritura del usuario en la caché.
    - *X11 por cookie (sin `xhost +local:`):* `compose.x11-cookie.yaml` fija `hostname:
      ${ISAAC_HOSTNAME}`, `XAUTHORITY=/isaac-sim/.Xauthority` y montaje read-only de
      `${ISAAC_XAUTH_COPY}`. `refresh-x11` copia la cookie escribiendo con truncado
      desde un contenedor desechable (conserva el inodo del bind mount); dueño `1234:0`
      en rootless o `1234:1234` en rootful, modo `640`. El hostname debe coincidir con
      `xauth list` (`practicas-Disc/unix:20`).
    - *Imagen y compose:* `pull` usa el digest fijo
      `nvcr.io/nvidia/isaac-sim@sha256:68735a60...` y etiqueta `:6.0.0`, verificando
      `RepoDigests` (Docker 29: `.Id` local puede ser el digest de manifiesto, no el
      config digest). `create` rechaza nombres existentes y otros contenedores del
      mismo proyecto/servicio (`isaac-sim-6` salvo `COMPOSE_PROJECT_NAME`); nunca borra
      ni reemplaza.
    - *Rootless y red:* con `slirp4netns --detach-netns` hay salida a internet, pero sin
      puertos entrantes ni multicast/DDS con el host, la LAN, el daemon rootful ni otros
      equipos. Para ROS 2/DDS, `visuomotor_ros2` debe estar en el mismo daemon rootless.
    - *Contenedor de desarrollo rootless (2026-12-17):* `docker/dev/compose.yaml` +
      `docker/dev/compose.rootless.yaml` crean `visuomotor_ros2` en el daemon rootless
      (imagen `visuomotor_ros2:dev`). En rootless el UID 0 del contenedor es `bd` y el
      UID 1000 un subuid: se trabaja como root y **sin `-u 1000`** (o con `-u 0`), o los
      archivos de `/ros` quedan de un subuid. DDS: CycloneDDS (`ROS_LOCALHOST_ONLY=1`), sin
      `CYCLONEDDS_URI` (`cyclonedds.xml` fija `wlo1`, ausente en el netns de slirp);
      `VISUOMOTOR_DDS_PROFILE=rootless` evita que el `.bashrc` lo cargue. El compose de
      Isaac fija `RMW_IMPLEMENTATION`/`ROS_DOMAIN_ID`, y `run_headless_system.sh`,
      `rl_sim_session.sh` y `eval_sharded.sh` detectan rootless y omiten `-u`. Verificado
      con $N = 2$ instancias (dominios 42 y 43, cámara nativa 1280×720, `object_picking.usda`):
      `/clock` ~28 Hz, `/rgb` 19,4 Hz y pila cartesiana activos en ambos dominios desde el
      único `visuomotor_ros2` (dominio 44 aislado, 8,7 GiB VRAM). Para `new_world_3.usda` falta
      copiar `/isaac-sim/husky_standalone_5/` desde el contenedor del portátil (referenciado por
      `others/husky_A200_robot.usd`).
    - *Estado y documentación:* contenedor `isaac-sim-6.0-x11` `healthy` en `practicas-Disc`
      (rootless, datos en `/mnt/datadrive/hackbrian/docker_rootless/`); rootful sin
      cambios (`telegraf` activo, `/etc/docker/daemon.json` intacto). Guías:
      `docker/isaac/README.md` y `docker/isaac/README_DOCKER_ROOTLESS.md` (configuración
      del host); conocimiento 24; lección 61 de `context.md`.


29. **Campaña DPPO en simulación v2 y su resultado (2026-12-17 → 2026-12-20, informe final de Ciencia de Datos):**
    - *Diseño:*
      - DP base `train_500_dataV7_fixed` ajustada con DPPO en `practicas-Disc` (N = 3).
      - Poses preregistradas (`experiments/rl_sim_v2/eval_poses/v1/`): 100 de test y 30 de validación por nivel (id,
        ood_near, ood_far).
      - McNemar exacto pareado, IC de Newcombe y Holm sobre los 3 niveles (`tools/sim/analyze_rl_eval.py`).
      - Se evalúa `last/`; la regla de parada es 300 iteraciones o un plazo fijado de antemano.
    - *Resultado en test:*
      - ID: 46/100 frente a 30/100 (+16 pp, IC 6,0–25,5; Holm p = 0,011).
      - ood_near: 2/100 frente a 2/98. ood_far: 0/100 frente a 0/100.
      - El entrenamiento llegó a 233 iteraciones y 431 episodios.
    - *Escena:*
      - La escena de Isaac cambió después de grabar v7 (fondo y luz). En una reconstrucción de la disposición de v7, la
        base pasa de 9/30 a 25/30 en validación, y DPPO no la mejora ahí.
      - La ganancia vale para la escena de entrenamiento; parte puede ser adaptación visual (diseño 2×2,
        `experiments/rl_sim_v2/eval_2x2_val/`).
    - *Reglas que quedan:*
      1. Comparar lo que ve la cámara con las demostraciones antes de culpar a la política.
      2. Avisar de "mejora" solo con una evaluación sin ruido sobre la base, nunca con curvas de entrenamiento.
      3. Si una instancia de Isaac pierde la física, repetir todos los episodios afectados sin mirar su resultado,
         en una carpeta aparte, y reportar la exclusión como sensibilidad.
      4. Los archivos pesados entre equipos van por croc, con relay fijo y `SHA256SUMS`.
    - *Memoria Modular:* `.agents/knowledge/26_dppo_sim_v2_campaign_results.md` (y 25); lecciones 63–68 de `context.md`.

30. **La celda del xArm5 en Isaac Sim con cinco herramientas escaneadas (2026-12-29 → 2027-01-01), para el paper de revista:**
    - *Tarea (usuario):* aproximarse y cerrar la garra en el punto de sujeción de la herramienta; **no se levanta**. Herramientas: `pruning_shears` (roja),
      `fruit_shears` (naranja), `fruit_picker`, `sprayer` y `sickle`; sus escaneos siguen en `datasets/scans/{tijera_poda,tijera_fruta,recolector,rociador,hoz}`. El usuario marca los puntos y las reglas de agarre (conocimiento 27 §1): avisarle antes de cambiar uno.
    - **Los cinco catálogos están grabados** (2000, autorizadas por el usuario, 2027-01-01) y son crudos: no se tocan (`datasets/raw_sim/`). Dataset: `demonstrations_sim_v1_xarm5_2027-01-01.zarr`, congelado en la PC de escritorio,
      con `…_val_episodes.json`. **Entrenar, autorizado el 2027-01-02, solo en la PC de escritorio** (`train_sim_v1_T7_selector_vision`). Grabar otra cosa, no: hasta que lo diga. Skill: `.agents/skills/sim-demo-recording/SKILL.md`.
    - *Arquitectura:* la caja de control virtual va dentro del USD y habla el protocolo de UFACTORY; el driver y el puente reales se conectan con `robot_ip:=127.0.0.5`. El grabador y el
      evaluador usan las mismas funciones sin ROS. El mundo vive en `isaac_worlds/` (fuera de git; viaja con `pack_cell.sh`).
    - *Reglas:*
      1. Si cambia el mundo, el experto o una herramienta, repetir la evaluación del experto (vigente: 200 de 200) y `check_ros_flow.py` antes de grabar.
      2. Probar los agarres en las posiciones sorteadas, no en las de frente.
      3. Las posiciones de evaluación no se reescriben: versión nueva y registro en el plan (§9). Las definitivas: `evaluation_v11` (`all_tools.json` y `one_tool.json`) y `evaluation_v11_b`,
         reservada para la época elegida.
      4. **El brazo no se mueve mientras la garra cierra** (usuario, 2026-12-31): llega, se queda quieto y cierra. Las reacciones físicas de la herramienta sí valen: son realismo.
      5. Como mucho dos procesos de Isaac en la portátil.
      6. **Tijera roja por un solo mango; naranja por los dos, con bisagra, y se cierra con la garra** (usuario, 2026-12-31). En todas, la garra empieza abierta del todo y termina cerrada. La hoz y
         las tijeras aparecen por sus dos caras.
      7. CAD, fotos, escaneos y vistas externas de la celda nunca van a git (el repo es público).
      8. Las herramientas se hacen pieza por pieza (`tools/scan/refine/*_parts.py`, `assemble_parts.py`) y cada parte lleva su material (`materials.py`: rugosidad y metal en `orm.png`). Los brillos los
         pone el simulador, no la foto. Si solo cambia lo que se ve, la física se copia y se comprueba.
      9. Después de cambiar una herramienta: `compare_worlds.py` contra el mundo anterior (que no se pierda una regla de agarre) y mirarla en varias poses (`lamina_realismo.py --en-poses 6`).
      10. Las hojas, papeles y trapos del ambiente, y lo blando de las herramientas (la correa), se apoyan y no atraviesan nada (`leaves.py`; usuario, 2026-12-31). Si cambia una herramienta o el nodo de
         ambiente, correr `check_leaves.py` y `check_clearance.py` (el robot no atraviesa la rama ni la hoja que vuela).
      11. **Todo lo que varía se elige en porcentajes exactos** en `demo_recipe.yaml` (usuario, 2026-12-31): herramienta, mesa elevada, escena, ArUco tapado a medias o del todo, iluminación, hojas, viento…
         Si algo no cabe, se sortea otro lugar para la herramienta; nunca cambia el porcentaje. Qué significa cada opción, en `environment_params.yaml`. Cada catálogo los cumple por su cuenta.
      12. **La misma semilla da la misma escena en cualquier equipo** y venga lo que venga antes. Lo que coloca una hoja o un trapo usa `matmul` (`leaves.py`), nunca `@` ni `np.linalg`; `scene_sha` lo comprueba.
      13. **Las demostraciones van a 0,10 m/s y 0,67 rad/s como máximo, y sin retardos de la Jetson** (usuario, 2027-01-01; `limites` de `grabacion_params.yaml`). Los retardos, solo en la última evaluación de un
         modelo antes del robot real: `evaluar.sh modelo … --jetson-delays` y `ros_policy_trials.sh`.
      14. **El brazo nunca a menos de 15 mm de sí mismo** (usuario, 2027-01-01): eslabones, acople de la cámara, cámara y garra, en la simulación y en el robot real. Lo mantiene la cinemática inversa
         (`visuomotor_bringup/self_collision.py`), la misma en el experto, el puente simulado y el real; la caja de control recibe además un rango por articulación, porque no acepta mallas. Con otro acople:
         `build_collision_model.sh`, sin tocar código. El acople no se rehace (usuario). HOME2 lo deja a 4 mm del antebrazo: prohibida con la muñeca nueva. Guía: `tools/xarm5/collision/README.md`.
      15. **Nombres en inglés** (usuario, 2026-12-31): archivos, parámetros, opciones, claves y atributos nuevos. Herramientas: `pruning_shears`, `fruit_shears`, `fruit_picker`, `sprayer`, `sickle`.
      16. **Cinco catálogos de 400 demostraciones, uno por herramienta** (usuario, 2027-01-01): mitad como su mesa real, limpia, y mitad al aire libre; en el 35 % de cada mitad están las cinco herramientas en la mesa y
         el robot va solo a la del catálogo. Dos quedan al alcance y la misma escena se graba para las dos, idéntica hasta la última hoja: nada más que el selector puede decir cuál se pide. El plan
         (`catalogs_v1/plan.json`) se calcula una vez y lo siguen los dos equipos; el grabador se niega si la escena sale distinta (`scene_sha`).
      17. **Dónde puede aparecer cada herramienta está escrito** (usuario, 2027-01-01): README de la celda, «Dónde puede aparecer cada herramienta». La que se pide, solo donde el brazo llega y nunca con las hojas hacia el robot; el
         rociador, de pie y de frente, ni volteado ni lejos. Las que acompañan, en cualquier parte. Las mismas reglas valen al ponerlas a mano en el robot real. Si cambia una regla, cambiarla en los dos lados.
      18. **Un solo modelo con selector** (usuario, 2027-01-01): cinco números en su propia entrada (`observation.*`), nunca en el estado de 8 D. Primero en la visión y en las acciones, con un interruptor para dejarlo
         solo en las acciones. Implementado el 2027-01-02 (`train.py --selector vision|actions`, clave `observation.selector`): conocimiento 27, §5c.
      19. **Las dos evaluaciones del artículo** (usuario, 2027-01-01): las cinco en la mesa, y que vaya a la indicada; y solo la indicada. Las mismas 200 escenas, por pares.
    - *Documentos:* `tools/sim/celda_xarm5/README.md` (uso), `docs/plans/plan_restante_celda_5_herramientas.md` (lo que falta) y
      `docs/plans/plan_evaluacion_simulada_5_herramientas.md`.
    - *Memoria Modular:* `.agents/knowledge/27_xarm5_cell_twin_and_scanned_tools.md`; lecciones 69–75 de `context.md`.

---

## 7. Comandos de Referencia Rápida

```bash
# 1. Compilación del workspace dentro del contenedor
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "colcon build --symlink-install"

# 2. Lanzar recolección autónoma de datos (genera automáticamente demonstrations_vX.zarr)
docker exec -it -u 1000 visuomotor_ros2 bash -c "ros2 launch visuomotor_data_collection pickup_approximate.launch.py"

# 3. Entrenar Diffusion Policy con el dataset parchado o nuevo
docker exec -it -u 1000 visuomotor_ros2 bash -c "python3 /ros/visuomotor_core/train.py --root /ros/visuomotor_core/datasets/demonstrations_v7_done_fixed.zarr --epoch 100 --batch_size 64 --out_dir /ros/visuomotor_core/outputs/train_500_dataV7_fixed"

# 4. Lanzar inferencia en vivo con el nodo de política
docker exec -it -u 1000 visuomotor_ros2 bash -c "ros2 launch visuomotor_ros2 inference.launch.py"

# 5. Lanzar fine-tuning por refuerzo (DPPO RL)
docker exec -it -u 1000 visuomotor_ros2 bash -c "ros2 launch visuomotor_ros2 rl_training.launch.py"

# 6. Monitoreo en tiempo real con rqt_plot en el Host o contenedor
ros2 run rqt_plot rqt_plot /policy/metrics/done_flag/data /policy/metrics/done_threshold/data /policy/metrics/gripper_cmd/data /policy/metrics/gripper_state/data
ros2 run rqt_plot rqt_plot /rl/metrics/instant_reward/data /rl/metrics/episode_reward/data /rl/metrics/critic_value/data

# 7. Ejecutar campaña de evaluación comparativa pareada (Solo DP vs. DP + RL)
docker exec -it -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && source /ros/install/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp && export ROS_LOCALHOST_ONLY=1 && export ROS_DOMAIN_ID=42 && python3 tools/compare_models.py --episodes 10 --max_steps 1500 --seed 123"

# 8. Regenerar figuras comparativas 2x3 de publicación desde el CSV (sin simulación)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/replot_benchmark.py

# 9. Compilación limpia y auditoría de informe científico en LaTeX
pdflatex -interaction=nonstopmode informe_avance_visuomotor_cd.tex && biber informe_avance_visuomotor_cd && pdflatex -interaction=nonstopmode informe_avance_visuomotor_cd.tex

# 10. Orquestador Maestro Headless (Isaac Sim acelerado 3x-7x + ROS 2 Jazzy)
./tools/sim/run_headless_system.sh sim-only     # Simulación headless + control cartesiano
./tools/sim/run_headless_system.sh collect      # Recolección experta (--episodes N --dataset RUTA)
./tools/sim/run_headless_system.sh rl           # Fine-tuning por refuerzo DPPO (--checkpoint RUTA)
./tools/sim/run_headless_system.sh benchmark    # Benchmarking pareado (--episodes N --dp_ckpt RUTA --rl_ckpt RUTA)
./tools/sim/run_headless_system.sh inference    # Inferencia en vivo de política (--checkpoint RUTA)
./tools/sim/run_headless_system.sh stop         # Detener simulación, nodos y liberar VRAM de inmediato
docker/isaac/isaac_container.sh check|pull|prepare|create --display auto # Crear imagen (Dockerfile, solo Isaac; ROS 2 y entrenamiento en docker/dev) y contenedor (compose, x11/wayland/headless) de Isaac Sim 6.0 en otra máquina; detecta Docker rootful/rootless, GUI por cookie X11 (refresh-x11); README en docker/isaac/

# 11. Analizar convergencia y criterios de parada SOTA sobre curvas de entrenamiento
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/analyze_convergence.py --run_dir visuomotor_core/outputs/train_v8_continuous_convergence

# 12. Entrenamiento Continuo Dinámico (Épocas ∞, Checkpoints cada 10 épocas, Render en vivo cada 500 steps)
docker exec -it -u 1000 -w /ros visuomotor_ros2 bash -c "python3 /ros/visuomotor_core/train.py --root /ros/datasets/demonstrations_v8.zarr --epoch 0 --batch_size 64 --save_every 10 --log_freq 10 --plot_freq 500 --out_dir /ros/visuomotor_core/outputs/train_v8_continuous_convergence"

# 13. Parada Limpia a Demanda del Entrenamiento (sin pérdida de datos ni corrupción)
touch visuomotor_core/outputs/train_v8_continuous_convergence/STOP

# 14. Recolección y Visualización de Demostraciones Reales (RealSense D415 + RTAB-Map VO)
./tools/hardware/run_vo_container.sh ros2 launch visuomotor_bringup realsense_d415_vo.launch.py gui:=true
docker exec -it -u 1000 visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && source install/setup.bash && export ROS_DOMAIN_ID=0 && ros2 run visuomotor_data_collection vo_collector"
docker exec -u 1000 visuomotor_ros2 python3 tools/visualize_dataset.py --dataset datasets/demonstrations_real_v2.zarr --out-dir datasets/visualizations_real_v2

# 15. Recolección con la D435i + RTAB-Map (odometría RGB-D; la prueba de retorno es solo un chequeo rápido, no mide precisión)
./tools/hardware/run_vo_container.sh ros2 launch visuomotor_bringup realsense_d435i_vio.launch.py gui:=false
./tools/hardware/run_benchmark.sh "conf 4"                          # Chequeo rápido: jitter en reposo y retorno a la marca
./tools/hardware/run_data_collection.sh                              # Recolección AUTO (crea demonstrations_real_vX.zarr)
./tools/hardware/run_data_collection.sh demonstrations_real_v5       # Continuar aumentando dataset existente

# 16. Dataset real -> xArm5 (conversor v2: auditoría, filtro, hemisferio) y diagnóstico físico con figuras
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/convert_vio_dataset_to_xarm5.py --src datasets/demonstrations_real_v7.zarr --dst datasets/demonstrations_real_v7_xarm5_v2.zarr --drop-flagged
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/analyze_vio_dataset_quality.py --raw datasets/demonstrations_real_v7.zarr --old datasets/demonstrations_real_v7_xarm5.zarr --new datasets/demonstrations_real_v7_xarm5_v2.zarr --out-dir datasets/evaluations_real_v7_xarm5_v2

# 17. Entrenamiento real xArm5 (relative_ee, EMA, validación por episodio, guardia de RAM; reanudable con --resume)
docker exec -d -u 1000 -w /ros visuomotor_ros2 bash -c "python3 visuomotor_core/train.py --root /ros/datasets/demonstrations_real_v7_xarm5_v2.zarr --epoch 300 --batch_size 64 --num_workers 6 --prefetch_factor 2 --max_rss_gb 12 --save_every 10 --eval_every 10 --val_ratio 0.1 --action_representation relative_ee --color_jitter --out_dir /ros/visuomotor_core/outputs/train_real_v7x5v2_relative_ee_e300 > /ros/visuomotor_core/outputs/train_real_v7x5v2_relative_ee_e300.stdout 2>&1"

# 18. Verificación de despliegue sin hardware (reproducción de la ruta de la Jetson y lazo cerrado ROS 2 con puente simulado)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/replay_policy_offline.py --checkpoint <ckpt> --dataset datasets/demonstrations_real_v7_xarm5_v2.zarr --episodes val --out-dir <dir>
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && source /tmp/xarm_ws/install/setup.bash && source install/setup.bash && python3 tools/xarm5/check_policy_closed_loop_sim.py --checkpoint <ckpt> --dataset datasets/demonstrations_real_v7_xarm5_v2.zarr --episode episode_45 --out-dir <dir>"

# 19. Política vs. líneas base (quedarse quieto, velocidad constante) y ablación visual, sobre varios checkpoints
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/diagnose_policy_baselines.py --run-dir visuomotor_core/outputs/train_real_v7x5v2_relative_ee_e300 --epochs 100,150,200,250,300 --highlight 200 --out-dir visuomotor_core/outputs/train_real_v7x5v2_relative_ee_e300/baseline_diagnostics

# 20. Alcance del xArm5 (manual + modelo del puente) vs. caja de seguridad vs. demostraciones (con caja propuesta opcional)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/analyze_xarm5_workspace.py --dataset datasets/demonstrations_real_v7_xarm5_v2.zarr --out-dir datasets/evaluations_real_v7_xarm5_v2 --propose-y-max 0.45

# 21. Referencia visual de HOME3 (primer frame de las demos) para comparar con la cámara montada antes de armar el brazo
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/export_home3_reference.py --dataset datasets/demonstrations_real_v7_xarm5_v2.zarr

# 22. Diagnóstico de una grabación cruda de la D435i (poses nulas, duplicados, discontinuidades, done en movimiento)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/analyze_vio_dataset_quality.py --raw datasets/demonstrations_real_v7.zarr --raw-diagnostics --out-dir datasets/evaluations_real_v7_xarm5_v2

# 23. Tablero ChArUco A3 9x7 de 36 mm (PDF escrito sin matplotlib, a escala 1:1; imprimir al 100 %, medir con calibre y poner measured: true en charuco_board.yaml)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/hardware/make_charuco_board.py

# 25. Ensayo en el xArm5 real desde el PC (brazo en HOME3, puente lanzado por el usuario, usuario en la parada de emergencia)
tools/xarm5/real_trials/run_trial.sh --dry-run                # etapa B (puente en dry-run; no mueve)
tools/xarm5/real_trials/run_trial.sh 9 "derecha-lejos"        # etapa C, intento 9 (modo real), con métricas y gráfica
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/plot_real_trial.py experiments/xarm5_real_trials/2026-11-23/trial_008   # gráfica de control

# 25b. Ensayos RÁPIDOS (2026-11-29; probados en la Jetson el 2026-11-30; respaldo: el 25): policy_node como servidor (carga y captura del CUDA Graph una vez por sesión), un episodio por intento con servicios y RESET al llegar a HOME. MODEL_DIR=/ros_ws/model_v7 usa el v7. Puesta en marcha: deploy/jetson/README.md, «Modelo v8 (época 125) y ensayos rápidos»
tools/xarm5/real_trials/run_trial_fast.sh server-start
tools/xarm5/real_trials/run_trial_fast.sh home           # entre intentos, con el puente desarmado (sirve también para el 25)
tools/xarm5/real_trials/run_trial_fast.sh --dry-run
tools/xarm5/real_trials/run_trial_fast.sh trial "c5 +90"     # número automático; etiqueta opcional: celda y orientación de las hojas (como las demos v8)
tools/xarm5/real_trials/run_trial_fast.sh server-stop

# 25c. Laboratorio sin terminales en la Jetson (2026-11-29; probado el 2026-11-30; puente sin pinza: BRIDGE_EXTRA_ARGS="gripper_type:=none"): chequeo, cámara y puente en segundo plano (el puente siempre desarmado), vista de HOME3 y checkpoints arbitrarios. Skill de punta a punta: /xarm5-real-robot-trials (.agents/skills/xarm5-real-robot-trials/SKILL.md)
JETSON_REPO=<ruta> tools/xarm5/real_trials/lab.sh check
tools/xarm5/real_trials/lab.sh stack camera-start
tools/xarm5/real_trials/lab.sh stack bridge-start real      # o dry; bridge-stop para cambiar de modo
tools/xarm5/real_trials/lab.sh view
tools/xarm5/real_trials/lab.sh model-push visuomotor_core/outputs/<run>/checkpoints/epoch_N

# 24. Calibración cámara-brida con el xArm5 y el tablero (capture: ROS 2 con cámara + TF del robot; solve: sin ROS, no edita YAML)
python3 tools/xarm5/calibrate_hand_eye.py capture --out-dir datasets/hand_eye/<fecha>
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/calibrate_hand_eye.py solve --samples datasets/hand_eye/<fecha>

# 26. Recolección v8 con guía de inicio a HOME3, inicio/guardado automáticos, programa y bags crudos (ver la guía: rqt_image_view /vo_collector_node/start_guide)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/hardware/make_collection_schedule.py --out experiments/collection_schedules/v8_schedule.csv
COLLECTOR_ARGS="-p auto_start:=true -p auto_save:=true -p schedule_file:=experiments/collection_schedules/v8_schedule.csv -p raw_bag_enabled:=true" ./tools/hardware/run_data_collection.sh demonstrations_real_v8

# 27. Exposición/ganancia/balance automáticos de la D435i -> valores manuales (contenedor de la cámara corriendo)
docker exec -it -u 1000 -w /ros visuomotor_vo_active bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/hardware/read_camera_auto_settings.py"

# 28. Medición de la odometría contra el tablero ChArUco: grabar corridas, evaluar la odometría en vivo y reprocesar con cada candidato
./tools/hardware/record_vio_bag.sh reposo_home3 15
./tools/hardware/record_vio_bag.sh aprox_01
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/hardware/evaluate_pose_estimates.py --run datasets/vio_bags/<bag> --out-dir experiments/vio_measurement/<fecha>"
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/hardware/replay_odometry_candidates.py --run datasets/vio_bags/<bag1> --run datasets/vio_bags/<bag2> --out-dir experiments/vio_replay/<fecha>"

# 29. Probar la cadena de medición sin cámara (bag sintético con verdad conocida)
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/hardware/make_synthetic_vio_bag.py --out /tmp/syn && python3 tools/hardware/replay_odometry_candidates.py --run /tmp/syn --candidates baseline --allow-nominal --ground-truth-topic /ground_truth/optical_pose --out-dir /tmp/syn_replay"

# 31. Colocar el tablero para medir: desde la vista de HOME3, guía de inicio + esquinas vistas, distancia y ángulo (imagen en /board_check/image)
docker exec -it -u 1000 -w /ros visuomotor_vo_active bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/hardware/check_board_view.py"

# 30. Regenerar la referencia de la vista de HOME3 (si cambian la cámara, su montaje, HOME3 o los ArUco de la mesa; la actual sale de imágenes del 2026-11-24, mesa recentrada)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/hardware/make_home3_view_reference.py --images "experiments/vio_gt/2026-11-24/home3_now/home3_*.png"

# 32. Odometría contra el xArm5: planes validados con la caja y el alcance del puente (paradas frente al tablero + aproximaciones de v7)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/vio_gt/plan_vio_gt.py --board <board_plan.json> --home3 <home3_tcp.json> --out-dir experiments/vio_gt/<fecha>/plans

# 33. Una corrida (cámara en este PC con la odometría corriendo, puente desarmado, brazo en HOME3, usuario en la parada de emergencia); --no-arm = solo chequeo previo
tools/xarm5/vio_gt/run_vio_gt.sh static_board --no-arm
tools/xarm5/vio_gt/run_vio_gt.sh static_board

# 34. Calibración cámara-brida (corrida static) y odometría vs. robot (las demás corridas con --hand-eye); resumen entre corridas
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/xarm5/vio_gt/evaluate_vio_gt.py --run experiments/vio_gt/<fecha>/runs/<static> --allow-nominal"
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/vio_gt/summarize_vio_gt.py --session experiments/vio_gt/<fecha> --labels live

# 35. Candidatos de RTAB-Map reprocesados sobre los mismos bags y evaluados contra el robot (sin robot ni cámara; ~2,4 min por bag y candidato)
tools/xarm5/vio_gt/replay_candidates_vs_robot.sh experiments/vio_gt/<fecha> <static_run> baseline,optical_flow,guess_motion <run1> <run2> ...

# 36. Bag -> carpeta tipo TUM (rgb/depth/asociaciones/IMU/calibración) para probar otros frameworks fuera de ROS
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/xarm5/vio_gt/export_bag_frames.py --bag datasets/vio_bags/<bag> --out datasets/vio_frames/<corrida>"

# 37. DROID-SLAM RGB-D offline (el mejor contra el robot) y evaluación contra el robot
docker build -t visuomotor_learned_vo:v1 tools/xarm5/vio_gt/frameworks/learned
docker run --rm --gpus all -u 1000 -e HOME=/tmp -v "$PWD":/ros -w /ros visuomotor_learned_vo:v1 python3 tools/xarm5/vio_gt/frameworks/learned/run_droid.py datasets/vio_frames/<corrida> experiments/vio_gt/<fecha>/frameworks/droid_ft1/<corrida>.tum --filter-thresh 1.0
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/xarm5/vio_gt/evaluate_vio_gt.py --run <corrida> --hand-eye <static>/hand_eye.json --traj-tum <corrida>.tum --traj-frame optical --frame-times datasets/vio_frames/<corrida>/rgb.txt --label droid_rgbd_ft1"

# 38. ORB-SLAM3 (rgbd, rgbd_inertial, mono_inertial) y reevaluación homogénea de todas las fuentes con el resumen comparativo
tools/xarm5/vio_gt/frameworks/run_orbslam3_all.sh experiments/vio_gt/<fecha>
tools/xarm5/vio_gt/frameworks/reeval_all.sh experiments/vio_gt/<fecha>

# 39. ArUco de la mesa en link_base (triangulados con el robot) + vertical real; valida el anclaje de inicio dejando una vista fuera (--write escribe table_markers.yaml)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/vio_gt/calibrate_table_markers.py --run experiments/vio_gt/<fecha>/runs/<static> --frames datasets/vio_frames/<static> --write

# 40. Pose REAL de inicio de cada demo (ArUco + IMU) y conversión anclada con ella (conversor v3; sin --start-poses = supone HOME3)
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && python3 tools/xarm5/estimate_start_poses.py --zarr datasets/demonstrations_real_v8.zarr --out <start_poses.json>"
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/convert_vio_dataset_to_xarm5.py --src datasets/demonstrations_real_v8.zarr --dst <nuevo>.zarr --drop-flagged --start-poses <start_poses.json>

# 41. SESIÓN DE RECOLECCIÓN v8 (demos a mano): chequeo previo + recolector con inicio/guardado automáticos, programa v3 (220: las 4 pendientes de v2 + 9 celdas x 6 orientaciones x 4, rondas balanceadas; V8_SCHEDULE=<csv> elige otro), grilla numerada sobre la mesa y bag crudo con profundidad desde ARMING (continúa el dataset y el programa cada día). En tmux con voz: tools/hardware/v8_tmux.sh camera | collect | guide | show | stop
./tools/hardware/run_v8_session.sh

# 42. Celdas de la mesa en metros (zona que el robot alcanza) y su dibujo en la vista de HOME3 para la guía del recolector
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/hardware/make_v8_cells.py
# 43. Ajustar la grilla a mano: ventana con barras, celdas verdes/rojas según el alcance del robot y límite de los ArUco; [G] guarda v8_cells.yaml y regenera (en vivo si la cámara corre)
tools/hardware/v8_tmux.sh grid

# 44. Validación offline de las demos v8 (DROID por demo, reanudable) e informe OK / REVISAR / REPETIR
tools/xarm5/validate_v8_batch.sh 0 100000 demonstrations_real_v8
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/validate_v8_episodes.py report --dataset datasets/demonstrations_real_v8.zarr --start-poses experiments/v8_validation/demonstrations_real_v8/start_poses.json

# 45. Dataset v8 de ENTRENAMIENTO tras cada sesión: rehace datasets/demonstrations_real_v8_xarm5.zarr desde el crudo (DROID solo en las demos nuevas; poses de DROID obligatorias) y lo reemplaza solo si pasa la verificación
tools/xarm5/make_v8_training_set.sh

# 46. ¿Listo para entrenar y consistente con el dataset de un modelo que funcionó? (el 45 ya lo corre)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/verify_training_dataset.py --dataset datasets/demonstrations_real_v8_xarm5.zarr --reference datasets/demonstrations_real_v7_xarm5_v2.zarr --require-pose-source droid_rgbd --forward

# 47. Congelar el dataset para un entrenamiento (copia con fecha, solo lectura) y entrenar con la copia (resto de argumentos como en el 17)
tools/xarm5/freeze_training_set.sh demonstrations_real_v8_xarm5
docker exec -d -u 1000 -w /ros visuomotor_ros2 bash -c "python3 visuomotor_core/train.py --root /ros/datasets/demonstrations_real_v8_xarm5_<fecha>.zarr <argumentos del 17> --out_dir /ros/visuomotor_core/outputs/<corrida>"

# 48. Métricas del dataset v8 como las de v7 (calidad, diagnóstico crudo en vivo y con DROID, alcance, verificación): pasos en datasets/evaluations_real_v8_xarm5/README.md
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/analyze_v8_dataset_quality.py --raw datasets/demonstrations_real_v8.zarr --droid <armado con DROID>.zarr --train datasets/demonstrations_real_v8_xarm5.zarr --reference datasets/demonstrations_real_v7_xarm5_v2.zarr --out-dir datasets/evaluations_real_v8_xarm5

# 49. Entrenar con monitor: entrenamiento desacoplado + tmux (monitor con hora de fin, log, sin suspender) + README con el comando exacto
TRAIN_TMUX_SESSION=train_v8 tools/train_with_monitor.sh train_real_v8x5_relative_ee_e400 -- --root /ros/datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr --epoch 400 --batch_size 64 --num_workers 6 --prefetch_factor 2 --max_rss_gb 12 --save_every 5 --eval_every 5 --plot_freq 0 --val_ratio 0.1 --action_representation relative_ee --color_jitter
TRAIN_TMUX_SESSION=train_v8 tools/train_with_monitor.sh train_real_v8x5_relative_ee_e400 --resume   # o --monitor-only / --show
tmux attach -t train_v8                                                                               # Ctrl-b d sale sin detener nada

# 50. Estado de un entrenamiento de un vistazo (o --json para agentes)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/training_monitor.py --run-dir visuomotor_core/outputs/train_real_v8x5_relative_ee_e400 --once --tz-offset "$(date +%z)"

# 51. Informe final del modelo elegido (figura + MODEL_CARD.md; no lo genera train.py). --calibration-replay: barrido del auto-stop solo con las demos alcanzables
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/report_real_model.py --run-dir visuomotor_core/outputs/<run> --epoch <N> --replay <run>/replay_e<N>/replay_report.json --calibration-replay <run>/replay_reach_e<N>/replay_report.json --closed-loop <run>/closed_loop_e<N> --out-dir <run>/final_report --model-card <run>/final_report/MODEL_CARD.md --autostop-threshold 0.6 --autostop-patience 5

# 52. Análisis a fondo y figuras para divulgar (ventanas de validación con los pasos DDIM de la Jetson, error alineado al arranque y a la llegada, decisiones con IC bootstrap por demo, ruta de despliegue por categoría y modelo de referencia). Antes: replay_policy_offline.py --save-traces (y --seed N)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/analyze_policy_results.py --run-dir visuomotor_core/outputs/<run> --epoch <N> --diagnostics <run>/baseline_diagnostics_e100-400 --replay <run>/replay_e<N> --replay-seeds <run>/replay_e<N>_s1 --reference-checkpoint deploy/jetson/model_v7 --reference-replay <run>/replay_ref --out-dir experiments/<carpeta>

# 53. Free-Drive sin hardware: puente contra el driver falso, cadena completa (driver + puente + cámara falsa + recolector + armado + verificación) y pruebas
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && source /tmp/xarm_ws/install/setup.bash && source install/setup.bash && python3 tools/xarm5/freedrive/check_freedrive_bridge.py"
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "tools/xarm5/freedrive/check_freedrive_pipeline.sh --episodes 3"
docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && python3 -m pytest tests/test_freedrive_logic.py tests/test_freedrive_builder.py -q"

# 54. Sesión de Free-Drive con el robot (después del piloto P0-P9 de docs/xarm5_free_drive/README.md; el puente queda DESARMADO; FD_DATASET=demonstrations_freedrive_pilot en el piloto)
tools/xarm5/freedrive/fd_session.sh check
tools/xarm5/freedrive/fd_session.sh up
tools/xarm5/freedrive/fd_session.sh collect            # tmux "freedrive": recolector (lo opera el usuario) + voz
tools/xarm5/freedrive/fd_session.sh emergency-exit     # saca el brazo del modo manual (sujetar el brazo; la parada de emergencia manda)
tools/xarm5/freedrive/fd_session.sh down [--stack]

# 55. Free-Drive: crudos Jetson -> PC con sha256, desfase de relojes del piloto y dataset de entrenamiento (derivado; se reemplaza solo si pasa la verificación)
tools/xarm5/freedrive/fd_session.sh pull
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/freedrive/estimate_time_offset.py --raw datasets/raw_freedrive/<ds>
FD_ROBOT_TIME_OFFSET_S=<mediana del piloto> tools/xarm5/freedrive/fd_session.sh build

# 56. Ensayos en tmux con tecla de parada suave (S) y modo libre del done (2026-12-07; skill xarm5-real-robot-trials v0.3)
BRIDGE_EXTRA_ARGS="gripper_type:=none max_linear_speed_m_s:=0.08 max_angular_speed_rad_s:=0.8" tools/xarm5/real_trials/lab.sh stack bridge-start real
DONE_MODE=free MODEL_DIR=/tmp/vtrials/models/T3_e35 tools/xarm5/real_trials/run_trial_fast.sh server-start   # DONE_MODE=stop = parada por el done
tools/xarm5/real_trials/trial_tmux.sh up                                    # ventana: intento arriba, tecla S abajo
MAX_S=90 Z_MIN=0.15 MODEL_DIR=/tmp/vtrials/models/T3_e35 tools/xarm5/real_trials/trial_tmux.sh run "mesa centro"
tools/xarm5/real_trials/trial_tmux.sh wait 270                              # en segundo plano; un solo aviso
tools/xarm5/real_trials/trial_tmux.sh down

# 57. RL en simulación: resumen del entrenamiento DPPO y análisis pareado de la evaluación (McNemar exacto, Newcombe, Holm, Kaplan-Meier)
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/summarize_rl_training.py --run-dir <run>/train_logs --out-dir <run>/summary
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/analyze_rl_eval.py --csv <base_test>/eval_episodes.csv <rl_test>/eval_episodes.csv --split test --reference base_clipxy1.8 --train-run rl_clipxy1.8=<run>/train_logs --out-dir <analysis>

# 58. Diseño 2x2 (modelo x escena) en validación y archivos pesados entre equipos por croc (relay fijo; recibir en carpeta nueva)
docker exec -u 1000 -w /ros/experiments/rl_sim_v2/eval_2x2_val visuomotor_ros2 python3 analyze_2x2.py
CROC_SECRET=<código> croc --yes --overwrite --relay 4.getcroc.com:9009 --out <carpeta_nueva> && (cd <carpeta_nueva> && sha256sum -c SHA256SUMS)

# 59. Celda del xArm5 en Isaac: abrirla, probarla con el driver y el puente reales, y evaluar (experto, política quieta o un modelo) en las 200 posiciones fijas
tools/sim/celda_xarm5/run_cell.sh gui --max-rtf 1.0                          # headless | stop | log
python3 tools/sim/celda_xarm5/check_ros_flow.py --semilla 12 --herramienta fruit_picker --elevacion 0.104       # en el contenedor de ROS, con xarm5_real.launch.py robot_ip:=127.0.0.5
python3 tools/sim/celda_xarm5/check_ros_flow.py --trial experiments/celda_xarm5/evaluation_v11/all_tools.json:12        # con las cinco en la mesa
INSTANCIAS=2 bash tools/sim/celda_xarm5/evaluar.sh experto experiments/celda_xarm5/evaluation_v11/all_tools.json <nombre>      # o one_tool.json; quieta | modelo … <checkpoint>
# Antes del robot real, con el modelo elegido: los retardos de la Jetson, y el programa de la Jetson por toda la cadena de ROS
INSTANCIAS=2 bash tools/sim/celda_xarm5/evaluar.sh modelo experiments/celda_xarm5/evaluation_v11/all_tools.json <nombre> /ros/<checkpoint> --jetson-delays
bash tools/sim/celda_xarm5/ros_policy_trials.sh experiments/celda_xarm5/evaluation_v11/all_tools.json <nombre> <checkpoint> --ids 0,1,2,3,4,5,6,7,8,9

# 60. Rehacer el mundo tras cambiar cell_params.yaml o una herramienta, y llevarlo a otro PC (README de la celda)
bash tools/sim/celda_xarm5/agregar_herramienta.sh fruit_picker=datasets/scans/recolector/refinado_v5
bash tools/sim/celda_xarm5/pack_cell.sh                                      # al disco WD; se pasa por croc, nunca a un sitio público

# 61. Los catálogos de demostraciones: cuántas tocan de cada cosa, el plan con los lugares y el PDF con imágenes (nada de esto graba). Grabar, SOLO con la autorización del usuario
python3 tools/sim/celda_xarm5/demo_recipe.py --per-tool 400
tools/sim/celda_xarm5/plan_catalogs.sh demos experiments/celda_xarm5/catalogs_v2                        # otra receta: otro plan, en otra carpeta. El vigente es catalogs_v1
tools/sim/celda_xarm5/demo_catalog.sh experiments/celda_xarm5/catalogs_v1 <carpeta fuera de git>
REHEARSAL=1 PART=0:10 tools/sim/celda_xarm5/record_catalogs.sh experiments/celda_xarm5/catalogs_v1      # ensayo: no guarda nada
COMPUTER=laptop tools/sim/celda_xarm5/record_catalogs.sh experiments/celda_xarm5/catalogs_v1            # GRABA su parte de los cinco; en la PC de escritorio, COMPUTER=desktop
python3 tools/sim/celda_xarm5/check_catalogs.py <carpeta> datasets/raw_sim/catalogs_v1_* --sheets        # mide cada una de nuevo desde sus datos; se puede correr mientras se graba
CROC_SECRET=<clave> tools/sim/celda_xarm5/share_catalogs.sh send experiments/celda_xarm5/catalogs_v1 0:288 <carpeta de trabajo>     # las pasa al equipo que entrena (allá, receive)
python3 tools/sim/celda_xarm5/build_sim_dataset.py datasets/demonstrations_sim_v1_xarm5.zarr datasets/raw_sim/catalogs_v1_* --forward && python3 tools/sim/celda_xarm5/check_dataset.py <copia congelada>.zarr --per-tool 400

# 62. El brazo contra sí mismo (tools/xarm5/collision/README.md): recargar las formas tras cambiar el acople, segunda opinión con FCL, el puente real contra la caja virtual, y cuánto tarda un ciclo en este equipo
tools/xarm5/collision/build_collision_model.sh xarm5_wrist_v2
tools/xarm5/collision/judge/judge.sh && tools/xarm5/collision/check_bridge.sh
ros2 run visuomotor_bringup self_collision_benchmark.py                      # en el contenedor de la Jetson, antes de usarlo
```

---

## 8. Contrato de Mantenimiento Continuo (Agent Handoff)

Al concluir cada sesión de desarrollo donde se hayan tomado decisiones arquitectónicas, solucionado bugs o actualizado datasets/pesos:
0. El agente activo DEBE reescribir primero `.agents/STATE.md` (estado vivo, ≤ ~150 líneas) y subirlo: es lo que retoma el trabajo si el contexto se pierde.
1. El agente activo DEBE auditar el código fuente línea por línea para certificar su estado funcional real.
2. El agente activo DEBE actualizar `context.md` y este archivo `AGENTS.md`.
3. El agente activo DEBE nutrir de forma aditiva la base de conocimiento modular en `.agents/knowledge/` (consultando los diffs reales de los commits).
4. Se debe invocar el protocolo automatizado definido en `UPDATE_KNOWLEDGE.md` (`/update-knowledge`).
