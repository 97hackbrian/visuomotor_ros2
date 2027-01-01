# Base de Conocimiento Modular (Memoria Infinita del Proyecto)

Esta carpeta (`.agents/knowledge/`) conforma la **memoria a largo plazo persistente** del repositorio `visuomotor_ros2`. Su propósito es almacenar de manera modular, detallada y acumulativa todo el conocimiento técnico, decisiones arquitectónicas, modelos matemáticos y bitácoras de depuración para cualquier agente de IA (Antigravity, Cursor, Windsurf, Claude Code, etc.) y desarrollador humano.

---

## Índice de Módulos Temáticos

| Archivo | Tema Principal | Contenido Clave |
| :--- | :--- | :--- |
| **[`01_diffusion_policy_architecture.md`](./01_diffusion_policy_architecture.md)** | Arquitectura Neuronal | 1D U-Net, ResNet-18 GroupNorm, SpatialSoftmax, FiLM, DDIM Scheduler, Loss de Difusión. |
| **[`02_tensors_and_autostop.md`](./02_tensors_and_autostop.md)** | Tensores y Fin de Tarea | 8D Observación vs 9D Acción, prevención de Fuga Causal (*Causal Leakage*), Auto-Stop Neuronal vs Heurístico. |
| **[`03_data_collection_and_fsm.md`](./03_data_collection_and_fsm.md)** | Recolección de Datos | Generador experto FSM (`pickup_approximate.py`), PID cartesiano, Respawn Quasi-Monte Carlo (Halton), Freno Z y corrección de cuaterniones. |
| **[`04_dataloaders_and_datasets.md`](./04_dataloaders_and_datasets.md)** | Dataloaders y Zarr | Formato Zarr (`mode='a'`), Solución *Copy-Padding* para el bug de truncamiento del horizonte, parcheo seguro de datasets. |
| **[`05_troubleshooting_and_environment.md`](./05_troubleshooting_and_environment.md)** | Entorno y Troubleshooting | Configuración Docker (`-u 1000`, usuario hackbrian), CycloneDDS vs FastDDS, parches de NumPy/cv_bridge, TFs y TF Frames. |
| **[`06_reinforcement_learning_dppo.md`](./06_reinforcement_learning_dppo.md)** | Fine-Tuning con RL | DPPO, MDP sobre espacio de difusión ($K_{\text{ft}}=5$), optimización PPO con clipping y pérdida BC. |
| **[`06_telemetry_metrics_and_rl_evaluation.md`](./06_telemetry_metrics_and_rl_evaluation.md)** | Telemetría y Métricas RL | Tópicos en tiempo real (`/rl/metrics/`), registro CSV y curvas headless con matplotlib. |
| **[`06_scientific_latex_reporting_and_tikz.md`](./06_scientific_latex_reporting_and_tikz.md)** | Redacción Científica y TikZ | Erradicación de sesgos de IA, diagramación TikZ nativa y justificación de test de Wilcoxon. |
| **[`07_scientific_benchmarking_and_metrics.md`](./07_scientific_benchmarking_and_metrics.md)** | Benchmarking Experimental | Protocolo de toma de datos, reproducibilidad y diseño factorial cruzado. |
| **[`07_sota_visuomotor_evaluation_and_uncertainty.md`](./07_sota_visuomotor_evaluation_and_uncertainty.md)** | Evaluación SOTA e Incertidumbre | Predicción Conforme (PlanCP al 95%), Diff-DAgger UQ, Verificadores Best-of-N y AdaBoost con tocones. |
| **[`08_3d_diffusion_policy_and_ml_rigor.md`](./08_3d_diffusion_policy_and_ml_rigor.md)** | Visión 3D (DP3) y Rigor ML | DP3Encoder sin BatchNorm, FPS a 512/1024 pts, cropping de mesa, partición estricta por episodios (Ley de Kolter). |
| **[`08_off_ros_logging_and_benchmarking.md`](./08_off_ros_logging_and_benchmarking.md)** | Logging Off-ROS y SQLite | Logger `coloredlogs`, benchmark nanosegundo GPU VRAM y base de datos relacional fail-safe. |
| **[`09_comparative_benchmarking_and_precision_metrics.md`](./09_comparative_benchmarking_and_precision_metrics.md)** | Benchmarking Pareado y Modelo TCP | Evaluación pareada Halton QMC (Solo DP vs DP+RL), modelo TCP $79.0\text{ mm}$ y panel gráfico 2x3. |
| **[`10_sim_to_real_finetuning_and_residual_policies.md`](./10_sim_to_real_finetuning_and_residual_policies.md)** | Transferencia Sim-to-Real | Few-Shot Fine-Tuning (Co-Fine-Tuning/LoRA) vs Residual Policy Learning (ResiP/TRANSIC) en control cartesiano. |
| **[`11_isaac_sim_headless_acceleration.md`](./11_isaac_sim_headless_acceleration.md)** | Aceleración Headless ($3\times\text{--}7\times$) | SimulationApp headless, reajuste en memoria a $256 \times 256$, rateLimit desanclado, orquestación en host y micro-daemon TCP inter-contenedor. |
| **[`18_vio_estimator_selection_droid_slam.md`](./18_vio_estimator_selection_droid_slam.md)** | Elección del estimador de pose (VIO) | DROID-SLAM RGB-D offline elegido contra el xArm5 (8 corridas, 6 frameworks): protocolo, resultados, argumento práctico y teórico, límites y archivos para el paper. |
| **[`22_depth_input_evaluation.md`](./22_depth_input_evaluation.md)** | La profundidad como entrada (cámara en la muñeca) | DP3 leído completo, SOTA para cámara en la muñeca (iDP3, huecos frente a ruido, Point Cloud Matters, PointMapPolicy, DIPOLE), huecos y ruido medidos en v8, impacto en el código (CBM), matriz de 15 opciones y plan de ablación (sin implementar). |
| **[`21_xarm5_free_drive_demonstrations.md`](./21_xarm5_free_drive_demonstrations.md)** | Demostraciones con el xArm5 en Free-Drive | Recolección moviendo el brazo a mano (modo 2) con la D435i en la brida y la pose de los encoders: decisiones, seguridad del puente, formato crudo v1, armado del dataset, scripts de sesión y piloto pendiente (sin hardware todavía). |
| **[`23_combined_dataset_v8v9fd_and_archive.md`](./23_combined_dataset_v8v9fd_and_archive.md)** | Dataset único v8 + v9 + Free-Drive y archivo | Copias congeladas (T1 / T3-T6), corrección de la mesa elevada +10,4 cm validada por fuente de pose (encoders frente a DROID), partición de validación fija, fig9, cambio condicionado de entrenamientos, archivo verificado al disco WD y elección de T1 e35 / T3 e35 por reproducción. |
| **[`24_isaac_sim_docker_rootless.md`](./24_isaac_sim_docker_rootless.md)** | Isaac Sim 6.0 en Docker rootful y rootless | Instalador unificado (detección de daemon, `prepare` dual con subuid/setgid, X11 por cookie con `refresh-x11` sin cambiar inodo, `pull` por digest, proyecto compose protegido), configuración del host rootless en `practicas-Disc`, limitación de red `slirp4netns` y verificaciones. |
| **[`25_rl_sim_v2_env_fidelity.md`](./25_rl_sim_v2_env_fidelity.md)** | Fidelidad del entorno de simulación frente al lazo de v7 (RL v2) | Siete diferencias medidas entre `GymROS2Env` y el lazo con que se grabó v7 (paso de control, cámara, suavizador, cuaternión, controlador identificado, enrollado de la muñeca, corte de la pinza), sus arreglos, la validación (8/8 réplicas de v7; base 4/10 en las poses de octubre) y el atajo inicio-objeto del dataset v7. |
| **[`26_dppo_sim_v2_campaign_results.md`](./26_dppo_sim_v2_campaign_results.md)** | Campaña DPPO en simulación v2: diseño, ejecución y resultados (2026-12-17/20) | Poses preregistradas, McNemar/Newcombe/Holm, escena cambiada después de v7 y diseño 2×2 (base 9/30 → 25/30 en la escena reconstruida), entrenamiento (233 iteraciones, 431 episodios), iter_80, test (ID 46/100 frente a 30/100, Holm 0,011; sin cambio en OOD), falla de física de una instancia y su repetición, lecciones de operación entre dos equipos. |
| **[`27_xarm5_cell_twin_and_scanned_tools.md`](./27_xarm5_cell_twin_and_scanned_tools.md)** | La celda real del xArm5 en Isaac Sim (caja de control virtual, driver y puente reales) y las cinco herramientas escaneadas: decisiones del usuario, agarres, `experts.Cierre`, formas de choque, escaneo con la D435i, jaula del recolector como lámina, evaluación prerregistrada (experto 200/200), cinco catálogos de 400 demostraciones, dónde puede aparecer cada herramienta, el modelo con selector y la bitácora del 2026-12-30 al 2027-01-01. |

---

## Reglas de Mantenimiento Aditivo

1. **Nunca sobreescribir ni degradar conocimiento histórico:** La información en esta carpeta se nutre de forma aditiva y acumulativa.
2. **Auditoría previa línea por línea:** Antes de modificar cualquier archivo de conocimiento, el agente debe leer los códigos fuente línea por línea para certificar que lo documentado refleja el estado funcional exacto del software.
3. **Revisión de Commits por Código:** Al analizar cambios recientes, el agente debe inspeccionar los diffs reales de código y no únicamente los mensajes descriptivos de los commits.
