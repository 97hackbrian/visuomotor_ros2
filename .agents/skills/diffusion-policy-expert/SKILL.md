---
name: diffusion-policy-expert
description: Advanced knowledge base and best practices for tuning, debugging, and improving Diffusion Policy (DP) models in robotic visuomotor control. Includes architectural pipelines, mathematical formulations, and troubleshooting guides.
---

# Diffusion Policy Expert Knowledge Base (v1.3)

## 1. La Jerarquía Visuomotora (The Robotics AI Stack)
El ecosistema visuomotor opera en 6 capas rigurosamente desacopladas:

1. **El Dominio $\rightarrow$ Visuomotor Control:** Píxeles crudos directos a comandos de motores (End-to-End).
2. **La Metodología $\rightarrow$ Behavior Cloning (Imitation Learning):** Enseñar al robot copiando demostraciones de un maestro experto, sin funciones de recompensa manuales.
3. **El Paradigma Generativo $\rightarrow$ Diffusion Policy:** Usar modelos de difusión para mapear imágenes a distribuciones multimodales de trayectorias completas, evitando el promedio catastrófico de acciones.
4. **La Arquitectura (El Cerebro) $\rightarrow$ 1D Temporal U-Net + ResNet-18:**
   - **ResNet-18 + Spatial Softmax:** Extrae keypoints visuales métricos ($K=32 \rightarrow 64$ dimensiones latentes). Sustituye **siempre** `BatchNorm2d` por `GroupNorm(num_groups=C // 16)` para estabilizar el cálculo de medias/varianzas con batch sizes pequeños y evitar derivas en el decaimiento móvil exponencial (EMA).
   - **FiLM (Feature-wise Linear Modulation):** El vector de condicionamiento global ($\mathbf{cond} \in \mathbb{R}^{144}$ para $T_{obs}=2$) modula las activaciones intermedias temporales de la U-Net aplicando $\gamma(e) \cdot \text{GroupNorm}(h) + \beta(e)$ en cada bloque residual.
   - **1D Temporal U-Net vs DiT:** Para tareas continuas de *Pick&Place* con datasets de escala moderada (< 2,000 episodios), la CNN 1D es inmensamente superior: entrena en minutos/horas, converge a *Flat Minima* estables y no sufre el sobreajuste severo típico de los *Diffusion Transformers* (DiT).
5. **El Algoritmo (Motor Matemático) $\rightarrow$ DDIM (Denoising Diffusion Implicit Models):**
   - **Squared-Cosine Beta Schedule:** Curva no lineal que preserva la estructura de la trayectoria en los primeros niveles de ruido.
   - **Predicción $\epsilon$ (Epsilon):** La U-Net predice el ruido Gaussiano introducido, estabilizando la topología del gradiente frente a la predicción directa de $x_0$.
   - **Inferencia DDIM:** Comprime 100 pasos de difusión en **10 saltos deterministas** (~30 ms en GPU), logrando ciclos de control a 20 Hz.
6. **Estrategia de Ejecución $\rightarrow$ Receding Horizon Control (RHC) & ROS 2 Filtering:**
   - Predice un horizonte futuro de $H=16$ pasos.
   - **Temporal Ensemble:** Promedia bloques continuos superpuestos con decaimiento exponencial $w_j = \exp(-k \cdot j)$ para suavizado de alta fidelidad.
   - **Filtro 1-Euro Adaptativo:** Elimina micro-vibraciones de alta frecuencia en reposo sin añadir desfase temporal (*lag*) en tránsitos rápidos.

---

## 2. Pipeline Completo del Sistema

```mermaid
flowchart TD
    %% --- RECOLECCIÓN DE DATOS ---
    subgraph DataGen [FASE 1: Generación de Datos Sintéticos Expertos]
        direction TB
        H[Halton QMC 3D: XY Yaw]:::math --> FSM[Expert FSM: 12 Estados]:::control
        FSM --> PID[Cartesian PID 100Hz: max_speed 0.20 m/s]:::control
        PID --> RobotState["Propiocepción 8D (Qw >= 0)"]:::hardware
        Cam[Cámara RGB Muñeca 256x256]:::hardware --> ImgData[Imágenes RGB]:::database
        RobotState --> ZARR[("Zarr Dataset: demonstrations_vX.zarr")]:::database
        ImgData --> ZARR
        ZARR --> VDG[Verificación de Integridad: verify_dataset_frequency.py]:::control
    end

    %% --- DATALOADER & REGULARIZACIÓN ---
    subgraph DataloaderPipe [FASE 2: Ingesta, Copy-Padding y Regularización]
        direction TB
        VDG --> CP[Copy-Padding Terminal: Repite Último Frame H=16]:::math
        CP --> DropProp[Proprioception Dropout: 15% Ceros]:::math
        DropProp --> Norm[Normalización Min-Max: -1 a 1 con eps=1e-4]:::math
        Norm --> Batch[Batch Tensorizado 64]:::database
    end

    %% --- ENTRENAMIENTO ---
    subgraph TrainPipe [FASE 3: Entrenamiento - Forward Diffusion]
        direction TB
        Batch --> GroundTruth[Acción Experta 16x9]:::database
        RealNoise[Ruido Gaussiano N:0,I]:::database --> NoisyTraj
        GroundTruth -->|Inyección Ruido Coseno t| NoisyTraj[Trayectoria Ruidosa 16x9]:::database
        NoisyTraj --> UNET_T[1D Temporal U-Net: GroupNorm + Mish]:::neuralnet
        Batch -->|Visión 64D + Propio 8D x Obs=2| FiLMMod[Modulación FiLM 144D]:::math
        FiLMMod -.-> UNET_T
        UNET_T --> PredNoise[Epsilon Predicho]:::database
        PredNoise --> Loss{Masked MSE Loss}:::math
        RealNoise --> Loss
        Loss --> Opt[AdamW + CosineAnnealingLR]:::math
    end

    %% --- INFERENCIA ---
    subgraph InferPipe [FASE 4: Inferencia en Vivo ROS 2 - 20 Hz]
        direction TB
        CamLive[Cámara /rgb]:::hardware --> PrepImg[Resize 256x256 + Norm]:::math
        RobLive[TF link_base + /joint_states]:::hardware --> PrepState["Estado 8D (Qw >= 0)"]:::math
        PureNoise[Ruido Gaussiano Inicial 16x9]:::database --> DDIM[DDIM Solver: 10 Pasos]:::math
        DDIM --> UNET_I[1D U-Net Congelada bfloat16]:::neuralnet
        PrepImg & PrepState --> FiLMModLive[FiLM Conditioning]:::math
        FiLMModLive -.-> UNET_I
        UNET_I --> RawChunk[Acción 16x9 Desnormalizada]:::database
        RawChunk --> TempEns[Temporal Ensemble: Exp Decay w = exp -k*age]:::math
        TempEns --> CheckStop{Auto-Stop Neuronal: Dim 9 >= Umbral?}:::control
        CheckStop -- Sí --> Freeze[State.DONE: Congelar Brazo y Gripper]:::control
        CheckStop -- No --> Filter[Filtro 1-Euro: PoseSmoother]:::control
        Filter --> ROS2Cmd[/target_frame: Cartesian Motion Controller/]:::hardware
    end
```

---

## 3. Diagnóstico de Entrenamiento y Convergencia (*Flat Minima*)

### El Fenómeno del "Flat Minima" y la Oscilación de Pérdida
En políticas visuomotoras continuas basadas en difusión:
* **El MSE Loss NUNCA desciende a 0.0:** Debido a la naturaleza estocástica del ruido forward inyectado, el loss MSE converge típicamente a una meseta oscilante entre `0.003` y `0.008`.
* **Criterio de Parada Temprana:** Al estabilizarse en esta meseta durante varias decenas de épocas, el entrenamiento **debe detenerse**. Extender el entrenamiento con el objetivo de reducir el loss a mínimos extremos provoca sobreajuste a *Sharp Minima*, destruyendo la capacidad del modelo para generalizar ante variaciones visuales y de postura.
* **Tasa de Aprendizaje y Escala de Lote:**
  $$\text{lr} = 1.0 \times 10^{-4} \cdot \sqrt{\frac{\text{batch\_size}}{64}}$$
  El uso de `AdamW` (`weight_decay = 1e-6`) con `CosineAnnealingLR` garantiza una navegación suave en la meseta de mínimos planos.

---

## 4. Técnicas Clave de Robustez y Anti-Overfitting

### A. Proprioception Dropout (15%)
* **Problema:** Un modelo que recibe la propiocepción $[X, Y, Z, q_x, q_y, q_z, q_w]$ en todo momento tiende a aprender trayectorias en lazo abierto (*blind dead-reckoning*), ignorando las imágenes de la cámara.
* **Técnica:** En `zarr_dataset.py`, aplicar aleatoriamente con un 15% de probabilidad:
  ```python
  if torch.rand(1).item() < 0.15:
      state = torch.zeros_like(state)
  ```
  Esto fuerza al encoder visual (ResNet-18 + SpatialSoftmax) a guiar activamente el efector final basándose en la retroalimentación visual en vivo.

### B. Corrección de Semiesfera y Doble Cubierta de Cuaterniones (*Double Cover*)
* **Propiedad de $SO(3)$:** Los cuaterniones $q$ y $-q$ representan exactamente la misma orientación física tridimensional. Sin embargo, para una red neuronal convolucional o una función de pérdida L2, predecir $-q$ cuando la meta está en $q$ produce un gradiente enorme y destructivo que atraviesa el origen $\|q\| \rightarrow 0$.
* **Regla Inviolable:** Forzar siempre que la componente escalar de los cuaterniones en la observación y acciones pertenezca a la semiesfera superior:
  ```python
  if q[3] < 0.0:
      q = -q
  ```
  En interpolaciones SLERP del generador sintético:
  ```python
  dot = np.sum(q1 * q2)
  if dot < 0.0:
      q1 = -q1
      dot = -dot
  ```
* **Excepción (xArm5 real, garra hacia abajo):** ahí $q_w \approx 0$ y la regla $q_w \ge 0$ es discontinua (1015 saltos
  de signo en `demonstrations_real_v7_xarm5.zarr`). Usar la semiesfera `home` ($\mathbf{q}\cdot\mathbf{q}_{\text{home}} \ge 0$),
  que el checkpoint guarda en `config.json` (`quaternion_hemisphere`) y `policy_node` lee con `auto`. Ver §13.

### C. Freno Dinámico en Z (Prevención de Desenfoque Óptico)
* Movimientos rápidos de rotación del gripper combinados con descensos bruscos provocan *Motion Blur* severo en la cámara de muñeca, degradando las activaciones del ResNet.
* **Solución:** Incluir un multiplicador de "velocidad tortuga" (`turtle_descent_multiplier: 0.15`) y modular la velocidad de descenso en $Z$ de forma inversamente proporcional al error angular pendiente.

### D. Calibración Cinemática Óptima (Frontera Pareto 0.20 m/s)
* **Velocidad Traslacional (`max_speed_m_s: 0.20`):** Equilibrio óptimo entre dinamismo y estabilidad física (~56 s de pared por ciclo). Suprime sobreimpulsos inerciales durante `ALIGN_ROTATION` y amortigua el contacto fino durante `SETTLE`.
* **Purga de Tiempos Muertos de FSM:**
  - `wait_time_s: 0.8`: Asimilación física de respawn Halton ($0.3\text{ s}$ reposicionamiento + $0.5\text{ s}$ estabilización estática).
  - `reset_joints_duration_s: 1.5`: Retorno articular continuo a Home.
  - `settle_time_s: 0.1`: Transición rápida a cierre tras descenso.
  - `hold_target_time_s: 2.0`: Garantiza el piso matemático exacto de 40 frames continuos con `done_flag = 1.0` a 20 Hz.

---

## 5. Modelado de Fin de Tarea (Auto-Stop) y Reglas de Tensores

### A. Especificación Formal de Tensores
* **Observación (`observation.state`) — 8 Dimensiones:**
  Modela magnitudes físicas medidas por hardware en el instante $t$:
  `[X, Y, Z, Qx, Qy, Qz, Qw, Gripper_Actual]` (con $Q_w \ge 0$).
* **Acción (`action`) — 9 Dimensiones:**
  Modela la trayectoria futura predicha para los siguientes 16 timesteps:
  `[Target_X, Target_Y, Target_Z, Target_Qx, Target_Qy, Target_Qz, Target_Qw, Target_Gripper, Done_Flag]`
  - Dimensión 8 (`Done_Flag`): Probabilidad continua $[0, 1]$ de finalización de tarea.

### B. Regla Fundamental: Prohibición de Fuga Causal (*Causal Leakage*)
> [!CRITICAL]
> **La señal de parada (`done`) JAMÁS debe formar parte de la observación `observation.state`.**
* La señal de parada es una **decisión cognitiva de salida**, no un sensor físico de entrada. Si entra a la observación, se crea una dependencia circular en inferencia donde el nodo requeriría un oráculo externo para saber qué alimentar a la red, y la red colapsaría aprendiendo simplemente a copiar la entrada a la salida.

### C. El Bug del Recorte del Horizonte (*Horizon Truncation Bug*) y Solución Copy-Padding
* **El Problema:** Al predecir $H=16$ pasos futuros, un dataloader ingenuo descarta los últimos 16 frames de cada demostración para evitar indexar fuera del array. Si el fin de la tarea se grabó en los últimos frames, el modelo entrena con un $100\%$ de muestras con `done = 0.0`.
* **Solución Mandatoria (*Copy-Padding*):** Replicar el último vector de acción terminal (que contiene la pose final y `done = 1.0`) hasta completar los 16 pasos:
  ```python
  pad_len = self.h_act - actual_len
  pad_actions = np.repeat(actual_actions[-1:], pad_len, axis=0)
  actions = np.concatenate([actual_actions, pad_actions], axis=0)
  ```
  Esto enseña a la red a detenerse y permanecer estática en destino cuando la imagen confirma el éxito.
  *Nota Crítica:* Para que el copy-padding sea efectivo, el colector sintético debe garantizar al menos 40 frames continuos (2.0 s a 20 Hz) de retención en destino con `done = 1.0`.

### D. Doble Capa de Auto-Stop Desacoplado en Inferencia
1. **Auto-Stop Neuronal (Primario):**
   - Parámetros: `enable_neural_auto_stop: true` y `neural_auto_stop_threshold` según el YAML: `0.05` en simulación (`visuomotor_ros2/config/policy_params.yaml`) y `0.60` durante `neural_auto_stop_patience_steps: 5` en el xArm5 real (`deploy/jetson/config/jetson_policy_params.yaml`). El `0.5` de `policy_node.py` solo rige si ningún YAML lo fija.
   - En inferencia pareada y benchmarking en simulación, el umbral es `neural_auto_stop_threshold` (`0.50` por defecto; `visuomotor_ros2/config/rl_training_params.yaml` o `--neural_auto_stop_threshold`) y se complementa con puerta de proximidad a Home (`dist_home < 0.10 m` en `tools/compare_models.py`; `arrival_thresh` en `tools/evaluate_convergence_checkpoints.py`).
   - Se activa cuando $\text{action}[0, 8] \ge \text{umbral}$.
   - Pasa inmediatamente a `State.DONE`, congela el brazo y retiene el gripper.
2. **Auto-Stop Heurístico (Respaldo):**
   - Parámetros: `enable_heuristic_auto_stop: false`, `auto_stop_variance_threshold: 1.0e-7`, `auto_stop_patience_steps: 20`.
   - Monitorea la varianza cartesiana 3D en ventana deslizante; si el robot permanece quieto durante la ventana de paciencia, asume finalización asintótica.

---

## 6. Pipeline de Suavizado y Ejecución Cinemática en Tiempo Real

Para mitigar el jitter sin retrasar la respuesta:
1. **Capa 1: Temporal Ensemble (Receding Horizon):**
   Combina predicciones solapadas mediante decaimiento exponencial:
   $$w_j = \exp(-k \cdot j)$$
   $$\bar{A}_t = \frac{\sum_j w_j A_t^{(j)}}{\sum_j w_j}$$
   Con $k = 0.0$ (promedio plano, máxima suavidad) o $k = 0.01$ (SOTA).
2. **Capa 2: Filtro 1-Euro Adaptativo (`pose_smoother.py`):**
   Modula la frecuencia de corte según la velocidad del efector:
   $$f_c = f_{c,\min} + \beta \|\hat{\dot{x}}\|$$
   - Aplica desenvolvimiento angular de Euler (`np.unwrap`) en cuaterniones para evitar discontinuidades en $\pm\pi$.
   - Timeout de 0.5 s para resetear memorias si la inferencia se suspende.
3. **Capa 3: Publicación Unidimensional del Gripper:**
   El controlador en simulación espera un `Float64MultiArray` con **estrictamente 1 elemento** `[pos]`. Publicar arreglos bidimensionales produce el rechazo silencioso de la orden.

### D. Orquestación Automatizada Headless (Isaac Sim + ROS 2)
* **Inferencia de Política:** `./tools/sim/run_headless_system.sh inference --checkpoint RUTA`
* **Fine-Tuning RL DPPO:** `./tools/sim/run_headless_system.sh rl --checkpoint RUTA`
* **Parada Limpia y Recuperación de VRAM:** `./tools/sim/run_headless_system.sh stop`

---

## 7. El Paradigma Dual: Diffusion Policy vs. RL Fine-Tuning (DPPO)

En robótica visuomotora generativa, no se debe confundir el aprendizaje por refuerzo con un explorador de espacio abierto desde cero:

1. **Diffusion Policy (Behavior Cloning):**
   - Modela la distribución multimodal global $p(A_{t:t+H} \mid O_t)$ a partir de las demostraciones expertas.
   - Es el responsable de la navegación global, el acercamiento macro y la cobertura espacial aprendida por el generador Halton Quasi-Monte Carlo.
2. **DPPO (RL Fine-Tuning):**
   - Opera como un **optimizador local fino (*micro-tuning*)** sobre la cadena de difusión inversa.
   - Su objetivo científico es mitigar el *covariate shift*, absorber micro-deslizamientos durante el contacto físico y calibrar el instante exacto de detención del auto-stop neuronal (`done_flag`).
3. **Calibración Empírica del Pseudo-Sensor de Contacto:**
   - Para evitar falsos positivos o negativos al validar el agarre, la discrepancia elástica $\delta = p_{\text{medida}} - p_{\text{cmd}}$ se calibra empíricamente:
     - En vacío: $\delta = 0.0000\text{ m}$.
     - Con objeto rígido: $\delta = +0.0014\text{ m}$ ($1.4\text{ mm}$).
     - Umbral óptimo de decisión: $\theta = 0.0007\text{ m}$ ($0.7\text{ mm}$).
   - En vuelo libre ($\Delta z \ge 8\text{ cm}$ con orden de cierre activa), el agarre se certifica incondicionalmente para evitar falsos descartes provocados por oscilaciones inerciales.
4. **Sincronización Determinista de Respawn en Simulador:**
   - Para invalidar el filtro de caché en nodos Script de OmniGraph (`last_lin_processed`), el reset debe inyectar un **pulso bifásico con micro-jitter** ($Z+4\text{ cm}$, $\pm 0.5\text{ mm}$) seguido del pulso en cota de mesa.
   - Requiere $2.0\text{ s}$ de retención gravitacional en Home con pinza abierta y purgado de semáforo de cámara antes de computar acciones de RL.

---

## 8. Eje de Demostradores Expertos y Controladores SOTA (MPC, cuRobo, CRISP)

El rendimiento final de la política visuomotora depende fuertemente de la calidad de las demostraciones y del controlador de bajo nivel:

1. **Demostrador Experto Piloto (PID Cartesiano):**
   - Sirve como prueba de concepto para recolectar datos rápidamente (`pickup_approximate.py`), pero adolece de rigidez ante colisiones y posibles sobreimpulsos.
2. **Demostradores Expertos SOTA para Generación de Datasets:**
   - **Model Predictive Control (cuRobo GPU MPC):** Optimización cinemática acelerada en GPU sujeta a restricciones de barrera, suavidad y evasión de singularidades.
   - **Cartesian Impedance Control (CRISP):** Framework en `ros2_control` para acoplar la inferencia de políticas de aprendizaje con control de rigidez ($K$) y amortiguamiento ($D$) compliante a $1\text{ kHz}$.
3. **Diseño Factorial para Publicaciones Científicas:**
   - Se debe cruzar sistemáticamente:
     $$\text{Dataset}(D_{\text{PID}}, D_{\text{MPC}}, D_{\text{CIC}}) \times \text{Modelo}(\text{Solo DP}, \text{DP + RL})$$
     Permitiendo aislar qué porcentaje de la precisión y robustez proviene de la red generativa frente al controlador de ejecución.

---

## 9. Estándar de Logging y Benchmarking Científico Off-ROS

Todo código dentro de `visuomotor_core` debe implementar:
1. `configure_logging(level=logging.DEBUG, log_file=...)`: Integración con `coloredlogs`, resolución en milisegundos, identificación de hilos de DataLoaders y supresión de librerías externas.
2. `@contextmanager def benchmark(operation_name, log, track_gpu=True)`: Monitoreo con `time.perf_counter_ns()`, formateo con `humanize` y reporte de pico de memoria VRAM GPU (`torch.cuda.max_memory_allocated()`).
3. Cero llamadas a `print()` en bucles de entrenamiento y estricta ausencia de dependencias de ROS (`rclpy`) en el núcleo de Deep Learning.

---

## 10. Evolución hacia Visión 3D: Principios y Patrones de 3D Diffusion Policy (DP3)

Para superar la limitación de extrapolación plana de los modelos 2D (que requieren cientos de demostraciones), la arquitectura **DP3** (Ze et al., 2024) establece los siguientes patrones de diseño:

1. **Representación por Nubes de Puntos Dispersas:**
   - Desproyección de mapas de profundidad a coordenadas cartesianas mediante la matriz intrínseca $K$ de la cámara.
   - **Workspace Bounding Box Cropping:** Recorte estricto del volumen de la mesa ($X, Y, Z$). Omitir este recorte reduce la tasa de éxito de $78.3\%$ a $45.3\%$.
   - **Farthest Point Sampling (FPS):** Reducción determinista a $512$ o $1024$ puntos geométricos.
   - **Supresión de Canales RGB:** Procesar únicamente $(X, Y, Z)$ desvincula la política de texturas y colores, otorgando invarianza de apariencia inmediata.

2. **Arquitectura del `DP3Encoder` (Por Qué PointNet Clásico Falla):**
   - El PointNet estándar (con T-Net y `BatchNorm`) colapsa en control continuo ($15.7\%$ de éxito).
   - La eliminación de T-Net y `BatchNorm`, sustituidos por `LayerNorm` en un MLP de 3 etapas con proyección latente a 64D, eleva el éxito al **$78.3\%$**:
     ```python
     Linear(3, 64) -> LayerNorm -> ReLU ->
     Linear(64, 128) -> LayerNorm -> ReLU ->
     Linear(128, 256) -> LayerNorm -> ReLU ->
     max_pool(dim=1) -> Linear(256, 64) -> LayerNorm(64)
     ```
3. **Predicción de Muestra ($x_0$-prediction) vs. Ruido ($\epsilon$-prediction):**
   - En espacios de acción continuos ($16 \times 9$), predecir directamente la trayectoria limpia desruidizada $A^0$ en el solver DDIM converge significativamente más rápido que predecir el ruido residual $\epsilon$.
4. **Simple DP3 para Inferencia de Alta Velocidad (25.3 FPS):**
   - Poda de canales internos en la U-Net temporal 1D que duplica la frecuencia de ejecución ($12.7 \to 25.3\text{ FPS}$) preservando más del $95\%$ del desempeño.

---

## 11. Transferencia Sim-to-Real: Few-Shot Fine-Tuning vs. Residual Policy Learning (ResiP/TRANSIC)

Al transferir políticas generativas desde simulación (Isaac Sim) al hardware físico (ej. xArm Lite6 en entornos agrícolas o industriales), el ingeniero debe evaluar la interacción entre la representación de acción, la adaptación perceptual y la física de contacto:

### 1. Amortiguamiento Inductivo por Espacio Cartesiano ($16 \times 9$ SE(3))
- **Aislamiento Dinámico:** La política visuomotora no emite torques ni voltajes directos ($\boldsymbol{\tau}$), sino secuencias temporales de poses cartesianas absolutas $[X, Y, Z, q_x, q_y, q_z, q_w, \text{gripper}, \text{done}] \in \mathbb{R}^{16 \times 9}$.
- **Absorción de la Brecha:** El controlador de bajo nivel (FZI Cartesian Controller o PID articular a 100 Hz) absorbe más del **$90\%$ de las discrepancias dinámicas** (masa de eslabones, fricción de cajas reductoras armónicas, curvas térmicas de motores).
- **Concentración de la Brecha:** El *Sim-to-Real gap* se circunscribe estrictamente a:
  1. *Brecha Perceptual (Visual):* Texturas, sombras dinámicas y variaciones fotométricas por radiación solar directa.
  2. *Brecha de Contacto (Mecánica):* Rigidez de sustratos/pedúnculos, micro-deslizamiento y fricción interfacial de la pinza.

---

### 2. Opción 2: Few-Shot Fine-Tuning y Prevención de Olvido Catastrófico
El ajuste fino supervisado inicializa los pesos con el modelo preentrenado en simulación ($\boldsymbol{\theta}_{\text{sim}}$) y continúa la optimización con pocas demostraciones humanas reales ($\mathcal{D}_{\text{real}}$, 15–40 episodios teleoperados):

- **Patología del Fine-Tuning Ingenuo:** En modelos de difusión (*Denoising Score Matching*), reentrenar únicamente sobre $\mathcal{D}_{\text{real}}$ distorsiona gravemente el gradiente $\nabla_{\mathbf{A}} \log p(\mathbf{A}|\mathbf{O})$ fuera del soporte reducido de los datos reales, destruyendo las cuencas de atracción (*recovery behaviors*) aprendidas en simulación.
- **Co-Fine-Tuning (Data Mixing Ratio 20/80):**
  Cada minilote durante el ajuste fino se muestrea combinando datos reales y sintéticos:
  $$\mathcal{L}_{\text{total}}(\boldsymbol{\theta}) = \alpha \mathbb{E}_{\mathcal{D}_{\text{real}}}[\mathcal{L}_{\text{MSE}}(\boldsymbol{\theta})] + (1 - \alpha) \mathbb{E}_{\mathcal{D}_{\text{sim}}}[\mathcal{L}_{\text{MSE}}(\boldsymbol{\theta})], \quad \alpha \in [0.2, 0.3]$$
  Esto adapta el codificador a la iluminación del huerto sin desmoronar la cinemática global.
- **PEFT / LoRA en Bloques FiLM (IEEE RA-L / ICANN 2024–2025):**
  Congelar los pesos base $W_0$ de la U-Net temporal y adaptar las proyecciones mediante matrices de bajo rango:
  $$W = W_0 + \frac{\alpha_{\text{lora}}}{r} B A, \quad A \in \mathbb{R}^{r \times d_{\text{in}}}, \, B \in \mathbb{R}^{d_{\text{out}} \times r}, \, r \in [8, 16, 32]$$
  Reduce los parámetros entrenables en $>90\%$ y previene el sobreajuste.
- **Congelamiento Selectivo:** Congelar la U-Net 1D temporal y descongelar únicamente la `ResNet-18` + Spatial Softmax para cerrar exclusivamente la brecha visual.

---

### 3. Opción 3: Residual Policy Learning (RPL) para Contacto y Agarre Milimétrico
Descompone la acción final en una macro-trayectoria de horizonte abierto y una micro-corrección reactiva de lazo cerrado:
$$\mathbf{a}_{\text{final}} = \pi_{\text{base}}(\mathbf{s}) + \pi_{\text{res}}(\mathbf{s})$$

- **ResiP (CoRL 2024 / MIT & Harvard - Ankile et al., arXiv:2407.16677):**
  - La Diffusion Policy permanece **$100\%$ congelada** ($\nabla_{\boldsymbol{\theta}} = 0$) actuando como planificador cinemático macro ($H=16$, $\Delta t = 50\text{ ms}$).
  - Una política residual liviana $\pi_{\text{res}}$ (entrenada por PPO on-policy o supervisada) emite correcciones paso a paso.
  - **Acotamiento Seguro por Tangente Hiperbólica:**
    $$\mathbf{a}_t = \mathbf{a}_{t, \text{diffusion}} + \delta_{\max} \tanh(\pi_{\text{res}}(\mathbf{s}_t))$$
    Donde $\delta_{\max}$ impone una cota física rígida (ej. $\pm 10\text{ mm}$ en traslación, $\pm 2^\circ$ en rotación), garantizando que el residuo no vulnere la cinemática ni colisione contra la estructura.
  - Eleva el éxito en tareas de ensamblaje y contacto crítico de $5\text{--}50\%$ a **$>95\%$**.
- **TRANSIC (CoRL 2024 / Stanford & UT Austin - Jiang et al., arXiv:2405.10315):**
  - El robot ejecuta la política de simulación en el mundo real. Ante titubeos o atascos mecánicos, el operador humano interviene en vivo mediante un gamepad.
  - Se registra directamente la discrepancia residual:
    $$\Delta \mathbf{a}_{\text{target}} = \mathbf{a}_{\text{humano}} - \mathbf{a}_{\text{sim}}$$
  - Un MLP residual compacto ($< 50\text{k}$ parámetros) aprende a predecir $\Delta \mathbf{a}$ en regresión MSE con solo **15–20 minutos de intervenciones humanas**.
- **SGFT (ICLR / CoRL 2025 - Yin et al., arXiv:2502.02515):**
  - Utiliza la función de valor aprendida en simulación ($V_{\text{sim}}$) como prior estructurado para moldear la función de recompensa real y guiar la exploración on-policy, evitando movimientos aleatorios destructivos en hardware físico.

---

### 4. Guía de Selección para Ingeniería y Despliegue en Campo

| Criterio de Selección | Usar Few-Shot Fine-Tuning (Co-FT / LoRA) | Usar Residual Policy Learning (ResiP / TRANSIC) |
| :--- | :--- | :--- |
| **Origen del Fallo** | **Visual / Perceptual** (luz solar, texturas, sombras). | **Mecánico / Contacto** (rigidez de ramas, deslizamiento de uña). |
| **Integridad de la Red Base** | Acepta modificación leve de pesos base. | **Requiere garantía absoluta de no alteración ($\nabla_{\boldsymbol{\theta}} = 0$).** |
| **Frecuencia de Corrección** | 20 Hz por lotes de horizonte ($H=16$). | **Lazo cerrado reactivo a 20–100 Hz paso a paso.** |
| **Muestras Reales Disponibles** | 20–50 episodios completos con teleoperador. | **15–20 minutos de intervenciones enfocadas solo en fallos.** |
| **Garantía de Seguridad** | Sujeta a distribución de datos de entrada. | **Garantizada matemáticamente por acotamiento $\pm \delta_{\max}$.** |

> [!TIP]
> **Estrategia Híbrida Óptima para Agro-Robótica:**
> Aplicar **LoRA en ResNet-18** con Co-Fine-Tuning (20% real / 80% sim) para adaptar la visión al sol desértico (Etapa 2), y superponer una **capa residual ResiP/TRANSIC acotada** ($\pm 10\text{ mm}$) condicionada por la pseudo-fuerza elástica ($\delta_{\text{elastic}} \ge 0.7\text{ mm}$) para garantizar el corte o sujeción del pedúnculo sin dañar el fruto (Etapa 3).

---

## 12. Criterios de Parada Asintótica, Frente de Pareto y Monitoreo de Curvas

### A. Cantidad Efectiva de Épocas ($E^* = 50\text{--}100$)
- En políticas de difusión sobre datasets de ~300 a 500 episodios, la red consolida su destreza visuo-motora completa entre la época 50 y la 100.
- **Régimen de Sobreajuste Motor (>200 épocas):** Aunque el loss continúe decayendo asintóticamente hacia $\sim 0.003$, la política degrada su sincronización de pinza y precisión espacial, colapsando la tasa de éxito físico ($0\%$).

### B. Piso Irreducible de Pérdida (Noise Floor)
- El loss asintótico en difusión DDIM se estabiliza naturalmente en la banda $[0.0034, 0.0054]$ MSE.
- Micro-rebotes estocásticos puntuales (ej. $0.0066$) reflejan el ruido intrínseco de los timesteps $k \sim \mathcal{U}(0, K-1)$ y mini-batches $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ y no deben confundirse con divergencia.

### C. Doble Eje X Obligatorio y Parametrización de Datasets
- Todo gráfico de pérdida temporal debe renderizar sincronizadamente los Pasos (eje inferior) y las Épocas (eje superior: $\text{epoch} = \text{step} / N_{\text{steps\_per\_epoch}}$).
- Prohibición estricta de nombres de dataset hardcodeados: las herramientas deben recibir `dataset_name` dinámicamente y reflejarlo en títulos y leyendas.

---

## 13. Entrenamiento con Demostraciones Reales a Mano (VIO → xArm5, Fase 22)

Referencia completa: `.agents/knowledge/17_real_vio_dataset_curation_and_relative_actions.md`.

### A. Configuración
- **Representación de acción `relative_ee` (UMI):** `--action_representation relative_ee`. En el piloto de 20 épocas
  (validación) dio ADE 12.6 mm frente a 38.9 mm con `absolute`, que no batió la línea base "quedarse quieto" (18.6 mm).
  `DiffusionPolicy` recompone la acción absoluta con el estado observado, así que `policy_node` y `ActionChunk` no cambian.
- **Validación por episodio:** siempre `--val_ratio 0.1` (split estratificado por episodio completo) y `--eval_every 10`.
- **Regularización y robustez:** EMA de pesos (activa por defecto), `--color_jitter` (en GPU), `--save_every 10`,
  `--resume` tras cualquier interrupción y `--max_rss_gb 12` como guardia de RAM.
- **Convención del cuaternión:** `--quaternion_hemisphere auto` hereda la del dataset (`home` para datos reales del
  xArm5). Un valor explícito que la contradiga detiene el entrenamiento.

### B. Selección de checkpoints
- Elegir por métricas de muestreo completo frente a la línea base "quedarse quieto": ADE/FDE, ADE ejecutado (los
  `n_action_steps` que se envían al robot), error de rotación, F1 de `done` y progreso. **Nunca por la pérdida de
  validación ni por los criterios de parada de §12:** en `train_real_v7x5v2_relative_ee_e300` (76 episodios) estos
  recomendaban la época ~8, mientras el comportamiento siguió mejorando hasta ~200 (ADE ejecutado 7.6 mm vs. 11.0 mm de
  la línea base). El rango $E^*$ de §12.A viene de datasets simulados de 300-500 episodios y no se transfiere.
- **Batir a "quedarse quieto" no basta: es una vara baja.** Exigir además:
  1. Batir a la línea base **"velocidad constante"** al final del horizonte. Extrapola la velocidad observada y no usa
     la imagen; train.py la reporta como `cv_ade_mm` / `cv_ade_exec_mm` / `cv_fde_mm` en `eval_metrics.csv`.
  2. Que el error **suba claramente con imágenes de otro episodio** (ablación visual de
     `tools/diagnose_policy_baselines.py`). Si no sube, la política ignora la visión.
  3. **Reportar el perfil de error por paso del horizonte.** En v7 (época 200) la política perdía con la velocidad
     constante en los 3 pasos ejecutados (3.6 vs 1.3 mm) y ganaba desde ~0.53 s (FDE 18.5 vs 21.3 mm). Con imágenes
     cruzadas, FDE 29.2 mm.

### C. Recursos de este equipo (31 GB RAM, RTX 4060 8 GB)
- Un entrenamiento pesado a la vez; dos como máximo con `--num_workers 6 --prefetch_factor 2`. Tres simultáneos
  provocaron un OOM global que cerró la sesión gráfica del usuario.
- VRAM < 7.8 GB: batch 64 en bf16 tuvo un pico asignado de 2.0 GB (`torch.cuda.max_memory_allocated`); el cuello de
  botella de este equipo es la RAM del host, no la GPU.

### D. Antes de desplegar
1. `tools/xarm5/replay_policy_offline.py`: reproduce la ruta de inferencia de la Jetson sobre los episodios de
   validación y calibra umbral y paciencia del auto-stop (`neural_auto_stop_threshold`, `neural_auto_stop_patience_steps`).
2. `tools/xarm5/check_policy_closed_loop_sim.py`: cadena ROS 2 completa con el puente simulado (dirección del
   movimiento, parada automática y rechazos del puente).
3. Copiar `model.safetensors` + `config.json` a `deploy/jetson/model/`, reconstruir la imagen de la Jetson y probar en
   dry-run antes de armar el brazo.
