# Plan: la herramienta a otras alturas, el seguimiento y la profundidad (5a)

**Decisiones del usuario (2026-12-03):**

- datos nuevos con Free-Drive, sumados a v8;
- el estado de entrada (sugerencia 4: sin estado y dropout de z);
- profundidad con **5a**: supervisión geométrica solo en entrenamiento, tipo LEAP;
- **5b** (la nube como entrada) queda de respaldo, si 5a no funciona o no mejora lo que hay.

**Estado:** plan completo. F0 en curso desde el 2026-12-03 (ver «Notas de F0» al final). El modelo desplegado (v8, época 125, en adelante «e125»)
no cambia hasta que un candidato cumpla el criterio de adopción (sección 11).

Índice: 1 problema · 2 requisitos · 3 evidencia · 4 arquitectura · 5 datos de Free-Drive · 6 dataset combinado y
objetivos · 7 el estado · 8 diseño de 5a · 9 respaldo 5b · 10 entrenamientos · 11 evaluación y adopción ·
12 reactividad · 13 robot · 14 software (F0) · 15 fases y puertas · 16 riesgos · 17 fuera del alcance · 18 fuentes.

## 1. Problema y diagnóstico

- **Lo observado en el robot:**
  - e125 se posiciona, gira y sigue la herramienta sobre la mesa, con la mesa a la altura de las demos;
  - con la herramienta a otra altura, sostenida en la mano y con otro fondo, baja más de lo debido o no se alinea.
- **El atajo:** en las 230 demos de `demonstrations_real_v8_xarm5_2026-11-27.zarr` (z relativa a HOME3):
  - la z del estado termina en −0,415 m (p5–p95: −0,445 a −0,385);
  - la bajada es de 0,41 m (0,34 a 0,49).

  La z sola decide cuándo parar.
- **Mecanismo (anclaje propioceptivo, Malili 2026):** la política pesa la imagen por α = V / (V + s²). Con la
  herramienta siempre a la misma altura, el error del anclaje V es ≈ 0, y la imagen casi no cuenta para la altura.
  Es un resultado en simulación: sirve como explicación, no como prueba.
- **La alineación:** las demos tienen siempre la misma mesa, el mismo mantel y los ArUco. Los rasgos pueden anclarse a
  la mesa en vez de a la herramienta.

## 2. Requisitos

- **End-to-end:** nada de rasgos calculados a mano ni guardias heurísticas como solución. La profundidad entra con
  representaciones aprendidas.
- **Altura no anotada con exactitud** (herramienta en la mano): se estima desde los encoders (5.3).
- **Más reactivo:** que corrija si la herramienta se mueve. Modo seguimiento con `enable_neural_auto_stop: false`, o
  con paciencia (`neural_auto_stop_patience_steps`).
- **Reglas del repo que aplican:**
  - un entrenamiento pesado a la vez;
  - crudos y datasets funcionales intocables;
  - derivados de nombre fijo, con copia congelada para entrenar;
  - parámetros en YAML o en la línea de comandos, nunca en el código;
  - cada movimiento del brazo, con un pedido explícito.

## 3. Evidencia

| Trabajo | Resultado | Uso aquí |
|---|---|---|
| State-free Policy (Zhao et al. 2025) | Con acciones relativas y cámara en la muñeca, quitar el estado lleva Diffusion Policy de 0 a 0,867 en altura y de 0 a 0,533 en horizontal, sin pérdida en el dominio de entrenamiento. Con estado: ruido de ±5 cm en z da 0,633, y datos a 10 alturas dan 0,117 fuera del rango. Subir el objeto respecto de la mesa: 0,867. | R1. Limitación que reconocen: sin estado, la política es más sensible al fondo. |
| Adapt Your Body (Kuang et al. 2025) | El dropout del estado queda entre «con» y «sin». Con estado, la pérdida de validación es MENOR (el atajo la baja). | R2. La pérdida no sirve para elegir. |
| LEAP (Fang et al. 2026) | Un decodificador reconstruye la nube desde los rasgos RGB, sin el estado, solo en entrenamiento. Diffusion Policy en el robot real: 16,7 % → 68,3 % (DP3: 65 %). Ablación (DP): completo 76,6; reconstruir profundidad 71,0; estado en el decodificador 58,2. λ = 0,5 (0,4: 74,6; 0,6: 73,4). Objetivos de 1024 puntos, Chamfer, calentamiento de 10 épocas. | 5a. |
| iDP3 (Ze et al. 2024), Rasool et al. 2026 | La nube en el marco de la cámara generaliza. Los huecos al desplegar dañan la profundidad como entrada. | 5b y su riesgo. |
| Real-Time Chunking (Black et al. 2025) | Rellena el trozo siguiente congelando lo que ya se ejecuta; solo cambia la inferencia. | Reactividad, si k no alcanza. |

## 4. Arquitectura objetivo

```
ENTRENAMIENTO
  2 cuadros RGB --recorte 224 (mismo para el lote)--> ResNet-18 GN --> SpatialSoftmax 32 --> Z (64 D por cuadro)
       Z (2×64 = 128 D) -------------------------------------------> U-Net 1D --> 16×9 acciones relative_ee (difusión)
       Z de cada cuadro --> [5a] decodificador (solo entrenamiento) --> nube del cuadro en el marco de la cámara
                                                                        (Chamfer contra el objetivo de la profundidad)
DESPLIEGUE (Jetson): igual que hoy, sin el decodificador y sin el estado en la condición (R1).
  El estado sigue entrando a policy_node para componer relative_ee -> absoluta. Puente, ActionChunk y nodo: sin cambios.
```

## 5. Datos nuevos con Free-Drive

### 5.1 Tipos y cantidades

Unas 200 demos para entrenamiento y validación, más ~40 de prueba en una sesión aparte (11.1).

| Tipo | Escena | Inicio | Cantidad | Para qué |
|---|---|---|---|---|
| A, mesa | Herramienta sobre la mesa, como en v8 | HOME3 | ~40 | Puente con v8. Evita que la fuente (DROID frente a encoders) quede atada a la altura. |
| B, plataforma | Cajas o soportes rígidos de alturas aproximadas (~5, 10, 15, 20, 25 cm) | HOME3 | ~50 | Alturas estables. |
| C, en la mano | Herramienta sostenida: baja (~5–12 cm), media (~12–20) o alta (~20–30), sobre distintas celdas; la mano en la vista | HOME3 | ~60 | El caso que falla; fondo cambiante. |
| D1, reaproximación | La herramienta se mueve después de llegar (mesa, plataforma o mano) | Pose final del episodio anterior | ~35 | Seguimiento y reactividad. |
| D2, corrección | La herramienta se mueve durante la aproximación | HOME3 | ~15 | Corregir el rumbo. |

### 5.2 Protocolo de grabación

1. **Orientaciones y celdas:** las hojas como en v8 (celdas × orientaciones). El programa solo propone combinaciones
   de celda y altura que el puente alcanza: la altura máxima baja con el radio (0,75 m cerca de la base, 0,37 m a
   0,65 m).
2. **Fondo variado entre sesiones:** mantel puesto y quitado, con y sin ArUco (Free-Drive no los necesita) y objetos
   ajenos.
3. **Manos:**
   - una mano guía el brazo tomándolo del antebrazo, lejos de la cámara;
   - en C y D, la otra sostiene la herramienta, que debe verse desde el inicio.
4. **Episodios D1:** mover la herramienta ANTES de iniciar. Si el episodio empezara con la herramienta centrada, esos
   cuadros llevarían done = 0 en la misma situación que en A, B y C lleva done = 1. Después, guiar hasta la nueva
   llegada y quedarse quieto: el guardado automático por quietud no cambia.
5. **Episodios D2:** mover la herramienta en la mitad del recorrido y corregir.
6. **Profundidad:** siempre (`record_depth: true`, ya por defecto). El derivado se arma con `FD_WITH_DEPTH=1`.
7. **Cada sesión:** `fd_session.sh pull` → armado → verificador LISTO → hojas de contacto por tipo → balance por
   tipo, ajustando el programa si hace falta.

### 5.3 Altura estimada, sin anotarla a mano

- **Cálculo:** `tool_height_est_m` = z final del TCP (encoders) − mediana de la z final de los episodios A de la
  misma tanda.
- **Error esperado:** ±2–3 cm (la altura humana de parada tiene un IQR de 2,2 cm en v8).
- **En v8:** 0 por definición (`height_source: v8_table`).
- **Uso:** solo para estratificar la validación y las métricas. Clases: mesa (< 4 cm), baja (4–12), media (12–20),
  alta (> 20).
- **Nunca es una entrada del modelo.**

### 5.4 Piloto (F1), además de P0–P9 del manual de Free-Drive

- comparar la vista de HOME3 de Free-Drive con la del primer cuadro de v8, por posibles diferencias de dominio entre
  la cámara en la brida y en la mano;
- comprobar que la mano que guía no entra en la vista;
- grabar 1 demo de cada tipo hasta el dataset, con el control de calidad de sus objetivos (6.3);
- medir los huecos en la herramienta con la cámara en la brida.

## 6. Dataset combinado y objetivos geométricos

### 6.1 Nombres (niveles de AGENTS §2.3)

| Nivel | Dataset |
|---|---|
| Crudo | `datasets/raw_freedrive/demonstrations_freedrive_v1/` (nombre por defecto de `fd_session.sh`), que solo crece |
| Derivado de Free-Drive | `datasets/demonstrations_freedrive_v1_xarm5.zarr`, con profundidad |
| Combinado (derivado) | `datasets/demonstrations_real_v8_fd_xarm5.zarr` = la copia congelada `demonstrations_real_v8_xarm5_2026-11-27.zarr` (de solo lectura; la misma con la que se entrenó e125, para comparar) + el derivado de Free-Drive + objetivos geométricos por cuadro + atributos |
| Para entrenar | copia congelada `..._<fecha>.zarr` (`freeze_training_set.sh`) |

**Atributos por episodio:** `source_dataset`, `source_episode`, `pose_source` (`droid_rgbd` o `xarm5_encoders`),
`episode_kind`, `start_kind`, `tool_height_est_m` y `height_source`.

### 6.2 Objetivos de 5a, precalculados por cuadro

Precalcularlos ahorra el muestreo por puntos más lejanos (FPS) en cada paso.

1. **Profundidad alineada al color, a 256 × 256 (`INTER_NEAREST`):**
   - en v8, desde la caché de DROID (640 × 480, `aligned_depth_to_color`), emparejada por `image_stamp` y
     `raw_episode` (95 429 de 95 429 cuadros, conocimiento 22);
   - en Free-Drive, desde el npz.

   Intrínsecos escalados a 256 (fx·256/640, fy·256/480).
2. **Retroproyección:** solo los píxeles válidos, sin rellenar los huecos, al marco óptico de la cámara.
3. **Volumen de trabajo:**
   - los puntos van a `link_base` con la pose de la cámara (TCP del estado + HOME3 + extrínseca medida de
     `xarm5_dataset_alignment.yaml`);
   - se recortan a una caja con x, y del área de la mesa y z desde la mesa − 2 cm hasta + 45 cm (YAML nuevo, con la
     altura de la mesa de `table_markers.yaml`);
   - además, rango de cámara de 0,12 a 1,0 m.

   Así quedan fuera el piso, la base Husky, la Kinect y las paredes. Los puntos que quedan se guardan en el marco de
   la CÁMARA, que es el que corresponde a una política egocéntrica. La pose solo se usa aquí, para armar el objetivo
   offline.
4. **Objetivo completo:** FPS a 1024 puntos, más su coordenada de píxel (u, v) en la imagen de 256 y una máscara de
   validez si faltan puntos.
5. **Objetivo de primer plano:**
   - plano dominante por RANSAC en el marco de la cámara: la mesa o la tapa de la plataforma;
   - puntos a más de ~6 mm del plano hacia la cámara (≥ 3σ del ruido medido a 82 cm; se fija en el control de
     calidad del piloto): herramienta, mano y plataforma;
   - FPS a 512, con (u, v) y validez;
   - si quedan menos de 64 puntos, ese término no cuenta en el cuadro.

   Es la versión de una sola cámara de la supervisión «local» de LEAP: sin ella, la mesa domina la pérdida (su
   ecuación 8).
6. **Espacio:** ~13,5 KB por cuadro × ~178 mil cuadros ≈ 2,4 GB.

### 6.3 Verificación y control de calidad

- `verify_training_dataset.py` contra `v7_xarm5_v2`, aceptando los dos `pose_source`;
- puntos válidos por cuadro y por tipo (p5, mediana, p90);
- fracción de cuadros con primer plano utilizable;
- superposición de los puntos sobre la imagen en cuadros al azar de cada tipo (figura);
- verificar que el recorte (u, v) coincide con la imagen.

## 7. El estado (sugerencia 4)

| Modo | Condición global | Detalle |
|---|---|---|
| R0, estado completo | 2×64 + 2×8 = 144 D | Como hoy. |
| R1, sin estado | 2×64 = 128 D | La red no ve el estado. |
| R2, dropout de z | 2×64 + 2×9 = 146 D | En entrenamiento, con p = 0,5 por muestra, la z de los 2 cuadros se pone en 0 (normalizada) y un indicador de presencia en 0. Se evalúa con la z (indicador en 1) y enmascarada (indicador en 0). |
| R1b, egocéntrico (solo si R1 se sacude) | 128 D + desplazamiento entre los 2 cuadros en el marco del efector + orientación | Propiocepción relativa, como UMI. |

- **Una sola función** arma la condición. Hoy la concatenación está repetida en `generate_actions` (~483),
  `compute_loss` (~527), la captura del CUDA Graph (~393) y `dppo_adapter._build_global_cond`, y `global_cond_dim` se
  calcula en ~314–317.
- **Configuración:** `state_conditioning` (`full` por defecto) se guarda en `config.json`. Un checkpoint sin el campo
  carga como `full`: e125 y v7 dan exactamente la misma salida.
- **El estado crudo se sigue usando** para `actions_to_absolute` y para el hemisferio del cuaternión.
- **Aumentos:** sin aumentos de escala; el recorte aleatorio (224 de 256) solo traslada.

## 8. Diseño de 5a (supervisión geométrica solo en entrenamiento)

1. **Entrada del decodificador:** la Z de cada cuadro (64 D, salida del codificador, la misma que usa la U-Net). Es el
   principio de LEAP: supervisar la representación que usa la política. Nunca el estado: con el estado, LEAP cae de
   76,6 a 58,2. En R1, la red no tiene estado.
2. **Decodificador:**
   - MLP 64 → 512 → 512 → 1024 × 3 (completo) y una cabeza 512 → 512 × 3 (primer plano);
   - ~2,7 M de parámetros;
   - solo entrenamiento: `select_action` y el CUDA Graph no lo ejecutan, y el paquete de despliegue puede quitarlo.
3. **Recorte alineado:** el codificador pasa a muestrear el recorte de forma explícita, el mismo para todo el lote
   como hoy, y devuelve el desplazamiento. Los puntos cuyo (u, v) queda fuera del recorte se enmascaran. En
   evaluación, recorte central.
4. **Pérdida:**
   - Chamfer bidireccional con máscaras, en coordenadas normalizadas (media y desviación por eje del conjunto de
     entrenamiento);
   - L = L_difusión + w(paso) · (0,5 · L_completo + 0,5 · L_primer_plano);
   - w sube linealmente durante ~12 mil pasos (~5 épocas del combinado);
   - se registran las dos pérdidas en mm.
5. **Escala de λ:** antes de la corrida larga, una prueba de humo de ~2 mil pasos mide la razón entre las normas del
   gradiente de las dos pérdidas en el codificador. Si una domina más de 10 veces, se ajusta λ y se anota. LEAP ve
   poca sensibilidad entre 0,4 y 0,6.
6. **Memoria:** 128 nubes × 1024² distancias ≈ 0,5 GB en fp32, más el primer plano. Si no cabe en los 8 GB: 512
   puntos o solo el cuadro actual (decisión en F0, midiendo).
7. **Diagnósticos propios de 5a:**
   - Chamfer de validación en mm: se reporta, pero no decide (LEAP: un error bajo no garantiza geometría útil);
   - **sonda congelada:** un MLP pequeño sobre la Z congelada predice la distancia de la cámara al primer plano (de
     la profundidad), en validación, comparando R1 con R1 + 5a (como la Fig. 2b de LEAP).
     - Si la sonda no mejora, 5a no logró meter geometría en Z, y el cuello de 64 D es el sospechoso: se consulta
       al usuario si probar más puntos clave antes de pasar a 5b.
     - Si la sonda mejora pero la conducta no, se pasa a 5b.
8. **Por qué es end-to-end:** al inferir, el modelo va de la imagen a las acciones. La profundidad solo moldea el
   entrenamiento del codificador, así que el modelo aprende a percibir la profundidad desde el RGB. Los huecos solo
   restan supervisión, y en la Jetson no cambia nada.

## 9. Respaldo 5b (profundidad como entrada)

- **Cuándo:** R1 + 5a no cumple la puerta frente a R1 (11.4), o en el robot no supera a R1.
- **Entrada:** clave propia `observation.points`. Nube en el marco de la cámara desde la profundidad alineada (256 px).
  - **Recorte:** rango de 0,12 a 1,0 m. Sin la pose: la entrada sigue siendo egocéntrica.
  - **Submuestreo:** 1024 puntos por vóxel y luego al azar. FPS solo si la Jetson lo permite.
- **Codificador:** tipo DP3, por cuadro: MLP de 3 capas con LayerNorm y max-pool → 64 D, concatenado al RGB
  (2×64 + 2×64 = 256 D).
- **Robustez:** dropout por modalidad (p = 0,3) y huecos aleatorios como aumento (bloques de 8 × 8, según Rasool et
  al.).
- **Despliegue:**
  - `policy_node` se suscribe a `/camera/camera/aligned_depth_to_color/image_raw`, que ya publica la cámara de la
    Jetson, y la empareja por sello;
  - búfer fijo en el CUDA Graph;
  - latencia con `benchmark_jetson.py`, con un presupuesto de ~100 ms por inferencia.
- **Corrida T5:** R1 + 5b, con la misma receta.

## 10. Entrenamientos

**Receta común:**
- copia congelada del combinado; `--action_representation relative_ee`, EMA, `--color_jitter`;
- `--batch_size 64 --num_workers 6 --prefetch_factor 2 --max_rss_gb 12`;
- 150 épocas, checkpoint y evaluación cada 5;
- validación explícita (11.1);
- `tools/train_with_monitor.sh`, una corrida a la vez.

**Costo:** v8 tomó ~240 s por época con 1327 pasos (5,5 pasos/s). El combinado tiene ~2500 pasos por época (~450 s),
así que 150 épocas son ~19 h. Con 5a, +15–25 %.

| Orden | Corrida | Pregunta |
|---|---|---|
| T1 | R1 | ¿Quitar el estado arregla la altura? Es la base de 5a. |
| T2 | R1 + 5a | ¿La geometría aprendida mejora la parada y la robustez al fondo? (puerta de 5a) |
| T3 | R2 | Dropout de z: con la z y sin ella. |
| T4 | R0 | ¿Cuánto arreglan los datos solos? (para el paper) |
| T5 | R1 + 5b | Solo si 5a no pasa la puerta. |
| **T6** | **R2 + 5b** (dropout de z + nube como entrada) | El candidato «completo», pedido por el usuario el 2026-12-06. Diseño en `docs/plans/diseno_5b_nube_entrada.md`. |
| T7 (opcional) | R0 + 5a | El montaje original de LEAP, para el paper. |

**Orden vigente (usuario, 2026-12-06):**
1. **T1** (R1, entrenándose desde el 2026-12-06 00:28);
2. **T3** (R2);
3. **T6** (R2 + 5b), con 5b implementado mientras T1 y T3 entrenan.

T2 (R1 + 5a) queda como alternativa, y antes exige ampliar la caja del lote `_geom` (diseño 5b §8). T6 se compara con T1
y T3 para separar el aporte de la profundidad del del dropout de z.

**Opciones a decidir tras T1:**
- pesos de muestreo por tipo, si B y C quedan atrás (el combinado tiene ~63 % de cuadros a la altura de la mesa);
- R1b, si R1 se sacude.

## 11. Evaluación offline y criterio de adopción (fijado antes de entrenar)

### 11.1 Conjuntos

- **Validación de v8:** las MISMAS 23 demos de e125 (`episode_7, 17, …, 227`, semilla 42), ubicadas en el combinado
  por `source_episode`. e125 nunca las vio, así que se comparan directo.
- **Validación de Free-Drive:** 15 % estratificado por tipo (~30 demos).
- **Prueba aparte (recomendada):** ~40 demos de Free-Drive grabadas en otra sesión, con fondo y alturas no vistos. Se
  usan una sola vez, al final, para la comparación definitiva.

### 11.2 Métricas, por tipo y por clase de altura

Con IC bootstrap por demo:
- **Ruta de la Jetson** (`replay_policy_offline`, auto-stop 0,60 × 5): error de parada (mediana y p90) y paradas
  tardías, ausentes o prematuras. Un modelo que usa el atajo de la z para tarde o no para en B y C.
- **Done:** F1 por ventana.
- **Dirección desde el reposo:** clave en D.
- **ADE y FDE** contra la velocidad constante.
- **Sacudida (jerk)** del comando.
- **En 5a:** la sonda (8.7) y el Chamfer.

**La época** se elige por conducta, como en v8, nunca por la pérdida.

### 11.3 Criterio para reemplazar a e125

1. **No inferioridad** en la validación de v8 y en A: error de parada mediano ≤ e125 + 5 mm y F1 del done ≥ e125 −
   0,05.
2. **Superioridad** en B, C y D: error de parada o F1 mejor, con IC que no se solapan.
3. **Robot** (sección 13).

### 11.4 Puerta de 5a

R1 + 5a frente a R1, con el punto 2 en B, C y D, sin fallar el punto 1, y confirmado en el robot. Si no pasa, sigue
5b (con la lectura de la sonda, 8.7).

## 12. Reactividad y seguimiento

- **Hoy en la Jetson:**
  - `n_action_steps: 3` y ensamble temporal con `temporal_ensemble_k: 0.0`: cada paso promedia por igual ~5 trozos
    (cada uno cubre 15 pasos);
  - la predicción nueva pesa 1/5;
  - un cambio de la herramienta tarda ~0,75 s en reflejarse por completo, más la inferencia (58–69 ms) y el
    suavizador de 1,5 Hz (~0,1 s): ~0,9 s en total.
- **Cómo pesa el ensamble:** peso = exp(−k·edad). Con k > 0 manda la predicción nueva; con k = 0,2 pesa ~48 %.
- **Plan:**
  1. Barrido offline sobre los episodios D: k ∈ {0; 0,1; 0,2; 0,5} y el ensamble apagado. Se mide la latencia de
     arranque (hasta que el comando apunta a la dirección de la demo) y la sacudida.
  2. Elegir k en el frente entre reactividad y suavidad.
  3. Lazo cerrado simulado, sin rechazos.
  4. Robot.
- **Si no alcanza:** real-time chunking, solo en la inferencia y con su costo medido en la Jetson.
- **Modo seguimiento:** `enable_neural_auto_stop: false`. El done queda como telemetría («llegué»). Que el brazo quede
  quieto sobre la herramienta y la siga si se mueve lo enseñan el reposo final de A, B y C y los episodios D.

## 13. Ensayos en el robot

Cada movimiento, con un pedido explícito (skill `xarm5-real-robot-trials`), y el usuario en la parada de emergencia.

1. **Antes:**
   - latencia del candidato en la Jetson;
   - ensayo en seco;
   - piso del vigilante (brida a z ≥ 0,15 m).
2. **Orden de las condiciones:**
   1. mesa (c5 0°, c8 +90°, c2 ±90°, como el 2026-11-30, más laterales);
   2. plataformas (2 alturas);
   3. en la mano (2 clases);
   4. seguimiento (auto-stop apagado; mover la herramienta tras llegar).
3. **Diseño:**
   - 8–10 intentos por condición y modelo (el candidato frente a e125), pareados y en orden alternado;
   - tasa con IC de Wilson;
   - altura de parada respecto de la herramienta y latencia de reacción en el seguimiento, desde los registros.
4. **Seguridad con la herramienta en la mano:**
   - el piso no protege la mano;
   - 5 cm/s, la detección de colisión del controlador activa;
   - la mano solo después de que las plataformas pasen.

## 14. Software a escribir en F0 (sin robot)

El `programador` implementa, el agente principal revisa el diff y las pruebas, y no hay commit sin pedido.

**Modelo (`visuomotor_core`, sin ROS):**
- `config.py`:
  - `state_conditioning`, `state_dropout_dims` y `state_dropout_p`;
  - `aux_geometry`: activado, puntos completos y de primer plano, λ, calentamiento y estadísticas de normalización;
  - valores por defecto: los de hoy.
- `diffusion_policy.py`:
  - la función única de la condición y `global_cond_dim`;
  - un recorte explícito que devuelve el desplazamiento;
  - el decodificador y el Chamfer con máscaras, solo en `compute_loss`;
  - `select_action` y el CUDA Graph, sin la rama nueva.
- `dppo_adapter.py`: usa la misma función de condición.
- `dataset/zarr_dataset.py`: claves auxiliares por cuadro de observación (`aux.*`) y pesos por tipo opcionales.
- `train.py`:
  - opciones nuevas: `--state_conditioning` y `--aux_geometry`, más `--val_episodes_file`;
  - registro en `training_meta.json`;
  - pérdidas geométricas y razón de gradientes en el log.

**Datos:**
- `tools/xarm5/build_geometry_targets.py` (nuevo): objetivos de 6.2 con su YAML de volumen de trabajo y la figura de
  control.
- `tools/xarm5/make_combined_training_set.sh` (nuevo):
  - armado: congelado de v8 + derivado de Free-Drive, con `merge_zarr_batches.py` (copia los atributos);
  - objetivos y verificación;
  - reemplaza el combinado solo si pasa.
- `verify_training_dataset.py`: varios `pose_source` y chequeo de objetivos.

**Free-Drive:**
- `make_freedrive_schedule.py` v2: tipo, clase de altura y factibilidad de celda y altura con el modelo de alcance del
  puente. Hoy ya tiene `--platforms-cm`.
- Recolector y `freedrive_logic.py`:
  - el tipo sale del programa;
  - D1 sin HOME3 (hoy `require_home3_start: true`);
  - `start_kind` en el JSON.
- `build_freedrive_dataset.py`: `episode_kind`, `start_kind`, `tool_height_est_m` y profundidad.
- Manual: el protocolo de 5.2.

**Evaluación:**
- `evaluation.py`, `replay_policy_offline.py`, `analyze_policy_results.py` y `diagnose_policy_baselines.py`:
  - desglose por atributo;
  - opción para enmascarar la z al inferir (R2);
  - latencia de arranque, sacudida y barrido de `temporal_ensemble_k`.
- `tools/xarm5/probe_geometry_features.py` (nuevo): la sonda de 8.7.

**Pruebas:**
- e125 da la misma salida que hoy;
- el CUDA Graph da lo mismo que sin grafo;
- las formas de cada modo;
- el dropout actúa solo en entrenamiento;
- Chamfer con máscaras en casos sintéticos;
- recorte y (u, v) alineados;
- un paso de entrenamiento finito por modo;
- VRAM y pasos/s medidos;
- la suite de Free-Drive (pytest y la cadena simulada) con los tipos nuevos.

## 15. Fases, puertas y calendario

| Fase | Qué | Puerta para seguir | Robot | Duración aprox. |
|---|---|---|---|---|
| F0 | Software de la sección 14 | Pruebas en verde, e125 idéntico, humo de cada modo, VRAM | No | 3–5 días |
| F1 | Commit (a pedido), Jetson, piloto P0–P9 y 5.4 | Piloto LISTO; objetivos con control de calidad | Sí | 1 sesión |
| F2 | ~200 demos A, B, C y D, más ~40 de prueba | Verificador LISTO por sesión; balance por tipo | Sí (manual) | 2–3 sesiones |
| F3 | Combinado, objetivos y copia congelada | Verificación y control de calidad (6.3) | No | ½ día |
| F4 | T1 y T2; luego T3 y T4 | Puerta de 5a tras T2 (11.4) | No | ~4–5 días de GPU |
| F5 | Evaluación offline, prueba aparte y barrido de k | Candidato con 11.3 (1) y (2) | No | 1–2 días |
| F6 | Ensayos en el robot | 11.3 (3): adopción | Sí, con pedido por acción | 1–2 sesiones |
| F7 | Documentación: conocimiento 23, AGENTS §6.27, ADR §15, figuras para el paper | — | No | 1 día |

5b (T5) entra entre F4 y F6 solo si 5a no pasa la puerta.

## 16. Riesgos

| Riesgo | Mitigación |
|---|---|
| Sin estado, la política es más sensible al fondo | Fondos variados en Free-Drive; 5a ancla la geometría; ablación de imagen por tipo |
| Diferencia entre las imágenes de la cámara en la mano (v8) y en la brida | Comparación de HOME3 en el piloto; tipo A como puente |
| Desequilibrio (~63 % de cuadros a la altura de la mesa) | Pesos por tipo tras T1 |
| R1 se sacude sin la velocidad del estado | R1b egocéntrico |
| Cuello de 64 D insuficiente para 5a | Lo detecta la sonda; se consulta antes de 5b |
| Memoria o tiempo del Chamfer | 512 puntos o solo el cuadro actual |
| Escala de λ frente a la pérdida de difusión | Coordenadas normalizadas y razón de gradientes |
| Etiqueta del done en D1 | Mover la herramienta antes de iniciar |
| Combinaciones de celda y altura inalcanzables | Factibilidad en el programa v2 |
| Pocas demos por tipo en validación | Prueba aparte y robot |
| Mano del usuario en los ensayos | 5 cm/s, colisión del controlador, plataformas primero, parada de emergencia |

## 17. Fuera del alcance

- rasgos calculados a mano (la 5 escalar);
- guardias heurísticas como solución;
- RGB-D de 4 canales;
- cambiar e125 antes de la adopción;
- tocar los crudos o los datasets funcionales.

## 18. Fuentes

- Zhao et al. 2025, *Do You Need Proprioceptive States in Visuomotor Policies?* https://arxiv.org/abs/2509.18644
- Kuang et al. 2025, *Adapt Your Body.* https://arxiv.org/abs/2506.23944
- Malili 2026, *Imitation Policies Learn a Proprioceptive Anchor.* https://arxiv.org/abs/2611.17658
- Fang et al. 2026, *LEAP.* https://arxiv.org/abs/2610.07015 (leído completo, con el apéndice de implementación)
- Long et al. 2026, *Register-Routed Delayed Fusion.* https://arxiv.org/abs/2610.02813
- Black et al. 2025, *Real-Time Execution of Action Chunking Flow Policies.* https://arxiv.org/abs/2506.07339
- Chi et al. 2024, *Universal Manipulation Interface.* https://arxiv.org/abs/2402.10329
- DP3, iDP3, Rasool et al. y otros sobre la profundidad: `.agents/knowledge/22_depth_input_evaluation.md` §9.

## Notas de F0 (2026-12-03/05)

- **R0 ya tenía dropout del estado:** e125 se entrenó con `proprio_dropout 0.15`, que pone en 0 todo el estado crudo, sin
  indicador. R0 («como hoy») lo incluye, y R2 es R0 más el dropout de la z (p = 0,5, con indicador).
- **Objetivos de 5a para v8:** van en un zarr aparte (sidecar), `datasets/demonstrations_real_v8_xarm5_2026-11-27_geom.zarr`,
  alineado 1:1 con la copia congelada, sin copiar las imágenes.
  - 1024 puntos completos y 512 de primer plano, en orden FPS greedy: los primeros K son un FPS de K.
  - Umbral del primer plano dependiente de z, con filtro de puntos aislados.
  - Pose de la cámara real (antes de proyectar a `arm_plane`), reconstruida con las funciones del conversor.
  - La verificación física falló solo por un sesgo de altura de +22 mm de las poses de v8, aceptado por el usuario el
    2026-12-05 (conocimiento 19 §10).
- **Mezcla de fuentes en R0 y R2:** la z absoluta de v8 está ~2 cm alta respecto de Free-Drive. Evaluar R0 y R2 por fuente.
- **Variación de la pose de inicio (usuario, 2026-12-05):** que los tipos A, B y C empiecen CERCA de HOME3, no exactamente en
  HOME3, para no atar el modelo a un punto de partida. Revisar la tolerancia de inicio del recolector (`require_home3_start`)
  y registrar la pose real de inicio.
- **Barrido de reactividad offline de e125** (2026-12-05, `experiments/reactivity_sweep/e125_v8val/`):
  - Condiciones: 23 demos de validación × 3 semillas, en lazo abierto con teacher forcing. Las 3 comprobaciones de
    exactitud pasan; con k = 0 y n = 3 reproduce el replay de e125.
  - **Hoy (n = 3, k = 0):** t90 de 0,6 s, jerk suavizado 10,7 y retraso de intención p95 de 15,7 mm.
  - **Con n = 3:** k = 0,2 da t90 de 0,45 s, jerk +4 % y retraso de 7,7 mm; k = 0,3 da 0,3 s, +7 % y 5,2 mm.
  - **n = 2 domina a lo de hoy:** k = 0,2 da t90 de 0,4 s y jerk 7,5; k = 0,3 da 0,3 s y 8,8. Son más rápidos Y más suaves
    que n = 3 con k = 0, porque se promedian más trozos.
  - **Condición de n = 2:** una inferencia cada 100 ms en la Jetson, que hoy tarda 58–69 ms con 5 pasos DDIM y el CUDA
    Graph. Hay que medir que el nodo sostenga 20 Hz.
  - **Pendiente antes de cambiar el YAML de la Jetson:**
    1. latencia con n = 2;
    2. lazo cerrado simulado (`check_policy_closed_loop_sim.py`) con los candidatos;
    3. ensayo en el robot con la herramienta moviéndose (episodios D).
- **F0 del modelo (2026-12-05):**
  - **Modos del estado:** `--state_conditioning full|none|dropout`, con una sola función `build_global_cond`.
  - **5a:** recorte explícito alineado, `AuxGeometryDecoder` (2,7 M de parámetros, solo para entrenar) y Chamfer con máscaras por trozos con checkpoint.
  - **Opciones nuevas de `train.py`:** `--aux_geometry_root`, `--val_episodes_file` y `--aux_grad_ratio_every`.
  - **Regresión:** e125 y v7 dan EXACTAMENTE lo mismo (diferencia 0,0 en generate, CUDA Graph, ensamble, pérdida y condición).
  - **pytest:** 326 passed.
  - **Humo con 300 pasos** (8 GB):

    | Configuración | pasos/s | VRAM |
    |---|---|---|
    | R0, R1 y R2 | 6,7 | 2,0 GB |
    | R1 + 5a, 1024/512 | 5,4 (−20 %) | 2,6 GB |
    | R1 + 5a, solo el cuadro actual | 5,9 | 2,6 GB |
    | R1 + 5a, 512/256 | 6,2 | 2,1 GB |

  - **Razón de gradientes en el codificador**, ‖∇L_dif‖ / ‖∇(aux)‖ con λ = 0,5 + 0,5, en los últimos 1000 de 2000 pasos: mediana 0,13 (IQR 0,10–0,24). La pérdida auxiliar domina ~8 veces (4–10). Está bajo el umbral de 10 de la sección 8.5 pero en el borde. **Decidir antes de T2** si bajar λ a ~0,1–0,2; Chamfer al final: 14,5 mm completo y 22 mm primer plano.
  - Humo en `visuomotor_core/outputs/smoke_f0/`.
