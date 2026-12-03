# 22. La profundidad como entrada de la política: evaluación con cámara en la muñeca (2026-12-03)

Registro para decidir y para el paper. **Estado: evaluación hecha (literatura, datos v8 medidos e impacto en el código
con CBM). No hay nada implementado ni entrenado.** La recomendación (§7) es un plan de ablación offline. No se cambia el
modelo desplegado.

## 1. Pregunta y condiciones del caso

¿Conviene sumar la profundidad de la D435i a la política y, si conviene, de qué forma? Condiciones que mandan:

- **Una sola cámara, en la muñeca**, que se mueve con el TCP. El fondo cambia en cada cuadro: mesa, mantel, ArUco y, en
  HOME3, el frente amarillo de la base Husky y la Kinect (~18 % de la imagen).
- La tarea es acercarse y detenerse sobre unas tijeras metálicas apoyadas en un mantel blanco, sin agarre. El TCP
  termina a 26-32 cm de altura.
- **Dónde aporta la política (conocimiento 20):** solo le gana a la velocidad constante en las decisiones: hacia dónde
  arrancar desde el reposo y cuándo terminar (F1 del done 0,76). El fallo que se vio en el robot es no reconocer el
  final y seguir bajando (v7).
- **La altura ya está en el estado:** z del TCP relativa a HOME3. En v8 la mesa está siempre a la misma altura, así
  que la distancia a la mesa medida con la profundidad repite esa información. La profundidad aporta cuando cambia la
  altura de la mesa o del objeto, la apariencia, la escena o la vista (conocimiento 08, §7).
- Modelo actual: ResNet-18 con GroupNorm y SpatialSoftmax (32 keypoints, 64 D), recorte 224 (aleatorio al entrenar) y
  `n_obs_steps` 2. Condición global 2 × (64 + 8) = 144 D. Predicción de ε, acciones `relative_ee` de 16 × 9. En la
  Jetson: CUDA Graph, 5 pasos DDIM, 69 ms por inferencia.

## 2. DP3 (Ze et al., RSS 2024; `bio/dp3d.pdf`, leído completo)

**Montaje:** una cámara **fija** en tercera persona; en el robot real, una L515. Profundidad de 84 × 84 llevada a una
nube en el marco del mundo (extrínseca e intrínseca), con recorte por caja (quita mesa y suelo), FPS a 512/1024 puntos
y sin color. Encoder: MLP 3→64→128→256 con LayerNorm, max-pool y proyección a 64. Política: la U-Net de DP, DDIM 100/10,
predicción de muestra, H 4, `n_obs` 2, `n_act` 3.

**Resultados:**

- **Simulación (72 tareas, casi todas con 10 demos):** 74,4 ± 29,9 frente a 59,8 ± 35,9 de DP. Se toma la media de
  las 5 mejores evaluaciones (cada 200 épocas), con 3 semillas: es una selección optimista.
- **Tabla IV, modalidades (6 tareas):** nube 78,3; imagen 40,7; profundidad 32,0; RGB-D 34,7; vóxeles 32,3. La
  profundidad y el RGB-D pasaron por el mismo encoder de imagen de DP.
- **Tabla V, encoders:** DP3 78,3 frente a 1-16 de PointNet++, PointNeXt y Point Transformer, aun preentrenados.
- **Tabla VI:** sin T-Net ni BatchNorm, PointNet llega a 72,3-72,5. Sobre la T-Net el paper dice solo «una explicación
  plausible es que nuestras tareas usan la cámara fija».
- **Tabla VII, ablación:** sin recorte 45,3; sin LayerNorm 73,0; sin predicción de muestra 67,0; con color 72,0. Según
  la figura 7, la predicción de muestra converge más rápido, pero la de ε «también es competitiva».
- **Robot real (4 tareas, 40 demos, 10 intentos por tarea):** DP 35 %, DP con profundidad 20 %, DP3 85 %.
- **Generalización:** 1 intento por condición. En la de vista, la nube se transformó a mano y se ajustó el recorte;
  el paper dice que cambios grandes serían difíciles.
- **Escena con objetos sobrantes (50 demos):** DP 60 %, DP3 80 %, DP3 con color 80 % (con color falla ante colores y
  objetos nuevos), DP3 con PointNeXt 0 %.

**Lo que no se transfiere a este caso:**

- DP3 no tiene ningún experimento con cámara en la muñeca.
- Su recorte por caja en el marco del mundo supone una pose de cámara conocida y una escena quieta.
- La L515 no es la D435i.
- La comparación «DP con profundidad» mete la profundidad en una ResNet pensada para color.

## 3. SOTA para cámara en la muñeca o egocéntrica

| Trabajo | Qué muestra | Para este caso |
|---|---|---|
| [iDP3](https://arxiv.org/abs/2410.10803) (Ze et al., 2024-25; leído completo) | Nube **en el marco de la cámara** (sin calibrar ni segmentar), 4096 puntos en vez de 1024 por el fondo, encoder convolucional piramidal y horizonte 16 (con 4 no aprende de demos humanas: 0 intentos). Cámara en la cabeza de un humanoide (L515). En la escena de entrenamiento, DP con R3M ajustado le gana (99/147 frente a 75/139 agarres). Fuera de ella le gana: objeto nuevo 9/10 frente a 3/10, vista nueva 9/10 frente a 2/10, escena nueva 9/10 frente a 2/10. Dice que la D435 da peores resultados con DP3 que la L515. | Es lo más cercano: la cámara se mueve. El beneficio está en **generalizar**, no en la escena de entrenamiento. |
| [Rasool et al. 2026, *Why does sensor depth fail…*](https://arxiv.org/abs/2611.33352) (leído completo) | D405 en la muñeca con modelo de sensor medido; ACT en simulación, 8 semillas. La profundidad completa suma ~10 pp (entre 5 y 15). El **ruido** apenas importa (×20 conserva el beneficio). Los **huecos** (16 % en la muñeca) lo borran. La **máscara de validez** hace que la red ignore la profundidad: rellenar con el vecino válido **y** marcar todo como válido lo recupera. Con profundidad limpia al entrenar y huecos al desplegar se cae por debajo de RGB. | Mide justo nuestro riesgo: los huecos en el centro al final de la demo (§4). |
| [Point Cloud Matters](https://arxiv.org/abs/2402.02500) (NeurIPS 2024 D&B; resumen y hallazgos) | 125 tareas en simulación. Las nubes simples ganan a RGB y RGB-D. **La profundidad como modalidad suele empeorar.** Las nubes generalizan mejor ante vista, luz, ruido y fondo. Lo mejor es coordenadas + color, con muestreo después del encoder. | Evidencia en contra del 4.º canal. |
| [PointMapPolicy](https://arxiv.org/abs/2510.20406) (NeurIPS 2025; resumen y secciones clave) | **Mapa de puntos:** xyz sobre la rejilla de la imagen, procesado con ResNet o ConvNeXt, sin FPS. Supera a RGB, profundidad y nube en RoboCasa y CALVIN, con fusión de RGB por xLSTM. | Tensor de tamaño fijo, apto para el CUDA Graph. Exige rellenar huecos. |
| [DIPOLE](https://arxiv.org/abs/2511.22445) (2025-26; resumen y ablación) | RGB (ResNet-18) + nube (encoder de DP3), con **dropout por modalidad** y atención cruzada. Supera a 6 líneas base por 39,1 % de media (18 tareas simuladas y 4 reales), con una cámara RGB-D de vista única. | Receta de fusión para no ignorar una de las dos ramas. |
| [Estudio de vista](https://arxiv.org/abs/2609.32762) (2026; resumen y tabla de DP3) | DP3 (nube con segmentación perfecta) pierde poco entre cámara fija y aleatoria (50,9 → 43,9). | La nube es robusta a la vista; el estudio usa cámaras fijas más una de muñeca fusionadas. |
| [ISP](https://arxiv.org/abs/2505.16969) (2025; resumen) | Sostiene que las nubes de cámaras fijas no encajan con la cámara en la muñeca como sensor principal, y usa RGB monocular de muñeca con equivariancia SO(3). | Contrapunto: con cámara en la muñeca, la mejora puede venir del RGB. |
| [Hsu et al., ICLR 2022](https://arxiv.org/abs/2203.12677) (resumen) | La cámara en la mano mejora el entrenamiento y la generalización fuera de distribución frente a la cámara fija. | Ya tenemos esa ventaja con RGB. |

Vistos solo en resúmenes de búsqueda, sin leer:

- [ReMAP-DP](https://arxiv.org/abs/2603.14977): fusión RGB-D por transformer.
- [RoboManipBaselines](https://arxiv.org/abs/2509.17057): las nubes resisten perturbaciones visuales.
- Mana (arXiv 2606.13677): nube de la herramienta en el marco de la muñeca.

**Síntesis:**

- (a) La profundidad como 4.º canal de una ResNet tiene evidencia en contra en DP3 y en Point Cloud Matters.
- (b) Las nubes ganan sobre todo en **generalización**: escena, objeto, vista y apariencia. En la escena de entrenamiento
  la ganancia es pequeña o nula frente a un buen modelo RGB (iDP3).
- (c) Con cámara en la muñeca se usa el marco de la cámara (iDP3), con más puntos y horizonte largo.
- (d) Lo que más daña son los **huecos**, no el ruido.

## 4. Datos v8 medidos (solo lectura, 2026-12-03)

**Disponibilidad:**

- Las 230 demos de `demonstrations_real_v8_xarm5_2026-11-27.zarr` tienen su profundidad alineada al color en la
  caché de DROID (`datasets/vio_frames/demonstrations_real_v8/<raw_episode>/depth/<sello>.png`: uint16 en mm,
  640 × 480, `aligned_depth_to_color`).
- Se emparejan por `image_stamp` usando el atributo `raw_episode`: 95 429 de 95 429 cuadros. El sello coincide
  exactamente en el 99,99 %; el peor caso difiere en 33 ms.
- No hace falta regrabar. Free-Drive ya guarda la profundidad a 256 px (`INTER_NEAREST`); `FD_WITH_DEPTH=1` la pasa al
  zarr.

Las cifras siguientes se dan como mediana [p10-p90] salvo donde se indica otra cosa.

**Huecos** (60 demos, 1 500 cuadros a 640 × 480):

- Imagen completa: 2,9 % [0,3-6,9], máximo 23 %.
- Centro (25 % × 25 %) por distancia al centro:
  - < 30 cm: 8,5 % [5,0-12,3];
  - 30-40 cm: 2,3 %;
  - ≥ 40 cm: ~0 %.
- **Zona de la herramienta al final de la demo** (80 × 80 px centrales, 80 demos): 9,4 % [4,0-17,8], máximo 26,5 %.
  Los huecos se concentran justo donde mira la decisión de término. Con estos datos no se separan las dos causas
  posibles: la cercanía al rango mínimo de la D435 a 26-29 cm y el metal de las hojas.

**Ruido** (RMS a un plano ajustado a 40 × 40 px de mesa):

- Al inicio, a 82 cm: 2,1 mm [1,5-3,5].
- Al final, a 28 cm: 0,34 mm [0,29-1,2].

**Relieve de la herramienta al final** (mesa menos el p5 del centro): 18 mm [13,9-21,0]. Eso es ~50 veces el ruido al
final y ~8 veces al inicio. La herramienta se ve en la profundidad, pero en HOME3 ocupa pocos puntos: a 82 cm, 1 cm son
~3 px de la imagen de 256.

**Nube a 256 × 256 en el marco de la cámara, plano de la mesa por RANSAC (tolerancia 6 mm), 40 demos:**

| | Inicio (HOME3) | Final |
|---|---|---|
| Píxeles válidos | 91 % | 96 % |
| Puntos en el plano | 64 % | 82 % |
| Puntos 8-300 mm sobre el plano | ~1 800 [1 100-2 600] | ~8 000 [6 500-9 500] |
| De ellos, en el cuarto inferior de la imagen | 10 % | 16 % |

Quitar el plano por cuadro, sin pose, deja una nube manejable. El frente de la base queda casi todo bajo el plano de la
mesa. No se revisó a ojo qué son los puntos que quedan sobre el plano.

**Unidades e intrínseca:**

- La imagen de 256 × 256 es un aplastamiento de 640 × 480 (`INTER_AREA`). Para desproyectar a 256 px:
  fx · 0,4, fy · 0,533, y los centros escalados igual. K va en `calib.json` y en el JSON de Free-Drive.
- El atributo `depth_scale` 0,986 de v8 es el factor de DROID, no la escala del sensor (1 000 por mm).

Scripts de las mediciones (scratchpad de la sesión, no versionados): `depth_holes.py`, `depth_signal.py`,
`plane_crop.py`.

## 5. Impacto en el código (CBM, proyecto `home-hackbrian-Documents-gits-visuomotor_ros2`)

`observation.image` aparece en 31 archivos. El grafo no ve las llamadas dinámicas (`policy(batch)`), así que se
completó con `search_code`. Puntos de contacto:

**Modelo** (`visuomotor_core/visuomotor_core/models/`):

- `DiffusionRgbEncoder` (`diffusion_policy.py:644-718`) admite **una sola** clave `observation.image*` (`assert`
  en ~684). Los canales salen de `input_shapes`, así que 4 canales «funcionan» sin tocar el encoder.
- `DiffusionModel.__init__` (`:309-338`) fija `global_cond_dim = (feature_dim + state_dim) · n_obs`. Una rama nueva
  cambia esa suma.
- `_capture_cuda_graph` (`:376-411`) y `_sample_with_cuda_graph` (`:413-431`) tienen buffers estáticos **solo** para
  imagen, estado y ruido. Una entrada nueva necesita su propio buffer, y el tamaño de la nube tiene que ser **fijo**.
- La misma concatenación está en tres sitios: `generate_actions` (`:462-500`), `compute_loss` (`:502-570`) y
  `DiffusionPolicy.select_action` (`:123-230`, con la cola de observaciones).
- `config.py:89-106, 164-219`: `input_shapes`, normalización y validaciones de imagen.
- RL: `DPPOPolicyAdapter._build_global_cond` (`dppo_adapter.py:210-219`), `compute_dppo_loss` (`:369-462`) y
  `PPODiffusionImgBuffer.get_sampler` (`dppo_buffer.py:189`).

**Datos y entrenamiento:**

- `ZarrDataset` (`dataset/zarr_dataset.py`):
  - `__init__`, `:58-92`: `ColorJitter` y `Resize`, pensados para RGB;
  - `_compute_stats`, `:112-151`: estadística de imagen fija de 3 canales (0,5 / 0,5) en `:134-137`;
  - `__getitem__`, `:156-199`: lee solo `image`.
- `models/utils.create_stats_buffers` (`:47-114`) y `normalize.Normalize/Unnormalize` toman la forma por canal de las
  claves de imagen.
- `training/augment.color_jitter_gpu` (`:27-56`) supone 3 canales de color: no debe tocar la profundidad.
- En `train.py`, `main` (`:69-549`) fija la forma en `:155` y aplica el jitter en `:385-386`.
- Usan `ZarrDataset`: `train.py`, `diagnose_policy_baselines.py`, `analyze_policy_results.py`,
  `verify_training_dataset.py` y `tests/test_verify_zarr_dataset.py`.

**Evaluación y verificación:**

- `training/evaluation.evaluate_sampling` (`:72-147`).
- `tools/xarm5/replay_policy_offline.replay_episode` (`:56-79`).
- `tools/diagnose_policy_baselines.run` (`:121-252`): la ablación visual cambia la imagen. Habría que hacer lo mismo con
  la profundidad, la *scene reliance* de Rasool et al.
- `analyze_policy_results.compute_windows` (`:217-286`), `report_real_model` (`:262`), `verify_training_dataset`
  (`:107-143`), `verify_zarr_dataset.verify_torch_dataloader` (`:650-842`) y `deploy/jetson/scripts/benchmark_jetson.py`
  (`:22-105`).
- `check_policy_closed_loop_sim.py:101-123` publica las imágenes del zarr en el tópico de cámara. Necesitaría publicar
  también la profundidad.

**Despliegue:**

- `policy_node` se suscribe a **un** tópico `Image` (`policy_node.py:111`) y arma el tensor en `_inference_step`
  (`:384-624`, imagen en `:459-487`).
- La profundidad exige un segundo tópico (`/camera/camera/aligned_depth_to_color/image_raw`), emparejarla por sello con
  el color, su propio redimensionado `INTER_NEAREST` y parámetros en el YAML (§2.4 de AGENTS).
- La cámara de la Jetson ya publica la profundidad alineada (`d435i_camera.launch.py`, `align_depth` en true por
  defecto).

**Datos nuevos:**

- Un derivado con profundidad desde la caché: nombre fijo, script que lo rehace completo y verificación; se congela una
  copia para entrenar.
- Ni `convert_vio_dataset_to_xarm5.py` ni `build_dataset_from_bags.py` llevan profundidad.
- `build_freedrive_dataset.process_episode/write_episode` (`:163-329`) sí, con `--with-depth`.

**Simulación (Isaac Sim, `gym_ros2_env._format_image` `:248-253`):** sin profundidad. Queda fuera del alcance (el eje real
es el xArm5).

## 6. Matriz de combinaciones

Costo en la Jetson, estimado (la parte del encoder en los 69 ms no está medida):

- Una ResNet-18 a 224 px cuesta ~1,8 GMAC por imagen, ×2 por `n_obs`.
- El encoder de DP3 con 1 024 puntos cuesta ~0,04 GMAC.
- El preproceso de la nube (desproyección, plano, muestreo) hay que medirlo en la CPU o GPU de la Orin.

| # | Opción | Código | Datos | Jetson | Evidencia | Riesgo con cámara en la muñeca | Veredicto |
|---|---|---|---|---|---|---|---|
| 0 | RGB (actual) | — | — | 69 ms | v8 6/6 en el robot | Fondo cambiante; lo absorbe hoy | Línea base |
| 1 | RGB-D, 4.º canal | Bajo: forma, estadísticas por canal, jitter solo RGB, lector, nodo | Caché | ≈ 0 | **En contra:** DP3 real 20 % frente a 35 %, PCM, Rasool sin relleno | Huecos del 9 % en la herramienta; escala distinta del color | Solo como control barato |
| 2 | Profundidad en una 2.ª ResNet (fusión tardía) | Medio: 2.º encoder, condición, grafo | Caché | +~3,6 GMAC | Rasool: +~10 pp sin huecos, 0 con huecos | Ídem | No prioritaria |
| 3 | Solo profundidad | Medio | Caché | +~3,6 GMAC | DP3 Tabla IV 32,0 | Pierde la semántica del color | Solo como brazo de ablación |
| 4 | Nube en el marco de la cámara (iDP3) | Alto: encoder de puntos, buffer fijo, preproceso | Caché (+ nube precalculada) | ~0 + preproceso | iDP3: generalización con cámara móvil | Fondo y mesa en la nube: hay que quitarlos | Prometedora |
| 5 | Nube en el marco de la base (DP3) | Alto + pose por cuadro | v8: DROID (~1 cm) + extrínseca; FD: encoders | Ídem | DP3 (cámara fija) | Mesa quieta y recorte por caja fáciles; pose distinta al entrenar y al desplegar en v8 | Para datos Free-Drive |
| 6 | **Híbrida:** plano de la mesa quitado por cuadro (RANSAC, sin pose) y nube en el marco de la cámara | Alto | Caché | Ídem | DP3 Tabla VII (el recorte vale +33 pts) + iDP3 | Medido (§4): 1,8 k-8 k puntos útiles | **Brazo principal** |
| 7 | Nube con color | Alto | Caché | Ídem | PCM a favor; DP3 72,0 y falla ante colores nuevos | Mantel blanco y luz | Ablación secundaria |
| 8 | **RGB + nube** (dos ramas, dropout por modalidad) | Alto | Caché | +~0,1 GMAC + preproceso | DIPOLE | Una rama puede ignorar a la otra: dropout y *scene reliance* | **Brazo principal** |
| 9 | Mapa de puntos (xyz en rejilla, ResNet) | Medio: reutiliza el encoder; buffer de tamaño fijo | Caché | +~3,6 GMAC | PointMapPolicy | Huecos: rellenar y marcar válido | Alternativa si el preproceso de la nube no cabe en la Orin |
| 10 | RGB enmascarado con la profundidad | Bajo (solo preproceso) | Caché | Bajo | Débil | El fondo es la mesa misma | Descartada |
| 11 | Profundidad como pérdida auxiliar (predecirla desde las características RGB) | Medio, solo al entrenar | Caché | **0** (no cambia el despliegue) | Trabajos que destilan 3D (citados por Rasool) | Ninguno al desplegar | Brazo barato |
| 12 | Profundidad monocular (Depth Anything) | Medio | — | Alta (decenas de ms en la Orin, sin medir) | Sin huecos; escala relativa | Latencia | Descartada para 20 Hz |
| 13 | **Rasgos escalares:** distancia a la mesa en el centro y normal del plano | Bajo: clave nueva `observation.range`, no en el estado de 8 D (contrato de §3) | Caché | ≈ 0 + RANSAC | Débil en v8: con la mesa fija, la altura ya está en el estado | La mediana sobre los válidos resiste los huecos | Brazo barato; se espera poco en v8 |
| 14 | Guarda de seguridad por profundidad, fuera del modelo | Bajo: `policy_node` o el vigilante, parámetros en el YAML | — | ≈ 0 | DP3: 0 % de violaciones de seguridad (cualitativo) | Complementa el piso de z (que supone la mesa a altura fija); no lo reemplaza | Útil sin entrenar si cambian mesa u objetos; requiere OK para desplegar |

## 7. Recomendación

1. **No cambiar el modelo desplegado.** En la escena de las demos, la evidencia no promete mejoras grandes (iDP3: RGB
   ajustado ganaba en su escena). Lo que sí promete es robustez ante cambios de escena, objeto, vista y luz, y una
   referencia de altura respecto de la mesa que no supone la mesa siempre a la misma altura.
2. **Ablación offline** (sin robot; un entrenamiento a la vez; ~150 épocas, ~10 h cada uno con la receta de v8):
   - **Datos:** el derivado `demonstrations_real_v8_xarm5_depth.zarr` desde la caché de DROID, rehecho por un script y
     verificado, y luego congelado. Lleva:
     - la profundidad a 256 px (`INTER_NEAREST`);
     - la nube precalculada por cuadro: plano quitado por RANSAC y 2 048 puntos, de tamaño fijo para el CUDA Graph;
     - los rasgos escalares.
     - Espacio estimado: 5-13 GB; hay 221 GB libres.
   - **Brazos, en este orden:**
     - A0: RGB con el mismo presupuesto y la misma semilla;
     - A1: RGB + rasgos escalares;
     - A2: RGB + nube (opción 8, con dropout por modalidad);
     - A3: solo nube;
     - A4 (opcional): RGB + pérdida auxiliar;
     - control (opcional): RGB-D de 4 canales.
   - **Métricas:**
     - las de siempre: ADE, FDE, F1 del done, dirección desde el reposo y ruta de la Jetson con auto-stop 0,60 × 5;
     - IC bootstrap por demo;
     - *scene reliance* (profundidad de otra demo) y prueba de estrés con más huecos al desplegar (bloques de 8 × 8).
   - **Huecos:**
     - nube: se descartan los puntos inválidos, sin ceros;
     - opciones de imagen: se rellenan con el vecino válido y no se da máscara;
     - entrenamiento: huecos aleatorios como aumento.
   - **Criterio:** adoptar solo si mejora el F1 del done o la dirección desde el reposo con IC que no se solapen, sin
     empeorar el ADE. Antes de cualquier ensayo, medir la latencia en la Jetson con `benchmark_jetson.py`.
3. **Ensayos en el robot** (con OK explícito por acción) en lo que v8 no probó: celdas laterales, hojas a 180° y c7.
   Ahí, o con una escena cambiada, es donde la nube debería diferenciarse.

**Actualización del 2026-12-03 (decisión del usuario):**

- **Fuera:** A1 (rasgos escalares) y cualquier guardia heurística como solución. El proyecto es end-to-end.
- **Dentro:** la profundidad solo con representaciones aprendidas:
  - A2 o A3 (la nube como entrada);
  - supervisión auxiliar solo en entrenamiento, tipo LEAP (arXiv 2610.07015), que reemplaza a A4.
- **Ya no se cumple la premisa del §1:** con la herramienta a otras alturas, «la altura ya está en el estado» deja de
  valer.
- La ablación usará el dataset combinado de `docs/plans/plan_generalizacion_altura.md`.
- **Elección del usuario (2026-12-03):** 5a, supervisión geométrica solo en entrenamiento: nube en el marco de la cámara
  desde la Z de 64 D, Chamfer, λ 0,5, sin el estado. 5b (la nube como entrada) queda de respaldo si 5a no pasa su
  puerta. Diseño en las secciones 8 y 9 del plan.
4. **Datos futuros:** Free-Drive da poses exactas de los encoders y profundidad. Sirve para la opción 5 (marco de la
   base) y para una prueba de escena nueva, que con v8 (una sola escena) no se puede medir offline.

## 8. Correcciones al conocimiento 08 (hechas el 2026-12-03)

- **T-Net:** 08 afirmaba que la T-Net «destruye la coherencia» con cámaras fijas a la mesa o a la muñeca. El paper
  solo da una explicación plausible para su **cámara fija** y no tiene experimentos con cámara en la muñeca. La
  explicación de BatchNorm por EMA también era del agente: el paper solo dice que T-Net y BatchNorm son los principales
  inhibidores (Tabla VI).
- **Predicción de muestra:** 08 decía «~500 épocas frente a > 2 000 con ε». Las ~500 épocas son la convergencia de DP3
  frente a DP (figura 5). Muestra frente a ε: converge algo más rápido y ε «también es competitiva» (figura 7); en la
  Tabla VII, 78,3 frente a 67,0.

## 9. Fuentes

- DP3: [Ze et al., RSS 2024, arXiv 2403.03954](https://arxiv.org/abs/2403.03954) (`bio/dp3d.pdf`).
- iDP3: [arXiv 2410.10803](https://arxiv.org/abs/2410.10803).
- [Rasool et al., arXiv 2611.33352](https://arxiv.org/abs/2611.33352).
- Point Cloud Matters: [arXiv 2402.02500](https://arxiv.org/abs/2402.02500).
- PointMapPolicy: [arXiv 2510.20406](https://arxiv.org/abs/2510.20406).
- DIPOLE: [arXiv 2511.22445](https://arxiv.org/abs/2511.22445).
- Estudio de vista: [arXiv 2609.32762](https://arxiv.org/abs/2609.32762).
- ISP: [arXiv 2505.16969](https://arxiv.org/abs/2505.16969).
- Hsu et al.: [arXiv 2203.12677](https://arxiv.org/abs/2203.12677).
