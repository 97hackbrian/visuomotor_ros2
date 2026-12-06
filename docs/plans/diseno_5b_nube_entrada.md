# Diseño 5b: nube de puntos como ENTRADA de la política (para T6 = R2 + 5b)

**Estado:** diseño aprobado por el usuario el 2026-12-06 («diseña todo lo que tengas que diseñar»). Plan padre:
`docs/plans/plan_generalizacion_altura.md` (§9 respaldo 5b; §10 entrenamientos). Aún no hay código.

**Reglas que manda el usuario para la implementación:**
- código limpio, escalable y ordenado;
- **retrocompatible** con todo lo que existe: nada de lo que funciona hoy cambia su salida;
- docstrings completos y buenas prácticas;
- nada quemado en el código: todo por config, YAML o línea de comandos.

## 1. Qué se agrega y qué NO cambia

- **Se agrega:** una segunda modalidad de observación, `observation.points`. Es una nube por cuadro en el marco ÓPTICO de
  la cámara (egocéntrica, como iDP3), que sale de la profundidad alineada al color. La procesa un codificador tipo DP3
  (PointNet con LayerNorm y max-pool con máscara) que produce 64 D por cuadro. Esa salida se concatena a la condición de
  la U-Net.
- **No cambia:**
  - el codificador RGB, la U-Net, la difusión, las acciones (`relative_ee`, 16 × 9) ni el done;
  - el puente ni `ActionChunk`;
  - los modos del estado (`state_conditioning`): 5b se combina con cualquiera; T6 usa `dropout` (R2);
  - con `point_cloud_input: false` (por defecto), la condición, los pesos y las salidas son **idénticos** a los de hoy.
    Lo verifica la regresión de e125 y v7 (`tests/fixtures/e125_reference.npz`).

## 2. Nube de entrada: definición única para entrenamiento y despliegue

Una sola función compartida, en un módulo NUEVO sin ROS: `visuomotor_core/visuomotor_core/geometry/pointcloud.py`. La
usan el dataset, la evaluación offline y `policy_node`, para que el entrenamiento y el robot vean exactamente lo mismo.

1. **Profundidad a 256 × 256:** uint16 en mm, alineada al color.
   - En el dataset único ya viene así: array `depth`, reducida con `cv2.INTER_NEAREST`.
   - En el robot, la del tópico `aligned_depth_to_color` (640 × 480) se reduce igual, con `INTER_NEAREST`.
2. **Metros:** `z = depth_mm · depth_scale / 1000`, con `depth_scale` = `depth_scale_correction` del config, 0,986 y
   documentado. 0 = inválido.
3. **Retroproyección con K a 256:** la de los atributos `camera_K_256` del dataset. En el robot, la de `camera_info`
   escalada con la misma convención de centro de píxel.
4. **Recorte SIN pose:** solo por rango de cámara, z ∈ [`z_min_m`, `z_max_m`] = [0,12, 1,0] m.
   - No usa una caja en `link_base`: la entrada queda egocéntrica y no hereda los sesgos de pose de v8 y v9 (+22 mm) ni
     las correcciones de la mesa elevada.
   - El piso (> 1 m) y las paredes quedan fuera; la mesa, la herramienta, la mano y el frente de la base, dentro. Es la
     escena que ve la cámara.
5. **Muestreo a N puntos** (`n_points`, 1024): al azar uniforme sobre los píxeles válidos. Es barato en la GPU de la
   Jetson.
   - Con menos de N válidos se rellena, y la máscara `points_valid` marca los reales.
   - **Indicador de nube por cuadro:** 1 si hay al menos `min_points` (64) válidos.
6. **Salida por cuadro:** `points` (N, 3) float32 en metros y `points_valid` (N,) bool.

**Por qué no el lote `_geom.zarr`:**
- usa FPS (caro en la Jetson) y una caja en `link_base` que exige la pose;
- además, su z máxima (`table_z + 0,45`) **recorta la herramienta en las demos más altas de v9 (hasta ~47 cm)** (ver §8).

La nube de 5b se calcula al vuelo en el DataLoader, desde `depth`; cuesta ~1–2 ms por cuadro en CPU.

## 3. Aumentos (solo en entrenamiento; por línea de comandos de `train.py`)

Se apoyan en Rasool et al. 2026: los huecos al desplegar dañan más que el ruido.

| Aumento | Defecto | Motivo |
|---|---|---|
| Huecos por bloques en la profundidad, antes de retroproyectar: 0–`hole_blocks_max` rectángulos de 8–32 px | 3 | Superficies negras, brillantes o muy cercanas de la D435i |
| Ruido gaussiano en z con σ(z) = `sigma_ref` · (z / 0,8)² | 0,0021 m | Ruido medido, que crece con z² |
| Escala global ± `scale_jitter` | 0,01 | Incertidumbre de la escala de la profundidad (desfase de ~1,5 cm documentado) |
| Abandono de la modalidad: con p = `modality_dropout_p`, todo el cuadro sin nube (indicador 0) | 0,2 | Que la política siga funcionando con RGB (+ estado) si la profundidad falla en el robot |

En evaluación y en el robot no hay aumentos. El muestreo al azar es determinista por semilla en la evaluación offline.

## 4. Codificador de nube (`PointCloudEncoder`, en `diffusion_policy.py` o en un módulo propio)

- **Arquitectura:** PointNet compartido entre los 2 cuadros. MLP 3 → 64 → 128 → 256 con LayerNorm y ReLU, max-pool con
  máscara, y Linear 256 → 64 = `Zp` (64 D por cuadro). Unos 50 mil parámetros. Sin BatchNorm (DP3: LayerNorm) y sin
  T-Net.
- **Max-pool con máscara:** los puntos inválidos o de relleno valen −∞ antes del máximo. Si el cuadro no tiene nube
  (indicador 0), `Zp` = 0.
- **Coordenadas:** en metros, en el marco de la cámara, sin normalizar con estadísticas del dataset (no pasa por
  `Normalize`). La LayerNorm absorbe la escala.

## 5. Condición de la U-Net

`build_global_cond(img_features, state, points_features=None, points_indicator=None)` sigue siendo la ÚNICA definición.
El bloque nuevo se agrega **al final**: con 5b apagado, la condición es exactamente la de hoy.

| Modo | Condición |
|---|---|
| R0 (full) | 128 + 16 = 144 |
| R1 (none) | 128 |
| R2 (dropout z) | 128 + 16 + 2 = 146 |
| + 5b (cualquiera) | + 2 × 64 (`Zp`) + 2 (indicador de nube) |
| **T6 = R2 + 5b** | **146 + 130 = 276** |

## 6. Configuración (`DiffusionConfig`; todo con valores por defecto que reproducen lo de hoy)

- `point_cloud_input: bool = False`;
- `point_cloud_n_points: int = 1024` y `point_cloud_min_points: int = 64`;
- `point_cloud_z_range_m: [0.12, 1.0]` y `point_cloud_depth_scale: 0.986`;
- `point_cloud_feature_dim: int = 64` y `point_cloud_hidden_dims: [64, 128, 256]`.

Los aumentos NO van en el config: son de entrenamiento y quedan en `training_meta.json`.

`observation.points` no se agrega a `input_shapes` ni a `input_normalization_modes`: `Normalize` deja pasar las claves
que no conoce.

## 7. Integración

1. **Dataset (`ZarrDataset`):** opción `point_cloud=None | dict(params)`.
   - Lee `depth` de los cuadros de observación y `camera_K_256` del episodio, y devuelve `observation.points`
     (n_obs, N, 3) y `observation.points_valid` (n_obs, N).
   - Error claro si el dataset no trae `depth` (p. ej. la copia de v8 sola).
2. **Política:** `select_action`, `predict_chunk` y `generate_actions` aceptan las claves nuevas; la cola de
   observaciones guarda los 2 cuadros, como las imágenes.
   - El CUDA Graph tiene búferes estáticos para la nube y se vuelve a capturar si cambia la configuración.
   - Prueba: grafo frente a eager.
3. **`train.py`:**
   - opciones `--point_cloud_input` y los aumentos (`--pc_hole_blocks_max`, `--pc_noise_sigma_ref`, `--pc_scale_jitter`,
     `--pc_modality_dropout_p`) y `--pc_n_points`;
   - registro en `training_meta.json` y `config.json`;
   - la evaluación offline (`evaluate_sampling`) también recibe la nube.
4. **`policy_node` (ROS 2, Jetson):** parámetros nuevos, por defecto desde el `config.json` del checkpoint.
   - **Suscripción** a `/camera/camera/aligned_depth_to_color/image_raw` (y a `camera_info`) SOLO si el modelo usa nube.
   - **Emparejamiento:** con la imagen de color por sello, con tolerancia por parámetro (p. ej. 20 ms).
   - **Preproceso:** con la función compartida.
   - **Si la profundidad falta o está vieja:** indicador 0 y un aviso en el log a 1 Hz; la política sigue (entrenada con
     abandono de la modalidad).
   - Sin cambios para los modelos actuales.
5. **Herramientas offline:** `replay_policy_offline.py`, `sweep_temporal_ensemble.py` y `diagnose_policy_baselines.py`
   pasan la nube si el checkpoint la usa (desde `depth`). `check_policy_closed_loop_sim.py` publica también la
   profundidad falsa.
6. **Latencia:** `benchmark_jetson.py` mide el preproceso y el codificador. Presupuesto ≤ ~100 ms por inferencia (hoy
   58–69 ms con 5 pasos DDIM y el grafo). Si no alcanza: N = 512.

## 8. Arreglo previo para 5a (T2): la caja del lote `_geom.zarr`

La caja de `geometry_targets_params.yaml` llega hasta `table_z + 0,45` m. En v9 hay herramientas hasta ~47 cm sobre la
mesa base (z ≈ 0,49 m en `link_base`), así que **se recortan los puntos de la herramienta en las demos más altas**.
Antes de T2:
- subir `z_above_table_m` a ~0,70;
- rehacer el lote de geometría del dataset único;
- verificar en la figura de superposición que las demos altas conservan la herramienta.

5b no depende de esto (§2).

## 9. Pruebas (CPU salvo donde se diga; `tests/test_point_cloud_input.py`)

1. `depth_to_points`: un plano sintético a una z conocida da los xyz correctos; ida y vuelta de la retroproyección; el
   rango recorta.
2. Muestreo: N exacto, máscara, relleno, indicador y determinismo con semilla.
3. Aumentos: los huecos reducen los puntos válidos; el abandono pone el indicador en 0; solo actúan en entrenamiento.
4. Codificador: los puntos inválidos no cambian la salida; con todo inválido da `Zp` = 0; invariante al orden de los
   puntos.
5. Dimensión de la condición en cada combinación (tabla §5), y con 5b apagado, idéntica a la de hoy.
6. **Regresión: e125 y v7 dan lo mismo que el npz de referencia (diferencia 0).**
7. Config: un checkpoint viejo carga sin nube; el config nuevo sobrevive guardar y cargar.
8. Dataset sintético con `depth`: claves y formas; error claro sin `depth`.
9. Paridad entrenamiento y robot: la misma imagen de profundidad de 640 × 480 da la misma nube por la ruta del dataset y
   por la de `policy_node`, con la misma semilla.
10. GPU, solo cuando T1 termine: el grafo frente a eager con nube, y una prueba de humo de 300 pasos de R2 + 5b (VRAM,
    pasos/s y rendimiento del DataLoader con la nube al vuelo).

## 10. Orden de trabajo y puertas

1. Este diseño.
2. **Implementación del lado del entrenamiento:** puntos 1–3 del §7, con pruebas 1–9. No toca la GPU mientras corre T1.
3. **Implementación del lado del despliegue:** puntos 4–6 del §7, con la paridad (prueba 9). La imagen de la Jetson se
   reconstruye solo con el OK del usuario.
4. **Cuando T1 termine:** prueba de humo de R2 + 5b (prueba 10), y después **T3 = R2**.
5. **T6 = R2 + 5b** (~20 h), con la receta común y el mismo `_val_episodes.json`.
6. **Evaluación:** el criterio de adopción del plan §11, con cada fuente y franja de altura por separado, y la latencia en
   la Jetson. T6 se compara con T1 y T3 para separar el aporte de la profundidad del dropout de z.
