Repo /home/hackbrian/Documents/gits/visuomotor_ros2. Todo se ejecuta en el contenedor: `docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "..."` (el repo está montado en /ros). Sin git.
- **Solo lectura:** datasets y checkpoints. NO modificar `deploy/jetson/model*` ni `visuomotor_core/outputs/train_real_v8x5_relative_ee_e400`.
- **Parámetros:** por la línea de comandos o en `config.json`; nada quemado.
- **Regla de compatibilidad:** el modelo desplegado (v8 época 125 = `deploy/jetson/model`, «e125») y el v7 (`deploy/jetson/model_v7`) deben dar EXACTAMENTE la misma salida que hoy.

Plan de referencia: `docs/plans/plan_generalizacion_altura.md`, secciones 7, 8 y 14. Esto es la parte del modelo de la fase F0.

## PASO 0, antes de editar NADA: referencias del código actual

Script `tests/fixtures/make_e125_reference.py`. Genera `tests/fixtures/e125_reference.npz` (pequeño, < 2 MB) con el código actual y e125 en la GPU, y dos lotes reales de la validación de v8. Fuente: `datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr`, `episode_7` y `episode_17`, 4 ventanas cada uno, armadas con `ZarrDataset` (relative_ee, sin dropout ni jitter).

Guarda las entradas y:
- **(a)** `generate_actions` en eval y eager, con ruido de semilla fija (`torch.manual_seed`), horizonte completo;
- **(b)** `compute_loss` en modo train, con semillas fijas, recorte aleatorio y ruido;
- **(c)** 20 pasos de `select_action` con el ensamble (k = 0, `n_action_steps` 3, 5 pasos DDIM, los parámetros de `deploy/jetson/config/jetson_policy_params.yaml`), semilla fija;
- **(d)** el mismo (a) con el CUDA Graph;
- **(e)** la salida de `dppo_adapter._build_global_cond` para un lote.

Lo mismo para v7 en (a). Tras los cambios, una prueba compara contra este npz: diferencia máx ≤ 1e-6, idealmente 0; reporta el valor.

## Hechos del código (verificados por lectura)
- **`visuomotor_core/visuomotor_core/models/config.py`:** `DiffusionConfig` (:5-162) se carga con `DiffusionConfig(**config)` (`diffusion_policy.py:81-84`). Un campo ausente toma su valor por defecto.
- **`diffusion_policy.py`:**
  - `global_cond_dim = (feature_dim + state_dim) * n_obs_steps` (:314-317), es decir (64 + 8) × 2 = 144;
  - la condición se concatena en `generate_actions` (:476-484), `compute_loss` (:520-528) y `run()` del CUDA Graph (:390-398), con el orden [rasgos de imagen de los 2 cuadros aplanados, estado de los 2 cuadros aplanado];
  - **codificador** (:644-718): `RandomCrop` de torchvision en entrenamiento (un solo recorte para todo el lote) y `CenterCrop` en evaluación, de 256 a 224; ResNet-18 con GroupNorm, SpatialSoftmax de 32 → 64, Linear de 64 a 64 y ReLU (esa salida es «Z», 64 por cuadro);
  - `DiffusionPolicy.forward` (:281-291): `normalize_inputs` → `normalize_targets` → `compute_loss`;
  - `select_action` (:123-230) y `predict_chunk` (:265-279) usan el estado CRUDO para `actions_to_absolute` (relative_ee): eso no cambia.
- **`dppo_adapter.py`:** `_build_global_cond` (:210-219), usado en :231-232, :324 y :442-445.
- **Dataset:** `visuomotor_core/visuomotor_core/dataset/zarr_dataset.py` (`dataloaders/zarr_dataset.py` es un alias).
  - `__getitem__` (:155-199) devuelve `observation.image`, `observation.state`, `action` y `action_is_pad`;
  - ya existe un dropout propioceptivo que pone en 0 el estado CRUDO completo con p = `proprio_dropout_prob` (0,15 por defecto; e125 se entrenó así). Se mantiene tal cual: es parte de R0.
- **`visuomotor_core/train.py`:**
  - argumentos en :552-598 y config en :136-156;
  - `torch.compile(policy)` (:288-293);
  - bucle con autocast bf16 (:387-388) y `clip_grad_norm` 10;
  - CSV de pasos (:398-421) y `training_meta.json` (:205-217), que `--resume` compara;
  - sirve `--epoch 1 --steps_per_epoch N` para las pruebas de humo.
- **Sidecar de objetivos geométricos** (lo está generando otro programador; puede no estar listo todavía):
  - `datasets/demonstrations_real_v8_xarm5_2026-11-27_geom.zarr`, con grupos `episode_N` alineados 1:1 con los cuadros de la fuente;
  - arrays: `points` (T, 1024, 3) f32 en el marco óptico de la cámara (m), `points_uv` (T, 1024, 2) uint8 (u = columna, v = fila en la grilla de 256), `points_valid` (T, 1024) bool, `fg_points` (T, 512, 3), `fg_uv` y `fg_valid`;
  - orden FPS greedy: los primeros K son un FPS de K;
  - atributos por episodio con suma y suma de cuadrados por eje y conteo (para estadísticas exactas por partición);
  - atributos raíz con la huella de la fuente (T de cada episodio, primer y último `image_stamp`).

  Mientras no exista, usa para las pruebas un sidecar sintético pequeño con el mismo esquema.

## Cambios

### 1. `config.py`: campos nuevos con valores por defecto que dan el comportamiento de hoy, validados en `__post_init__`
- `state_conditioning: str = "full"`, en {full, none, dropout};
- `state_dropout_dims: list = [2]` (la z), `state_dropout_p: float = 0.5` y `state_mask_at_inference: bool = False`;
- `aux_geometry: bool = False`, `aux_points: int = 1024`, `aux_fg_points: int = 512` (0 = sin cabeza de primer plano), `aux_hidden_dim: int = 512`, `aux_lambda_full: float = 0.5`, `aux_lambda_fg: float = 0.5`, `aux_warmup_steps: int = 12000`, `aux_frames: str = "all"` (en {all, current}) y `aux_min_valid_points: int = 64`;
- `aux_points_mean` y `aux_points_std`: listas de 3 o None; train.py las fija desde el sidecar con la partición de entrenamiento.

### 2. `diffusion_policy.py`
- **Una sola función `DiffusionModel.build_global_cond(img_features [B,n,F], state [B,n,S]) -> [B,D]`**, usada en `generate_actions`, `compute_loss`, `run()` del grafo y `dppo_adapter`.
  - **full:** EXACTAMENTE el orden de hoy.
  - **none:** solo la imagen (128).
  - **dropout:** [imagen (B, n·F), estado modificado (B, n·S), indicador (B, n)], es decir 146.
    - En entrenamiento (`self.training`): por muestra, con p = `state_dropout_p`, las dimensiones `state_dropout_dims` de los n cuadros pasan a 0 (estado NORMALIZADO, o sea la media) y el indicador a 0. Si no, el indicador vale 1.
    - En evaluación: sin cambios e indicador 1, salvo que `state_mask_at_inference` sea verdadero; entonces todas las muestras quedan enmascaradas e indicador 0.
- **`global_cond_dim`:** (F + S_cond) × n, con S_cond = S, 0 o S + 1 según el modo.
- **CUDA Graph:** se vuelve a capturar si cambia `state_mask_at_inference`.
- **Recorte explícito en `DiffusionRgbEncoder.forward(x, return_crop_offset=False)`:**
  - en entrenamiento con recorte aleatorio: `i, j, h, w = torchvision.transforms.RandomCrop.get_params(x, crop_shape)` y luego `torchvision.transforms.functional.crop`. Consume el RNG igual que el `RandomCrop` de hoy; verifica que el recorte sea idéntico con la misma semilla;
  - en evaluación: centro con `int(round((H-h)/2))`, como `CenterCrop`;
  - devuelve el desplazamiento (i, j) si se pide.
- **Decodificador auxiliar** (solo si `aux_geometry`):
  - tronco Linear(F → H), ReLU, Linear(H → H), ReLU;
  - cabeza completa Linear(H → aux_points·3) y cabeza de primer plano Linear(H → aux_fg_points·3);
  - con 64 → 512 da unos 2,7 M de parámetros.
  - Entra la Z de cada cuadro (la misma que va a la U-Net), NUNCA el estado. Con `aux_frames=current`, solo el último cuadro.
- **Pérdida en `compute_loss`** (solo si `aux_geometry` y el lote trae las claves `aux.*`):
  - Chamfer bidireccional con máscaras, al cuadrado, en coordenadas normalizadas: (p − mean) / std por eje, con los valores del config;
  - en fp32 con el autocast desactivado;
  - validez del objetivo = `valid` ∧ (u, v) dentro del recorte usado (j ≤ u < j + w y i ≤ v < i + h);
  - pred→objetivo: mínimo solo sobre los objetivos válidos; objetivo→pred: promedio solo sobre los objetivos válidos;
  - un cuadro cuenta si tiene ≥ `aux_min_valid_points` objetivos válidos; la pérdida es el promedio sobre esos cuadros (si no hay ninguno, 0 sin romper el grafo);
  - si el sidecar trae más puntos que `aux_points`, se usan los primeros `aux_points` (orden FPS).
  - **Total:** L = L_difusión + w · (λ_full · L_full + λ_fg · L_fg), con w = el atributo `self.aux_loss_weight` (1.0 por defecto), que fija train.py.
  - **Registro sin `.item()` dentro de forward** (es compatible con `torch.compile`): los términos van como tensores separados del grafo en `self.last_loss_terms` (`loss_diffusion`, `aux_full`, `aux_fg`, fracción de cuadros que cuentan).
  - Si `self.compute_aux_metrics`, además la distancia media al vecino más cercano en mm (ambos sentidos promediados, en metros reales), sin gradiente.
- **`select_action`, `predict_chunk` y el CUDA Graph NUNCA ejecutan el decodificador.** Prueba con un hook.
- **`DiffusionPolicy.forward`:** asegúrate de que `normalize_inputs` y `normalize_targets` dejan pasar intactas las claves `aux.*`.

### 3. `dppo_adapter.py`
`_build_global_cond` usa `build_global_cond`.

### 4. `zarr_dataset.py`
- Argumentos `aux_root=None` y `aux_points/aux_fg_points` (None = todos).
- Si `aux_root`: abre el sidecar en solo lectura y valida la huella contra la fuente, con error claro si no coincide. Exige `image_size == 256`.
- `__getitem__` agrega, para los cuadros de observación [t − n + 1, t], `aux.points` (n, P, 3) f32, `aux.points_uv` (n, P, 2) int64, `aux.points_valid` (n, P) bool, y lo mismo `aux.fg_*`.
- Función `aux_normalization_stats(aux_root, episodes)`: media y desviación exactas por eje desde los atributos de suma.

### 5. `train.py`
- **Argumentos nuevos:**
  - `--state_conditioning {full,none,dropout}`, `--state_dropout_dims "2"`, `--state_dropout_p 0.5`;
  - `--aux_geometry_root PATH` (vacío = apagado), `--aux_lambda_full`, `--aux_lambda_fg`, `--aux_warmup_steps`, `--aux_frames`, `--aux_points`, `--aux_fg_points`;
  - `--aux_grad_ratio_every N` (0 = apagado);
  - `--val_episodes_file PATH`: JSON con la lista de validación; si se da, reemplaza a `split_episodes` y el resto es entrenamiento; error si nombra episodios inexistentes;
  - `--no_compile`.
- **Por paso:** w = min(1, paso / `aux_warmup_steps`), y `compute_aux_metrics` solo en los pasos de registro.
- **Términos y razón de gradientes en un CSV aparte** (`train_aux_steps.csv`): no cambies el CSV de pasos existente, que leen otras herramientas.
- **Razón de gradientes:** cada N pasos, ‖∇ L_difusión‖ / ‖∇ (w · (λ_full · L_full + λ_fg · L_fg))‖ respecto de los parámetros de `rgb_encoder`, con `torch.autograd.grad(..., retain_graph=True)` antes de `backward`. Si choca con `torch.compile`, documéntalo y usa `--no_compile` en esa medición.
- **`training_meta.json` y `config.json`:** registran todos los campos nuevos. Solo se agregan claves; `--resume` sigue funcionando.

## Pruebas: `tests/test_state_conditioning_aux.py`, más la regresión del paso 0
1. Regresión e125 y v7 contra el npz: (a) a (e).
2. Formas y `global_cond_dim` (144, 128, 146), y paso forward/backward finito en cada modo.
3. El dropout solo actúa en entrenamiento (en evaluación el indicador vale 1); la fracción enmascarada en entrenamiento se acerca a p; `state_mask_at_inference` funciona.
4. El CUDA Graph da lo mismo que eager en cada modo y con la máscara, si hay CUDA.
5. Chamfer sintético:
   - conjuntos iguales dan 0;
   - un desplazamiento conocido da el valor esperado;
   - agregar puntos inválidos basura no cambia nada;
   - los cuadros con menos del mínimo se excluyen.
6. Alineación del recorte: un marcador en (u, v) aparece en (v − i, u − j); los puntos fuera del recorte se enmascaran; con la misma semilla, el recorte nuevo es idéntico al de `RandomCrop`.
7. Un `config.json` viejo, sin los campos, carga como `full`; el config nuevo sobrevive guardar y cargar con `save_pretrained`/`from_pretrained`, con el decodificador.
8. Dataset con un zarr sintético y su sidecar: claves y formas; una huella distinta da error.
9. `dppo_adapter` usa la misma condición.
10. La suite completa `pytest tests -q`: reporta qué pasa, qué falla y qué se omite, con el motivo.

## Pruebas de humo en la GPU (en secuencia; nada más pesado corriendo; un entrenamiento a la vez)
Datos: la copia congelada `datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr` y, para 5a, el sidecar real si ya existe (si no, espera a que exista; no uses el sintético para medir).

Receta base:
```
--epoch 1 --steps_per_epoch 300 --batch_size 64 --num_workers 6 --prefetch_factor 2 --max_rss_gb 12 --val_ratio 0.1 --action_representation relative_ee --color_jitter
```
Evaluación y checkpoints mínimos (las banderas que lo permitan); salida en `visuomotor_core/outputs/smoke_f0/<modo>`.

Configuraciones:
- R0 (full, como hoy);
- R1 (none);
- R2 (dropout de z, p 0,5);
- R1 + 5a (all, 1024 y 512);
- R1 + 5a current;
- R1 + 5a con 512 y 256.

Mide en cada una:
- pasos/s, sin los primeros 50 pasos ni la compilación;
- VRAM pico;
- RAM del proceso;
- pérdida finita;
- en 5a, los términos y la distancia en mm al final.

**Medición de λ:**
- R1 + 5a (all, 1024 y 512) con `--aux_warmup_steps 0`, `--steps_per_epoch 2000` y `--aux_grad_ratio_every 50`;
- reporta la razón de gradientes (mediana y rango intercuartil de los últimos 1000 pasos) y su evolución.

Al final, borra los checkpoints de `smoke_f0` y conserva los CSV, los logs y `training_meta.json` como registro.

## Reporta
- archivos cambiados y nuevos;
- el diff resumido de `diffusion_policy.py`;
- la regresión con las diferencias máximas;
- el resultado de pytest completo;
- la tabla de humo;
- la razón de gradientes;
- anomalías.

Sin interpretar ni recomendar.
