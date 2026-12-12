# T2 (R1+5a) y T7 (R0+5a) sobre 06b: incidente del DataLoader y corridas finales

Fecha: 2026-12-12. Dataset: `datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr` (469 episodios;
**421 train / 48 val** con `_2026-12-06_val_episodes.json`). Geometría auxiliar 5a:
`datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b_geom.zarr`, congelada (`chmod -R a-w`, `.zattrs` legible).
Receta base: la de T3/T6 (`relative_ee`, color jitter, 64×2303 pasos/época). **Nada de esto se ha probado en el
robot**: T2 y T7 son offline.

## 1. Incidente: fork del DataLoader y corrección con spawn

### Síntomas (2026-12-12, humos de λ = 0,5, 1 época con evaluación)

| Humo | Configuración | Resultado |
|---|---|---|
| `smoke_T2_lambda_06b` | sidecar 5a, `pin_memory=True`, fork | completó época y evaluación (ADE val 19,6 mm; done F1 0,503) |
| `smoke_T7_lambda_06b` | ídem, `--state_conditioning full` | el proceso desapareció **sin mensaje** en el paso 2302, justo al entrar en la evaluación |
| `smoke_T7b_lambda_06b` | repetición de T7 | `ERROR: Unexpected segmentation fault encountered in worker.` y `RuntimeError: DataLoader worker (pid 212582) is killed by signal: Segmentation fault.` en `train.py:522` (`loss_val = float(loss.item())`), paso 2103; `training_state.pt` guardado |

El mensaje de T7b es el único diagnóstico textual. La causa raíz **sigue sin nombre**: `bd` no está en
`adm`/`systemd-journal`, `journalctl -k` no abre, no hay `coredumpctl`, `/var/crash` está vacío y `ulimit -c` = 0.

### Pruebas de estrés (dataset 06b, 6 workers, batch 64, 2 épocas = 4606 lotes, `PYTHONFAULTHANDLER=1`)

| Prueba | Configuración | rc | Tiempo | Mensaje |
|---|---|---|---|---|
| Control | sidecar, `pin_memory=True`, Blosc con hilos | 0 | 139,4 s | — |
| 1 | sin sidecar (`aux_root=None`), `pin_memory=True` | 0 | 110,7 s | — |
| 2 | sidecar, `numcodecs.blosc.use_threads = False` | 0 | 141,1 s | — |
| 3 | sidecar, `pin_memory=False` | 0 | 135,6 s | — |

Pre-pruebas de 1 época con el script viejo (sin `del loader; gc.collect()` antes de salir): con `pin_memory=True`
abortaba al terminar con `malloc(): invalid next->prev_inuse (unsorted)` (rc=134, con y sin sidecar); con
`pin_memory=False` salía limpia (rc=0). El aborto es una carrera de **salida** del proceso principal: desaparece con
`del loader + gc.collect()` en 4/4 corridas y ocurre después de guardar todo.

La prueba 2 **no puede afectar a los workers**: en `numcodecs/blosc.pyx` 0.13.1, `_get_use_threads()` devuelve `False`
en cualquier proceso forkeado (`proc.pid != _importer_pid`); los workers ya descomprimían con
`blosc_decompress_ctx(..., 1)`, sin hilos. El flag solo cambia las lecturas del proceso padre.

Las 4 pruebas de estrés **no** llevaban `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS=1` (solo la primera
prueba con el script viejo); y ninguna reproducía el fork de las evaluaciones: `evaluation.py:83` y `:161` crean
loaders de 2 workers **después** de que CUDA y `torch.compile` están calientes, que es donde desapareció T7.

### Corrección aplicada

Commit `637491a` (sin push): `multiprocessing_context=("spawn" if num_workers > 0 else None)` en el DataLoader de
`train.py:235` y en los dos de `evaluation.py`. Con fork, T7 falló 2 de 2; con spawn pasó 2 de 2 (`smoke_T7c_spawn_06b`
y `smoke_T7d_spawn_06b`, ambas con época completa y evaluación: ADE val 18,61 y 18,31 mm; done F1 0,559 y 0,515).
No cambia lo que se calcula: mismos datos, sampler, modelo y pérdida; solo cambia cómo se crean los procesos.
`tests/test_evaluation_baselines.py`: 5/5 OK.

## 2. Elección de λ (regla del plan §8.5)

`grad_ratio` = ‖∇L_dif‖ / ‖∇L_aux‖, medido con λ = 0,5. Ventana: pasos ≥ 1000.

| Humo | n | Mediana | IQR |
|---|---|---|---|
| T2 (su humo) | 27 | **0,1039** | 0,0876 – 0,1354 |
| T7c (spawn) | 27 | 0,0824 | 0,0621 – 0,1092 |
| T7d (spawn) | 27 | 0,0659 | 0,0483 – 0,0902 |
| **T7c + T7d (r_T7)** | **54** | **0,0706** | **0,0559 – 0,1038** |

El humo de T7 que falló dio mediana 0,0974 (IQR 0,0703 – 0,1292) y **no entra en el cálculo**: r_T7 se definió con
T7c/T7d, que son las corridas completas con spawn.

Regla: si r ≥ 0,10 en ambos → λ = 0,5; si no, λ = 0,5 × min(r_T2, r_T7)/0,10, redondeado a la baja a múltiplos de
0,05, con mínimo 0,10.

Cuenta: min(0,1039; 0,0706) = 0,0706 < 0,10 → λ = 0,5 × 0,0706/0,10 = 0,353 → **λ = 0,35** (igual para T2 y T7).

## 3. Corridas finales (en curso)

| Corrida | Estado del modelo | Condición | Argumentos propios |
|---|---|---|---|
| `train_real_v8v9fd_R1_5a_relative_ee_e150` (T2) | R1 (sin estado) + 5a | `none` | `--state_conditioning none` |
| `train_real_v8v9fd_R0_5a_relative_ee_e150` (T7) | R0 (estado completo) + 5a | `full` | `--state_conditioning full` |

Base común: 150 épocas, `--save_every 10 --eval_every 5 --aux_grad_ratio_every 1000`, **sin
`--aux_warmup_steps`** (queda el valor por defecto: el peso auxiliar sube linealmente durante **12 000 pasos**, el
diseño de 5a del plan §8, punto 4), `--aux_lambda_full 0.35 --aux_lambda_fg 0.35`, `--aux_geometry_root
..._06b_geom.zarr`, la lista fija de 48 demos de validación y `--max_rss_gb 12`. Spawn activo (commit `637491a`).

**Relanzamiento (14:48).** El primer intento se lanzó a las 14:36 con `--aux_warmup_steps 0`, un valor que solo valía
para medir la razón de gradientes en el humo con el peso completo. Se detuvo a las 14:47 con `STOP` (T2 en la época 3,
T7 en la 2), se borraron sus salidas parciales (598 MB y 600 MB; `experiments.db` conserva dos registros parciales con
esos nombres) y se relanzó desde cero a las 14:48 sin el flag, con el calentamiento por defecto de 12 000 pasos.

## 4. Memoria tras la primera evaluación (época 5)

Pendiente de la primera evaluación de ambas corridas. Se anotarán `memory.peak`/`memory.current` del cgroup de los
procesos y `/proc/pressure/memory`; si el pico supera 55 GiB o hay presión sostenida, T7 se pausa con `STOP` y se
reanuda con `--resume` cuando termine T2.

## 5. Mediana de `grad_ratio` en las corridas largas

Pendiente al terminar. Se calculará sobre `train_aux_steps.csv` con el mismo criterio que los humos pero desde el
paso **≥ 12 000**, después del calentamiento, con mediana e IQR por corrida.
