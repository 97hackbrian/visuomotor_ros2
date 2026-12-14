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

## 3. Corridas finales (detenidas por el cuelgue)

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

Medida el 2026-12-12 a las 15:08:02, con las dos corridas en marcha (`/tmp/opencode/watch_t2_t7.log`):

| Indicador | Valor |
|---|---|
| `memory.current` del cgroup | 55 GiB |
| `memory.peak` del cgroup | 59 GiB |
| Efectivo (anon + shmem + kernel) | 19 GiB |
| `VmRSS` por proceso | 25 GiB |
| `memory.pressure` some avg10 | 0,00 |

`current` y `peak` del cgroup incluyen el page cache, que es reclamable; el umbral de 55 GiB se aplica al efectivo.
Con 19 GiB efectivos y presión 0,00 no se pausó T7: las dos corridas siguieron en paralelo.

## 5. Mediana de `grad_ratio` en las corridas largas

Sobre `train_aux_steps.csv`, con el mismo criterio que los humos (una muestra cada 1000 pasos) pero desde el paso
**≥ 12 000**, después del calentamiento:

| Corrida | n | Mediana | IQR | p10 | p90 | Máximo |
|---|---|---|---|---|---|---|
| T2 (R1 + 5a) | 242 | 1,0014 | 0,5164 – 1,5225 | 0,2401 | 2,5366 | 6,52 |
| T7 (R0 + 5a) | 253 | 0,8097 | 0,4411 – 1,4908 | 0,2126 | 2,4131 | 5,36 |

Con λ = 0,35 el `grad_ratio` se queda alrededor de 1: el gradiente de la pérdida auxiliar pesa ya lo mismo que el de
difusión. Es el efecto buscado por la regla de λ, que con λ = 0,5 (humos) daba 0,07–0,10.

## 6. Cuelgue de las dos corridas (2026-12-12, noche)

| Corrida | Última época completa | Hora del cuelgue | Último mensaje |
|---|---|---|---|
| T2 | 110 (checkpoint solo hasta e100) | 21:24:23 | eval e110 impresa en el log (ADE 9,1 mm, F1 0,809); después `free(): corrupted unsorted chunks` |
| T7 | 110 (checkpoint e110 guardado) | 21:35:12 | paso 264 844 de 345 450, justo en el límite de la época 115, sin mensaje |

Los dos procesos quedaron en estado `Ssl` sobre `anon_pipe_write`, con 0 % de CPU y GPU, un worker spawn vivo y otro
zombi, y ~6 GiB de VRAM cada uno. El vigilante no los detectó: el proceso seguía vivo y solo tenía un timeout de 13 h,
que saltó a las 04:08 del 2026-12-13. Se mataron con `SIGKILL` por grupo de procesos y se liberó la GPU.

La causa raíz no tiene nombre. T2 apunta a corrupción de heap (el mensaje de glibc) y T7 se cuelga sin mensaje; los
dos ocurren en el límite de época/evaluación, que es donde `evaluation.py` crea los loaders de 2 workers. Spawn evitó
el fallo de los humos, pero no este. No se reanudó: se decidió parar y evaluar lo guardado.

## 7. Estado de los checkpoints y elección de época

Quedaron T2 hasta `epoch_100` (10 checkpoints, e10–e100) y T7 hasta `epoch_110` (11 checkpoints, e10–e110). La
evaluación es la misma de T1/T3 y T4/T5/T6: reproducción offline de las 48 demos de validación con la ruta de la
Jetson (`replay_policy_offline.py --seed 0` en todos los checkpoints, y semillas 1 y 2 en la ganadora). El criterio
pre-registrado no cambia: menos fallas (sin parar + prematuras > 1 s), luego menor error de parada mediano, y
desempate (< 1 mm) por menor p90 y menor error de comando medio. Los resultados están en `summary.md`, `summary.json`
y el §9.

## 8. Inestabilidad del equipo durante las reproducciones (2026-12-14)

La primera tanda lanzó los 21 replays de a dos en paralelo. Solo 5 terminaron (T2 e10, e30, e40, e60 y e70); los otros
16 murieron con `SIGSEGV` (rc=-11) o `SIGILL` (rc=-4), a veces al cargar el modelo y a veces a mitad de un episodio
(T2 e20, por ejemplo, en el episodio 16 de 48). No es un checkpoint roto: el mismo e20 completó al repetirlo solo.

**Diagnóstico:** el equipo es un i9-13900K (24 núcleos, 32 hilos), la familia con la degradación conocida de Raptor
Lake. Los síntomas —`SIGSEGV`/`SIGILL` aleatorios, `free(): corrupted unsorted chunks` en los entrenamientos— son los
de corrupción de memoria, no los de un error de Python. La mitigación está puesta (microcódigo 0x133, BIOS 3201 del
2026-01-15), pero eso no repara una CPU ya degradada. No se pudo leer el log del kernel para confirmar MCE o
segfaults: `bd` no está en `adm` ni en `systemd-journal` y no hay `sudo` no interactivo.

**Workaround para terminar la evaluación:** un replay a la vez, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`MKL_NUM_THREADS=1` y afinidad a los núcleos E (`taskset -c 16-31`). Así completó T2 e20. Los que faltan se corren en
serie con esa configuración, con un reintento por checkpoint; si uno falla dos veces, la tanda se detiene y se
reporta. No se toca el robot ni la Jetson.

**Consecuencia para el resto del proyecto:** este equipo no es fiable para entrenamientos o evaluaciones largas en
paralelo hasta que se revise el CPU (BIOS/Intel Default Settings o RMA). Los resultados offline que se obtengan con el
workaround son válidos solo para las corridas que terminan; conviene repetir la ganadora y comparar antes de usarla
para elegir la época.

## 9. Resultados y épocas elegidas (2026-12-14)

La evaluación terminó completa: semilla 0 en los 21 checkpoints y semillas 1 y 2 en las dos ganadoras. El barrido en
serie del §8 completó los 15 replays que faltaban **a la primera, sin fallos**; la tanda de semillas, 4 de 4. Tabla
completa en `summary.md` / `summary.json`.

**Épocas elegidas: T2 e30 y T7 e30.** Con el criterio pre-registrado (menos fallas → mediana de parada → p90 y error
de comando):

| Modelo, época y semilla | Fallas | Sin parar (v9) | Prematuras | Tardías | Parada si para: mediana / p90 (mm) |
|---|---|---|---|---|---|
| T2 e30 s0 | 10 | 2 (0) | 8 | 7 | 17.4 / 33.7 |
| T2 e30 s1 | 11 | 2 (0) | 9 | 8 | 16.6 / 37.4 |
| T2 e30 s2 | 14 | 4 (1) | 10 | 5 | 18.3 / 37.1 |
| T7 e30 s0 | 8 | 1 (0) | 7 | 6 | 17.4 / 34.4 |
| T7 e30 s1 | 7 | 0 (0) | 7 | 6 | 14.1 / 37.2 |
| T7 e30 s2 | 9 | 1 (0) | 8 | 8 | 17.9 / 37.9 |

Contexto con el mismo criterio y auto-stop 0,60 × 5: T4 e40 = `10 / 11 / 11` fallas, T6 e40 = `11 / 12 / 13`, T5 e40 =
`12 / 11 / 15`; T7 e30 = **`8 / 7 / 9`** es el que menos falla de todos los T en las tres semillas, y T2 e30 = `10 / 11 /
14` empata en la primera con T4.

- **T2:** e30 gana la semilla 0 por **una sola falla** sobre e20 y e10 (10 frente a 11), con mediana de parada algo
  mejor que e20 (17,3 frente a 17,7 mm). En las semillas 1 y 2 queda en 11 y 14: la ventaja es fina y está dentro del
  ruido de la difusión. No se corrieron las semillas de e20/e10 (el protocolo solo las corre en la ganadora), así que
  la elección es la pre-registrada sobre la semilla 0.
- **T7:** e30 gana con margen (8 fallas frente a 10 de e50, e60 y e20, y 12 de las épocas tardías) y se sostiene en 7 y
  9. Es el modelo T con menos fallas y con la mejor mediana de parada de las tres semillas.
- **Offline:** T2 y T7 **no se han probado en el robot**. Tampoco T4/T5/T6. Todo lo de arriba es reproducción de las 48
  demos con *teacher forcing*, auto-stop 0,60 × 5, sin lazo cerrado.

**Archivado (2026-12-14):** las carpetas completas quedaron en `/mnt/wdc/backup_bc/train_dec_v1/runs/`:
`train_real_v8v9fd_R1_5a_relative_ee_e150.tar` (1 971 886 080 B, sha256 `bfdb3999…b44bdc90`) y
`train_real_v8v9fd_R0_5a_relative_ee_e150.tar` (2 112 040 960 B, sha256 `5a8d9fff…c8cfadf`), con `training_state.pt`,
todos los checkpoints, `eval_metrics.csv`, logs y las reproducciones. `tar -df` = COMPARE OK y el sha256 se recomprobó
desde el WD (`SHA256SUMS` de `runs/` y `archivo.log`). Los paquetes para la Jetson están en
`/mnt/wdc/backup_bc/train_dec_v1/deploy_bundles/`: **T2_e30** y **T7_e30** (con su `replay_report.json`), y **T4_e40**,
**T5_e40** y **T6_e40** extraídos de sus `.tar`; cada uno con `SHA256SUMS` verificado y README. T1 e35 y T3 e35 siguen
fuera de este WD: se usaron desde el portátil y su paradero no se resolvió.
