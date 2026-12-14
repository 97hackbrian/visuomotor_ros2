---
name: train-visuomotor-models
description: Protocolo para entrenar los modelos T de Diffusion Policy (generalización de altura con el dataset v8+v9+Free-Drive) en cualquier equipo con GPU NVIDIA, con conda o con el contenedor Docker. Comprueba el repo, los datos, la GPU, la RAM y el disco; muestra el plan con los argumentos exactos de cada T y pide el OK; lanza con tools/train_with_monitor.sh (desacoplado, tmux con monitor, sin suspender), reanuda corridas pausadas (T6), corre varias a la vez si la RAM alcanza y espera con un solo aviso al final. No elige la época final ni hace git sin pedido. Usar cuando el usuario quiera entrenar, reanudar, pausar o revisar un entrenamiento T. Argumentos clave=valor: runs, runtime, concurrent, epochs, aux_lambda, num_workers, check_only.
---

# Skill: entrenar los modelos T (v0.2, 2026-12-11; probada en el equipo de escritorio)

> **Estado:** escrita para el equipo de escritorio (i9-13900K, RTX 4090 24 GB, 64 GB de RAM, Ubuntu 24.04, driver 580).
> El modo conda de `train_with_monitor.sh` se probó en el portátil (lanzar, monitor, `--resume`). Tras el primer uso:
> anotar en §9 lo que falló, corregir los pasos y subir la versión.

## 0. Argumentos

| Argumento | Por defecto | Valores |
|---|---|---|
| `runs` | `T6` | lista separada por comas de la tabla §3 (p. ej. `T6,T4`) |
| `runtime` | `conda` | `conda` = entorno `visuomotor_train` en el host; `docker` = contenedor `visuomotor_ros2` |
| `concurrent` | `1` | corridas a la vez: 1 en un equipo de 31 GB; hasta 3 con 64 GB (§5) |
| `epochs` | `150` | épocas de las corridas NUEVAS (T6 reanuda con las suyas) |
| `aux_lambda` | sin valor | λ de 5a para T2/T7 (`--aux_lambda_full` y `--aux_lambda_fg`); obligatorio para lanzar T2/T7 |
| `num_workers` | `6` | workers del DataLoader de las corridas nuevas (no cambia los resultados) |
| `check_only` | `no` | `yes` = solo §2 y el plan, sin lanzar |

Si el usuario escribe en lenguaje natural, se interpreta. Antes de lanzar se muestra el plan completo y se espera su OK.

## 1. Reglas (no negociables)

- **No lanzar nada sin el OK del usuario al plan** (§4). Ni git (`pull`, `commit`, `push`) sin su pedido.
- **Datos:** `06b`, `_geom` y las listas de validación son funcionales: nunca se modifican, mueven ni borran
  (AGENTS §2.3). Congelar `_geom` (renombrarlo con fecha y dejarlo de solo lectura) solo con el OK del usuario.
- **Una corrida por nombre.** Nunca reutilizar la carpeta de una corrida existente salvo con `--resume`.
- **No elegir la época final ni desplegar:** eso se decide después, por comportamiento (§7).
- **`experiments/experiments.db` cambia con cada entrenamiento** y está en git. Si se entrena en dos equipos, no
  hacer commit de ese archivo sin coordinar (conflicto binario); avisar al usuario.
- **Esperas largas:** una sola espera en segundo plano que avise al terminar o fallar (§6). Nada de monitores que
  despierten al agente en cada evaluación: el usuario mira tmux.
- Nunca tocar el robot ni la Jetson desde esta skill.

## 2. Comprobaciones (solo lectura)

Desde la raíz del repo (`R`):

```bash
git log --oneline -1 && git status --short | head            # el usuario hizo git pull; anotar el commit
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv   # driver >= 580 (torch 2.14 + CUDA 13.0)
free -g; nproc; df -h "$R" /                                   # RAM, CPU y disco
ls -d datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr datasets/demonstrations_real_v8v9fd_xarm5_geom.zarr \
      datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06_val_episodes.json
pgrep -af "[t]rain.py" || echo "nada entrena"
```

- **Datos:** si vinieron del disco WD, confirmar que se verificaron (sha256 y conteos de `CONTEOS.txt`: 672 848
  archivos en `06b` y 1 831 857 en `_geom`). Si falta `_geom`, T2/T7 no se pueden lanzar.
- **Runtime conda:** `conda env list | grep visuomotor_train`; si no existe:
  `conda env create -f visuomotor_core/environment_train.yml` (~10 min, ~6,5 GB). Probar:
  `conda run -n visuomotor_train python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
- **Runtime docker:** `docker ps` debe mostrar `visuomotor_ros2`; si no existe:
  `docker compose -f docker/dev/docker-compose.yml up -d --build` (imagen grande: ROS Jazzy desktop-full + MoveIt).
- **Disco:** cada T completo deja ~4–4,5 GB de checkpoints (`--save_every 5`). Si el disco del repo no alcanza para
  todas las corridas del plan, decirlo y proponer opciones (menos corridas a la vez, `--save_every 10`, otra
  partición); no decidir solo.

## 3. Catálogo de corridas

Todas sobre el dataset v8 + v9 + Free-Drive (469 demos, 165 978 cuadros; v9 con +0,104 m en z en `06b`), con la
misma lista de validación (48 demos) para poder compararlas. Plan: `docs/plans/plan_generalizacion_altura.md`.

**Receta base** (la de T3/T6; las rutas `/ros/...` sirven para los dos runtimes):

```
--root /ros/datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr --epoch <epochs> --batch_size 64
--num_workers <num_workers> --prefetch_factor 2 --max_rss_gb 12 --save_every 5 --eval_every 5 --plot_freq 0
--val_episodes_file /ros/datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06_val_episodes.json
--action_representation relative_ee --color_jitter
```

| T | Qué es | Nombre de la corrida | Argumentos además de la base | Estado |
|---|---|---|---|---|
| T1 | R1, sin estado | `train_real_v8v9fd_R1_relative_ee_e150` | `--state_conditioning none` (sobre `_2026-12-06.zarr`) | detenida en la época 80 (estancada); época elegida e35 |
| T3 | R2, dropout de z | `train_real_v8v9fd_R2_relative_ee_e180` | `--state_conditioning dropout --state_dropout_dims 2 --state_dropout_p 0.5` | terminada; época elegida e35 |
| **T6** | R2 + 5b (nube de puntos como entrada) | `train_real_v8v9fd_R2_5b_relative_ee_e150` | los de T3 + `--point_cloud_input` | terminada (150/150, 2026-12-11); época elegida e40 |
| **T2** | R1 + 5a (geometría auxiliar) | `train_real_v8v9fd_R1_5a_relative_ee_e<epochs>` | `--state_conditioning none --aux_geometry_root /ros/datasets/demonstrations_real_v8v9fd_xarm5_geom.zarr --aux_lambda_full <λ> --aux_lambda_fg <λ> --aux_grad_ratio_every 1000` | detenida por el cuelgue (e110; checkpoint e100); época elegida e30, λ 0,35 |
| **T4** | R0, estado completo | `train_real_v8v9fd_R0_relative_ee_e<epochs>` | `--state_conditioning full` | terminada (150/150, 2026-12-11); época elegida e40 |
| T5 | R1 + 5b | `train_real_v8v9fd_R1_5b_relative_ee_e<epochs>` | `--state_conditioning none --point_cloud_input` | terminada (150/150, 2026-12-11); época elegida e40 |
| T7 | R0 + 5a | `train_real_v8v9fd_R0_5a_relative_ee_e<epochs>` | `--state_conditioning full` + los de 5a de T2 | detenida por el cuelgue (e115; checkpoint e110); época elegida e30, λ 0,35 |

Notas: λ = 0,5 (por defecto) hizo dominar la pérdida auxiliar ~8 veces en la prueba de 5a (plan §8.5). T6 reanuda con
los argumentos de su `.launch` (no se cambian).

## 4. Plan y confirmación

Mostrar al usuario, en una tabla: cada corrida con su nombre, argumentos completos, orden de lanzamiento, cuántas a la
vez, el disco que quedará y la hora estimada de fin (tras §5, con la velocidad medida). Esperar el OK.

## 5. Lanzar

```bash
export TRAIN_RUNTIME=conda          # o docker
# Reanudar T6:
TRAIN_TMUX_SESSION=train_real_v8v9fd_R2_5b_relative_ee_e150 tools/train_with_monitor.sh train_real_v8v9fd_R2_5b_relative_ee_e150 --resume
# Corrida nueva (la 2.ª y siguientes a la vez, con TRAIN_ALLOW_CONCURRENT=1):
TRAIN_ALLOW_CONCURRENT=1 TRAIN_TMUX_SESSION=<run> tools/train_with_monitor.sh <run> -- <base> <argumentos del T>
```

- El script guarda los argumentos en `visuomotor_core/outputs/<run>.launch`, escribe `<run>/README.md`, lanza
  desacoplado (sobrevive al agente y a la terminal) y abre la sesión tmux `<run>` con monitor, log y bloqueo de
  suspensión. Con conda cambia `/ros/` por la ruta del repo al lanzar; al reanudar con conda una corrida lanzada en el
  contenedor, `train.py` compara `dataset_path` y `aux_geometry_root` por nombre de `.zarr` (`adb1039`).
- **Varias a la vez:** lanzar la primera, esperar ~10 min y leer en el monitor la velocidad (pasos/s) y la RAM de
  `train.py`. Agregar la siguiente solo si la RAM total queda < ~70 % y la GPU no estaba ya al 100 %; comparar el
  rendimiento total (suma de pasos/s × batch) antes y después y quitar la última si no mejora. Referencia del
  portátil (RTX 4060 Laptop): ~5,3 pasos/s, ~10 GB de RAM por corrida, 19–21 h por T. En la 4090 se esperan
  ~4–5 h por T.
- La primera época tarda más: `torch.compile` compila 1–2 min al empezar.
- Mostrar al usuario: `tmux attach -t <run>` (`Ctrl-b n/p` cambia de ventana, `Ctrl-b d` sale sin detener nada).

## 6. Esperar y vigilar (sin gastar en sondeos)

- Una sola espera en segundo plano por tanda, que avise al terminar o si el proceso muere:
  `until ! pgrep -f "[t]rain.py.*<run>" >/dev/null; do sleep 300; done; tail -5 visuomotor_core/outputs/<run>.stdout`
- Estado puntual cuando el usuario lo pida:
  `<python> tools/training_monitor.py --run-dir visuomotor_core/outputs/<run> --once --tz-offset "$(date +%z)"`
  (`<python>` = el del entorno conda, o `docker exec -u 1000 -w /ros visuomotor_ros2 python3`).
- **Parar limpio** (termina la época, guarda estado y modelo): `touch visuomotor_core/outputs/<run>/STOP`.
- **Reanudar:** `tools/train_with_monitor.sh <run> --resume` (borra el `STOP`).
- **Guardia de RAM:** si `train.py` supera `--max_rss_gb`, guarda el estado y se detiene: reanudar con menos
  corridas a la vez.

## 7. Al terminar

- Resumen por corrida: épocas, horas, mejor ADE/FDE de validación y mejor F1 del done (`eval_metrics.csv`), y
  comparación con T1/T3 en la misma lista de validación.
- **La época no se elige por la pérdida** (AGENTS §6.22): validación contra velocidad constante, F1 del done,
  ablación de imagen y reproducción de la ruta de la Jetson (AGENTS §7, comandos 18, 19, 51 y 52). Proponer
  candidatas; decide el usuario.
- Para probar en el robot, los checkpoints elegidos (`checkpoints/epoch_N`, ~110 MB) se llevan al portátil, que
  maneja la Jetson (`lab.sh model-push`, skill `xarm5-real-robot-trials`).
- Registro (skill `update-knowledge`, paso 0): `.agents/STATE.md` §1 (qué corre, qué terminó) y conocimiento 23.
  Commit solo con pedido del usuario (ojo con `experiments.db`, §1).

## 8. Si algo falla

| Síntoma | Causa probable | Acción |
|---|---|---|
| `torch.cuda.is_available()` = False | driver < 580 o sin GPU en el contenedor | actualizar el driver; con docker, NVIDIA Container Toolkit |
| `ImportError: pyarrow requires NumPy 2.0` | pyarrow ≥ 26 | `pip install pyarrow==25.0.1` (ya fijado en el entorno) |
| `ERROR: ya hay otro entrenamiento corriendo` | regla de uno a la vez | `TRAIN_ALLOW_CONCURRENT=1` si §5 lo permite |
| `ERROR: <run> ya existe` | nombre repetido | otro nombre, o `--resume` si es la misma corrida |
| el entrenamiento se corta al inicio | ver `visuomotor_core/outputs/<run>.stdout` | rutas de datos, RAM, disco |
| `No space left on device` | checkpoints | `STOP`, liberar espacio con el OK del usuario, `--resume` |
| DataLoader lento (GPU < 80 %) | pocos workers | subir `num_workers` en corridas NUEVAS (no cambia resultados) |

## 9. Bitácora

- **2026-12-11, v0.1:** escrita. `train_with_monitor.sh` ganó `TRAIN_RUNTIME=conda` (probado en el portátil: lanzar con
  rutas `/ros/...`, monitor, bloqueo de suspensión y `--resume`). Datos llevados al escritorio en el disco WD
  (`/mnt/wdc/backup_bc/train_dec_v1`, con `LEEME.md`). Primer uso esperado: reanudar T6 y lanzar T4; T2 cuando el
  usuario fije λ.
- **2026-12-11, v0.2:** probada en el escritorio (RTX 4090, 62 GiB RAM) completando T6 (`--resume`), T4 y T5 en simultáneo (150 épocas c/u, `--save_every 10` → 2,2–2,3 GB por corrida). Hallazgo corregido en `visuomotor_core/train.py`: al reanudar con `TRAIN_RUNTIME=conda` una corrida iniciada en Docker (`/ros/datasets/...`), la validación de `--resume` fallaba por ruta absoluta distinta en `dataset_path` (resuelto comparando el nombre del `.zarr`). Rendimiento medido en la 4090: ~20,3 pasos/s (1 corrida), ~26,7 pasos/s (2 corridas) y ~27,0 pasos/s (3 corridas, 9,0 c/u, 10,6 GB VRAM, 24 GiB RAM).
- **2026-12-12, v0.3:** T7 falló 2 de 2 en los humos de λ con el DataLoader por fork (SIGSEGV de un worker en el paso 2103; otra corrida desapareció sin mensaje al entrar en la evaluación). Cuatro pruebas de estrés de 2 épocas (control, sin sidecar, Blosc sin hilos, `pin_memory=False`) pasaron todas: no aislaron culpable, y el journal/cores no eran accesibles. Corrección probada y aplicada (commit `637491a`): `multiprocessing_context=("spawn" if num_workers > 0 else None)` en el DataLoader de `train.py` y en los dos de `evaluation.py`; con spawn el humo de T7 pasó 2 de 2 con la evaluación incluida. No cambia números. `tests/test_evaluation_baselines.py` 5/5 con unittest (pytest no está en el conda). λ de 5a = **0,35** por la regla del plan §8.5 (T2 0,1039; T7c+T7d 0,0706; el humo T7 caído, 0,0974, no entra). Lanzadas T2 y T7 juntas en la 4090 con la receta de 150 épocas y el calentamiento por defecto de 12 000 pasos. El primer intento (14:36) llevaba por error `--aux_warmup_steps 0` (valor solo del humo de `grad_ratio`); se detuvo a las 14:47 con `STOP` (T2 época 3, T7 época 2), se borraron sus salidas parciales y se relanzó a las 14:48 sin el flag. Registro: `experiments/replay_v8v9fd_T2_T7/README.md` y conocimiento 23 §11.
- **2026-12-14, v0.4:** T2 y T7 quedaron sin reanudar por el cuelgue del 2026-12-12 noche (T2 en la época 110 con
  checkpoint hasta e100; T7 en la 110 con e110). Épocas elegidas con la reproducción de la ruta de la Jetson (48 demos,
  auto-stop 0,60 × 5, semilla 0 en los 21 checkpoints y semillas 1 y 2 en las ganadoras): **T2 e30** (fallas 10/11/14) y
  **T7 e30** (8/7/9, el mejor de los T). El escritorio resultó inestable con 2 replays en paralelo (16 de 21 murieron con
  SIGSEGV/SIGILL): es un i9-13900K, la familia con degradación de Raptor Lake; el workaround que completa es un replay a
  la vez, 1 hilo de BLAS/OpenMP y `taskset -c 16-31` (núcleos E). **Antes de volver a lanzar varios entrenamientos a la
  vez, revisar el CPU (BIOS/Intel Default Settings o RMA).** Carpetas completas de T2/T7 archivadas en
  `/mnt/wdc/backup_bc/train_dec_v1/runs/` (sha256 y `tar -df` OK, `archivo.log`) y paquetes
  `deploy_bundles/{T2_e30,T7_e30,T4_e40,T5_e40,T6_e40}` con `SHA256SUMS` verificado, para `lab.sh model-push`.
