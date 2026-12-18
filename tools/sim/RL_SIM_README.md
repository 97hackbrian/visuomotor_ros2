# Fine-tuning RL (DPPO) en simulación headless: lanzar y supervisar

Todo se maneja desde el HOST con `tools/sim/rl_sim_session.sh`; Python y ROS corren en el contenedor
`visuomotor_ros2` (usuario 1000, `ROS_DOMAIN_ID=42`, `ROS_LOCALHOST_ONLY=1`, CycloneDDS).

## Lanzar

```bash
tools/sim/rl_sim_session.sh up --run rl_v1 --iterations 5 --seed 1 [--regions ARCHIVO] [--dry-run]
```

Crea la sesión tmux `rl_sim` (otro nombre con `RL_TMUX_SESSION`) con las ventanas:

| ventana   | qué hace |
|-----------|----------|
| `sim`     | Isaac Sim headless + pila cartesiana (`run_headless_system.sh sim-only`). `--no-sim` si ya corre. |
| `train`   | `ros2 launch visuomotor_ros2 rl_training.launch.py ...`; salida a pantalla y a `<run>/train.log` |
| `monitor` | `rl_monitor.py`: dibuja el panel de imagen |
| `status`  | cada 30 s: `rl_status.py`, `nvidia-smi` y `free -m` |

Antes de entrenar espera a que `/joint_states` publique (`RL_WAIT_SIM_S`, 300 s). Si el run ya existe y no se
pasa `--resume`, se detiene (no se sobrescriben corridas). El hash de git se calcula en el host (`-dirty` si
hay cambios). `--dry-run` imprime los comandos sin ejecutarlos.

## Cámara de la simulación y la base v7

- **Qué cambia:** `headless_autorun.py` (en `robo_imitate`) fuerza por defecto todos los RenderProduct y nodos con
  `inputs:width/height` a 256x256. La base v7 se grabó con la GUI a la resolución nativa del stage (1280x720) y el
  recolector la redujo a 256x256 con `cv2.INTER_AREA`: con 256x256 directo cambian el campo visual y la proporción.
- **Cómo se elige:** variable `CAMERA_RESOLUTION` = `256x256` (defecto de `run_headless_system.sh`), `native` (no toca la
  resolución) o `WxH` (p. ej. `640x360`). `rl_sim_session.sh up` usa `native` si no se define, la pasa al lanzador y la
  anota en `<run>/camera_resolution.txt` (la muestra `status`). `headless_autorun.py` imprime, por cada cámara
  encontrada, su ruta y resolución original/nueva. El entorno reduce con `image_resize_interpolation` (`area` en
  `rl_training_params.yaml`; `linear` es el comportamiento anterior).
- **Evaluación de la base:** exige `native` + `area` (las condiciones de v7); con `256x256` la base no va hacia la herramienta.

## Supervisar

```bash
feh -R 5 visuomotor_core/outputs/<run>/monitor/latest.png   # imagen, se recarga cada 5 s
tmux attach -t rl_sim                                       # Ctrl-b d sale sin detener nada
tools/sim/rl_sim_session.sh status --run <run>              # resumen de una vez
```

El panel (`latest.png`, cada 10 s, escritura atómica):

- Franja superior: iteración N/total, fase (rollout/update/reset), episodio y sus pasos, región de aparición,
  éxito de los últimos 50, hora estimada de fin.
- Izquierda: último cuadro de la cámara con su edad.
- Derecha: éxito de entrenamiento por episodio (media móvil 20 y 50); largo de episodio por resultado; approx_kl y
  clipfrac por iteración; pérdidas policy/critic/bc.
- Banda roja: `NO CAMERA FRAMES` (sin cuadros hace más de 30 s) o `TRAINING STALLED?` (los CSV no cambian en más de
  3 veces el tiempo medio de iteración).
- Resultados de episodio (letras): S éxito, T límite de tiempo, D objeto caído, W fuera del espacio de trabajo,
  X timeout de simulación.

## Varios entornos

Una instancia de Isaac Sim por dominio DDS (`run_headless_system.sh ... --instances N` usa los dominios 42..42+N-1) y
un solo proceso de entrenamiento: el nodo crea por dominio un contexto rclpy, un nodo, un executor y un
`GymROS2Env` (`multi_domain_envs.py`). El nodo principal, el monitor y las métricas siguen en el primer dominio.

```bash
tools/sim/rl_sim_session.sh up --run rl_v2 --instances 2 --iterations 100   # levanta 2 Isaac (42, 43) y el entrenamiento
tools/sim/rl_sim_session.sh up --run rl_v2 --instances 2 --no-sim           # si las 2 instancias ya corren
# a mano: ros2 launch visuomotor_ros2 rl_training.launch.py env_domain_ids:=42,43 ...
```

### En Docker rootless (`practicas-Disc`, RTX 4090)

Tanto Isaac Sim (`isaac-sim-6.0-x11`) como `visuomotor_ros2` (`docker/dev/compose.yaml` +
`docker/dev/compose.rootless.yaml`) corren en el mismo daemon rootless (`network_mode: host`,
`VISUOMOTOR_DDS_PROFILE=rootless`). `run_headless_system.sh`, `rl_sim_session.sh` y
`eval_sharded.sh` detectan rootless y omiten `-u 1000` (en rootless el UID 0 del contenedor
se mapea al usuario del host). Pasar `ISAAC_CONTAINER=isaac-sim-6.0-x11`:

```bash
# Probar DDS con N=2 instancias (dominios 42 y 43, ROS_LOCALHOST_ONLY=1, CycloneDDS):
ISAAC_CONTAINER=isaac-sim-6.0-x11 CAMERA_RESOLUTION=native \
    ./tools/sim/run_headless_system.sh sim-only --instances 2

# Desde el único contenedor visuomotor_ros2, verificar /clock y /rgb en cada dominio:
for d in 42 43; do
  docker exec visuomotor_ros2 bash -c \
    "source /opt/ros/jazzy/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$d && timeout 6 ros2 topic hz /clock && timeout 7 ros2 topic hz /rgb"
done

# Lanzar sesión RL con N=2 en rootless:
ISAAC_CONTAINER=isaac-sim-6.0-x11 tools/sim/rl_sim_session.sh up --run rl_v2 --instances 2 --iterations 100
```

Verificado el 2026-12-17 con `object_picking.usda` (`/clock` 28,0 / 27,4 Hz, `/rgb` 19,4 / 19,4 Hz
a 1280×720, dominio 44 aislado, 8,7 GiB / 24,6 GiB VRAM; ver `docker/isaac/README_DOCKER_ROOTLESS.md` §2.1).
Para `new_world_3.usda` se requiere además `/isaac-sim/husky_standalone_5/` dentro del contenedor de Isaac.

- Elegir N: cada instancia headless usa ~2,4 GB de VRAM y su propia RAM (Kit + ROS); el entrenamiento suma el modelo
  y el buffer en la misma GPU. Con 8 GB de VRAM caben 2 instancias con holgura; 3 solo si `nvidia-smi` deja margen
  tras el modelo. Medir con `rl_sim_session.sh up ... --instances N` y mirar la ventana `status` (VRAM y `free -m`).
- `n_steps_per_iteration` son macro-pasos POR ENTORNO: muestras por iteración = `n_steps_per_iteration x N`. Con N=2
  y 400 se obtienen 800 por iteración (bajar a 200 para mantener 400 muestras con la mitad de tiempo de pared).
- `rl_episodes.csv` conserva sus columnas; `env_id` es el índice del entorno (0 = primer dominio) y los
  `episode_id` son únicos. `live_status.json` trae un bloque `envs` (uno por entorno, con su dominio) y, arriba,
  los campos del entorno 0. Las métricas de rqt_plot (`/rl/metrics/*` por sub-paso) salen solo del entorno 0.
- Cada entorno usa su propio muestreador de poses (semilla `spawn_seed + 1000*k`, mismos YAML de regiones); en
  `rl_state.pt` se guardan como lista (con 1 entorno, el dict de siempre). Reanudar con otro N descarta o deja
  sin estado los muestreadores sobrantes o faltantes (aviso en el log).
- Si un entorno queda caído (reset fallido dos veces o `sim_timeout` repetidos) se guarda `last/` y el proceso
  sale con código 1, como con un entorno.

### Evaluación en paralelo

```bash
tools/sim/eval_sharded.sh --out-dir experiments/rl_sim_v2/eval1 --instances 2 \
    --models base=/ros/visuomotor_core/outputs/train_500_dataV7_fixed,rl=/ros/visuomotor_core/outputs/<run>/last \
    --poses experiments/rl_sim_v2/eval_poses.json --split test      # --dry-run solo imprime
```

Lanza un `eval_policies_sim.py` por dominio (`--shard k --num-shards N --instance-id <dominio>`, con
`ROS_DOMAIN_ID` del dominio), cada uno con su `eval_d<dominio>.csv` y `.log`, y al final une los CSV en
`eval_episodes.csv` con `merge_eval_csv.py` (columnas en el orden del primer archivo y las nuevas al final, vacías si faltan; una clave `(model_id, pose_set, pose_id, seed)`
repetida e idéntica se descarta; si difiere, falla). Es reanudable: repetir el comando continúa cada shard.

### Mismo N de instancias en entrenamiento y evaluación

Regla: el número N de instancias de Isaac Sim que corren a la vez en la máquina debe ser el mismo en el
entrenamiento RL y en la evaluación final (y en la misma máquina). Motivo: la simulación no se pausa mientras la
política infiere, así que la demora en tiempo simulado = inferencia de pared × RTF, y ambos cambian con N y con la
máquina. Cómo se aplica:

- `eval_policies_sim.py` exige `--n-sim-instances K` (salvo `--dry-run`) y lo guarda en la columna
  `n_sim_instances` del CSV (schema 2) y, con `gpu_name`, en `<stem>_env_config.json`. Un CSV de schema 1 no se
  reanuda: usar otro `--out-csv` y unir con `merge_eval_csv.py`. `eval_sharded.sh` pone `--n-sim-instances` = `--instances`.
- `rl_train_node.py` escribe `n_sim_instances` en `run_config.json`.
- `analyze_rl_eval.py` falla si los modelos no comparten una sola condición (host, n conocido); `--train-run
  MODEL_ID=DIR` (repetible) compara con el N de `DIR/run_config.json`. `--allow-mixed-conditions` sigue, con una
  advertencia visible en `summary.md` y `summary.json`.

```bash
python3 tools/sim/eval_policies_sim.py --models base=<dir>,rl=<dir> --poses experiments/rl_sim_v2/eval_poses.json \
    --split test --n-sim-instances 2 --out-csv experiments/rl_sim_v2/eval1/eval_episodes.csv
python3 tools/sim/analyze_rl_eval.py --csv experiments/rl_sim_v2/eval1/eval_episodes.csv --out-dir <dir> \
    --train-run rl=visuomotor_core/outputs/<run>
```

## Detener y reanudar

```bash
tools/sim/rl_sim_session.sh stop-train --run <run> [--wait 600]  # crea STOP: termina al acabar la iteración en curso
tools/sim/rl_sim_session.sh down --run <run> [--yes]             # stop-train + run_headless_system.sh stop + cierra tmux
tools/sim/rl_sim_session.sh up --run <run> --resume --iterations N
```

## Archivos (en `visuomotor_core/outputs/<run>/`)

`rl_iterations.csv`, `rl_episodes.csv`, `live_status.json` (cada ~2 s), `run_config.json`, `train.log`, `STOP`,
`last/`, `checkpoints/iter_N/` (los escribe el nodo RL) y `monitor/` (`latest.png`, `status.json`,
`history/<fecha>_it<N>.png` cada 10 min).

`rl_status.py --run-dir DIR [--json] [--tz-offset +0100]` se puede usar suelto (sin ROS). Las pruebas están en
`tests/test_rl_monitor_tools.py`.

## Sonda de visibilidad (`probe_spawn_feasibility.py visibility|validate-poses`)

La visibilidad se mide en la vista de la política (256x256 con `image_resize_interpolation` del entorno, columna/campo `image_source`); las calibraciones y CSV anteriores al 2026-12-17 (cámara 256 cruda) no valen: el script los rechaza y pide `--recalibrate` o un `--out-dir`/`--out-csv` nuevo.

## Comprobación de apoyo del objeto tras el respawn (`spawn_check`)

Con `|yaw|` alto cerca del borde lateral o de la base, la herramienta cae al suelo (dz ~ -0,40 m) o queda inclinada.
Sin comprobación, esa pose caída se registraba como `initial_obj_pos` y corría un episodio imposible.

- **Qué comprueba** (`check_spawn_rest` en `visuomotor_ros2/env_logic.py`, sin ROS): tras asentar el objeto, con la pose TF en
  `link_base`, `dz = z - spawn_rest_z_m` y la inclinación (ángulo entre la vertical vista desde el objeto, referencia contra
  medida; no depende del yaw). Acepta si `|dz| <= spawn_tolerance_z` (0,01 m) e `inclinación <= spawn_check_max_tilt_deg`
  (5 grados, los mismos de la validación de poses). Motivos: `ok`, `fell`, `raised`, `tilted`.
- **Parámetros** (`rl_training_params.yaml`): `spawn_check_enabled` (en código, `false`), `spawn_rest_z_m` (0,013667),
  `spawn_rest_quat_xyzw`, `spawn_tolerance_z`, `spawn_check_max_tilt_deg`, `spawn_check_max_retries` (5).
  `spawn_tolerance_xy` no se usa (el entorno no tiene la transformación mundo -> link_base).
- **Origen de z_rest y q_ref:** `experiments/rl_sim_v2/feasibility/2026-12-17/world_to_link_base.json` (`z_rest`, `q_ref`),
  medidos el 2026-12-17.
- **Entrenamiento** (pose aleatoria): se avisa, se genera una pose nueva y se repite respawn + asentamiento + confirmación,
  sin volver a HOME, hasta `spawn_check_max_retries`; agotados, `SpawnInvalidError`, que `reset_with_retry` convierte en
  `SimDownError` (como una falla de reset del simulador). `rl_episodes.csv` lleva `spawn_rejections` al final
  (`schema_version` 3; un CSV con encabezado viejo no se puede reanudar y da error claro).
- **Evaluación** (`options["spawn_pose"]`): se repite UNA vez la misma pose; si sigue mal, `eval_policies_sim.py` escribe
  la fila con `outcome = spawn_invalid`, `success = 0`, y sigue con la siguiente pose. `analyze_rl_eval.py` excluye
  esos episodios igual que `sim_timeout` (conteo por modelo en el resumen; la pose sale del pareo).
- **`info` del reset:** `spawn_rejections`, `spawn_dz_m`, `spawn_tilt_deg`, `spawn_check` (`ok`, `disabled`, `no_pose`).

## Cortes de energía

- **Cada iteración** se guarda `last/` (export + `rl_state.pt`): se escribe en `last.tmp`, se hace fsync de cada archivo y de los directorios, se renombra (`last` -> `last.old`, `last.tmp` -> `last`), se hace fsync del directorio padre y solo entonces se borra `last.old`.
- **Cada 10 iteraciones** (`save_state_every_iterations`) se guarda `checkpoints/iter_N` con `rl_state.pt` (~396 MB c/u; 300 iteraciones = 30 copias, ~12 GB), también con fsync.
- **Los CSV** (`rl_episodes.csv`, `rl_iterations.csv`, `eval_episodes.csv`, el CSV sombra) hacen flush + fsync tras cada fila.
- **Orden de recuperación** con `resume:=true`: `last/` -> `last.old/` -> `checkpoints/iter_N` más alto con `rl_state.pt`. Si uno no existe o `torch.load` falla, se pasa al siguiente con un warning que dice cuál se usó. Sin ninguno, error. Los CSV se recortan a la iteración cargada (copia `.pre_resume_<fecha>.csv`).
- **Última línea truncada** de un CSV (sin salto de línea final o con menos campos que el encabezado): se descarta con warning y se reescribe el archivo, con copia `.pre_repair_<fecha>.csv`. Aplica al reanudar el entrenamiento y a `load_done_keys` del evaluador (al relanzarlo con el mismo `--out-csv`).
- **Reanudar:** relanzar el mismo comando con `resume:=true` (entrenamiento) o con el mismo `--out-csv` (evaluación).
