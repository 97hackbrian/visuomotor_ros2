# Docker en visuomotor_ros2: índice

Un contenedor por función. Cada uno tiene su receta (Dockerfile y/o compose) en el repo.
Estado de las recetas al 2026-12-17: `docker/isaac/` y `docker/dev/` (`visuomotor_ros2:dev`) construidas y probadas en Docker rootless en `practicas-Disc` (RTX 4090, `colcon build`, pytest y DDS $N=2$ con Isaac Sim); `visuomotor_vo` y Jetson siguen sin recrear aquí (no había cámara ni Jetson).

## Contenedores y recetas

| Contenedor | Máquina | Imagen | Receta | Cómo crearlo | Estado |
|---|---|---|---|---|---|
| `visuomotor_ros2` | PC (GPU NVIDIA) | `osrf/ros:jazzy-desktop-full` (rootful histórico); `visuomotor_ros2:dev` (receta) | `docker/dev/Dockerfile` + `docker/dev/compose.yaml` (+ `compose.rootless.yaml` en rootless) | Rootful: `docker compose -f docker/dev/compose.yaml up -d --build`. Rootless (`practicas-Disc`): `docker compose -f docker/dev/compose.yaml -f docker/dev/compose.rootless.yaml up -d --build` | Receta construida y verificada en rootless (`colcon build`, DDS $N=2$ con `isaac-sim-6.0-x11`, pytest) |
| `visuomotor_vo_active` (cámara, RTAB-Map) | PC | `visuomotor_ros2_vo:jazzy` (congelada, `docker commit` del 2026-11-17); receta: `visuomotor_ros2:dev` | `docker/dev/compose.yaml`, servicio `visuomotor_vo` (perfil `vo`) | Hoy: `tools/hardware/run_vo_container.sh`. Receta: `docker compose -f docker/dev/compose.yaml --profile vo run --rm --name visuomotor_vo_active visuomotor_vo` | Método actual con imagen congelada; receta sin probar (mismo apt y pip que `visuomotor_ros2`, más 4 paquetes) |
| `isaac-sim-6.0-wayland` (rootful); `isaac-sim-6.0-x11` (rootless, `practicas-Disc`) | PC | `nvcr.io/nvidia/isaac-sim:6.0.0` | `docker/isaac/` (Dockerfile, compose.yaml, `compose.x11-cookie.yaml`, `isaac_container.sh`, README) | `docker/isaac/isaac_container.sh check\|pull\|prepare\|create` (detecta rootful/rootless; GUI por cookie X11) | Receta hecha y probada en rootless (contenedor `isaac-sim-6.0-x11`); el rootful histórico no se recreó |
| `visuomotor_orin_inference` | Jetson Orin Nano | `visuomotor_jetson:realsense` (base `visuomotor_jetson_base:realsense-2.59.1`) | `deploy/jetson/` (`Dockerfile.realsense_base`, `Dockerfile.jetson`, `docker-compose.yml` y overlays `freedrive`, `dev`) | Ver `deploy/jetson/README.md` | En uso en la Jetson; el compose sin overlay `realsense` no se probó |
| Odometría offline: DROID-SLAM | PC (GPU) | `visuomotor_learned_vo:v1` | `tools/xarm5/vio_gt/frameworks/learned/Dockerfile` | `docker build -t visuomotor_learned_vo:v1 <carpeta>` | Probado (contenedores desechables `--rm`) |
| Odometría offline: Open3D | PC | `visuomotor_open3d:0.18` | `tools/xarm5/vio_gt/frameworks/open3d/Dockerfile` | `docker build -t visuomotor_open3d:0.18 <carpeta>` | Probado. Imagen borrada del PC el 2026-12-31 (la comparación terminó); se rehace con ese comando |
| Odometría offline: ORB-SLAM3 | PC | `visuomotor_orbslam3:v1` | `tools/xarm5/vio_gt/frameworks/orbslam3/Dockerfile` | `docker build -t visuomotor_orbslam3:v1 <carpeta>` | Probado. Imagen borrada del PC el 2026-12-31 (la comparación terminó); se rehace con ese comando |

**`isaac-sim-6.0-wayland` en la portátil (2026-12-31):** se recreó desde la imagen `isaac-sim-celda:2026-12-31` (`docker commit` del contenedor anterior, con sus paquetes) para montar
`isaac_worlds/` en `/workspace/isaac_worlds`. Copia de esa imagen: `/mnt/wdc/backup_bc/isaac_respaldos/isaac-sim-celda_2026-12-31.tar.zst` (`zstd -dc … | docker load`).

Los Dockerfile de odometría offline se quedan junto a los scripts que los usan.

La configuración de Isaac Sim con Docker rootless en `practicas-Disc` (contenedor
`isaac-sim-6.0-x11`, usuario `bd`) y la de su host están documentadas en
[`docker/isaac/README_DOCKER_ROOTLESS.md`](isaac/README_DOCKER_ROOTLESS.md). El
instalador `docker/isaac/isaac_container.sh` sirve para ambas variantes (rootful y
rootless).

## Arquitectura

- **Un contenedor por función.** ROS 2 Jazzy con entrenamiento (PyTorch/CUDA 13), Isaac Sim (imagen de NVIDIA, 21 GB, UID 1234
  propio), la Jetson (ARM, ROS 2 Humble, Python 3.8, torch 2.0) y las herramientas de odometría tienen dependencias
  incompatibles entre sí, tamaños y ciclos de vida distintos (el de Isaac se enciende solo para simular; el de la cámara
  es desechable). Juntarlos en una imagen obligaría a reconstruir todo ante cualquier cambio y mezclaría UID y versiones.
- **Conexión.** Todos usan la red del host y se hablan por DDS (CycloneDDS, dominio 42 para simulación y robot real). La
  Jetson se conecta con CycloneDDS unicast (`deploy/jetson/config/cyclonedds.xml`). La cámara local usa
  `ROS_LOCALHOST_ONLY=1`, dominio 0.
- El repo se monta en `/ros` (PC) y los comandos se ejecutan con `docker exec -u 1000 -w /ros visuomotor_ros2 ...`.

## Reglas

1. La receta de cada contenedor vive en el repo; no se instala nada a mano sin pasarlo a su receta.
2. Versiones y bases fijadas por digest o por commit (lo que no se puede fijar, como los paquetes apt de ROS, se dice en la cabecera).
3. Los scripts esperan estos nombres de contenedor: `visuomotor_ros2`, `visuomotor_vo_active`, `isaac-sim-6.0-wayland`
   (`ISAAC_CONTAINER` elige otro), `visuomotor_orin_inference`.
4. `.dockerignore`: el de la raíz sirve a builds con contexto en la raíz (`Dockerfile.jetson`); `deploy/jetson/.dockerignore`, al de `Dockerfile.realsense_base`.
5. Las imágenes y contenedores existentes no se reemplazan hasta probar la receta nueva.

## Versiones fijadas (`docker/dev/lock/`)

La receta de `docker/dev` reproduce el contenedor `visuomotor_ros2` al 2026-12-17 con versiones exactas, leídas de él en
solo lectura:

- `apt-packages.lock`: 238 paquetes apt (`paquete versión manual|auto`). El repo de ROS solo guarda la última versión,
  así que el Dockerfile instala desde snapshots fechados (Ubuntu `20261118T000000Z`; ROS `2026-09-11` y `2026-11-16`).
  Comprobado con una simulación de apt (`install -s --no-install-recommends`) con solo esas fuentes: instala exactamente
  esos 238 y no quita nada.
- `ros-snapshots.asc`: clave de los snapshots de ROS (huella `4B63CF8FDE49746E98FA01DDAD19BAB3CBF125EA`). **Vence el
  2027-06-01**: después hay que renovarla.
- `requirements.lock`: 71 paquetes pip (14 pedidos a mano, marcados `# directo`). Resueltos en seco contra PyPI: los 71
  existen. Se instalan con `--no-deps`; `pip check` debe dar solo el conflicto conocido del original (colcon-core con
  setuptools 84).
- `docker/dev/extract_recipe.sh [--container C] [--out DIR] [--check]` regenera la foto sin entrar al contenedor (usa
  `docker cp`, `docker diff` e `inspect`; funciona con el contenedor detenido). `--check` la compara con `lock/` y con los
  commits del xArm del Dockerfile, y sale con 1 si hay diferencias: así se detecta lo instalado a mano después.
- `docker/dev/bashrc` es la plantilla de `/ros/.bashrc` (ignorado por git); compose la instala si falta. visuomotor_core
  se instala editable al arrancar el contenedor.

Agregar un paquete nuevo: instalarlo en el contenedor, correr `docker/dev/extract_recipe.sh --out docker/dev/lock` y
revisar el diff. Si su versión es más nueva que los snapshots, agregar a `ROS_SNAPSHOTS` la fecha del snapshot de ROS que
la tenga (o mover `UBUNTU_SNAPSHOT`) en `docker/dev/Dockerfile`. Todo esto sigue SIN PROBAR: nunca se construyó la imagen.

## Pendientes de prueba

1. Construir `docker/dev` en rootful (en rootless ya se construyó y pasó `colcon build`, pytest y DDS $N=2$ con `/tmp/xarm_ws` el 2026-12-17). Falta probar entrenamiento corto en esa imagen.
2. Servicio `visuomotor_vo` con la cámara; después retirar `visuomotor_ros2_vo:jazzy` y apuntar `run_vo_container.sh` a la receta.
3. Jetson: `docker compose -f docker-compose.yml up -d` (sin el overlay `realsense`, que ya no existe) reutilizando `visuomotor_jetson:realsense`.
4. Unificar las dos copias de `xarm_ros2` (`/tmp/xarm_ws` y `/opt/xarm_ws`) en un solo commit, cuando se pueda probar.
