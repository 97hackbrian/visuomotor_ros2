# Docker en visuomotor_ros2: índice

Un contenedor por función. Cada uno tiene su receta (Dockerfile y/o compose) en el repo.
Estado de las recetas al 2026-12-17: ninguna de las nuevas se construyó ni se probó (no había cámara ni Jetson).

## Contenedores y recetas

| Contenedor | Máquina | Imagen | Receta | Cómo crearlo | Estado |
|---|---|---|---|---|---|
| `visuomotor_ros2` | PC (GPU NVIDIA) | `osrf/ros:jazzy-desktop-full` (hoy); `visuomotor_ros2:dev` (receta) | `docker/dev/Dockerfile` + `docker/dev/compose.yaml` | Hoy: `./docker_ros2.sh init` (script local, ignorado por git, que llama a `~/ros/ros2-cont`; ninguno de los dos está en el repo). Receta: `docker compose -f docker/dev/compose.yaml up -d --build` | Método actual a mano; receta sin probar |
| `visuomotor_vo_active` (cámara, RTAB-Map) | PC | `visuomotor_ros2_vo:jazzy` (congelada, `docker commit` del 2026-11-17); receta: `visuomotor_ros2:dev` | `docker/dev/compose.yaml`, servicio `visuomotor_vo` (perfil `vo`) | Hoy: `tools/hardware/run_vo_container.sh`. Receta: `docker compose -f docker/dev/compose.yaml --profile vo run --rm --name visuomotor_vo_active visuomotor_vo` | Método actual con imagen congelada; receta sin probar |
| `isaac-sim-6.0-wayland` | PC | `nvcr.io/nvidia/isaac-sim:6.0.0` | `docker/isaac/` (Dockerfile, compose.yaml, `isaac_container.sh`, README) | `docker/isaac/isaac_container.sh check\|build\|create` | Receta hecha; el contenedor del PC no se tocó |
| `visuomotor_orin_inference` | Jetson Orin Nano | `visuomotor_jetson:realsense` (base `visuomotor_jetson_base:realsense-2.59.1`) | `deploy/jetson/` (`Dockerfile.realsense_base`, `Dockerfile.jetson`, `docker-compose.yml` y overlays `freedrive`, `dev`) | Ver `deploy/jetson/README.md` | En uso en la Jetson; el compose sin overlay `realsense` no se probó |
| Odometría offline: DROID-SLAM | PC (GPU) | `visuomotor_learned_vo:v1` | `tools/xarm5/vio_gt/frameworks/learned/Dockerfile` | `docker build -t visuomotor_learned_vo:v1 <carpeta>` | Probado (contenedores desechables `--rm`) |
| Odometría offline: Open3D | PC | `visuomotor_open3d:0.18` | `tools/xarm5/vio_gt/frameworks/open3d/Dockerfile` | `docker build -t visuomotor_open3d:0.18 <carpeta>` | Probado |
| Odometría offline: ORB-SLAM3 | PC | `visuomotor_orbslam3:v1` | `tools/xarm5/vio_gt/frameworks/orbslam3/Dockerfile` | `docker build -t visuomotor_orbslam3:v1 <carpeta>` | Probado |

Los Dockerfile de odometría offline se quedan junto a los scripts que los usan.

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

## Pendientes de prueba

1. Construir `docker/dev`: entrenamiento corto, `colcon build` y verificaciones con `/tmp/xarm_ws` (compilado desde commits
   fijos; los cambios locales que tuviera el original no se pudieron verificar).
2. Servicio `visuomotor_vo` con la cámara; después retirar `visuomotor_ros2_vo:jazzy` y apuntar `run_vo_container.sh` a la receta.
3. Jetson: `docker compose -f docker-compose.yml up -d` (sin el overlay `realsense`, que ya no existe) reutilizando `visuomotor_jetson:realsense`.
4. Unificar las dos copias de `xarm_ros2` (`/tmp/xarm_ws` y `/opt/xarm_ws`) en un solo commit, cuando se pueda probar.
