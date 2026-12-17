# Réplica del contenedor de Isaac Sim 6.0

Script: `tools/sim/isaac_container/isaac_container.sh` (`-h` muestra la ayuda).
Sirve para recrear en otra máquina (con X11, Wayland o solo headless) el contenedor
`isaac-sim-6.0-wayland` que usa `tools/sim/run_headless_system.sh`.

## 1. Qué es el contenedor actual

| Dato | Valor |
|---|---|
| Imagen | `nvcr.io/nvidia/isaac-sim:6.0.0`, oficial de NVIDIA (NGC), **no se construyó aquí** |
| Id / digest | `sha256:8fb4b3a4df6f...` / `nvcr.io/nvidia/isaac-sim@sha256:68735a60b6c15c85e0dd0098570c6d2cc79e928f2d068ce2790aa43284ac165d` |
| Imagen | creada 2026-05-30, 21,1 GB, Ubuntu 24.04, `USER isaac-sim` (UID 1234, HOME `/isaac-sim`), `ENTRYPOINT /isaac-sim/runheadless.sh`, `MIN_DRIVER_VERSION=570.169` |
| Contenedor | `isaac-sim-6.0-wayland` (d89f6efcbc51), creado 2026-08-16, entrypoint `bash`, red host, shm 16 GB, ipc privado, sin restart |

Comando original (de `robo_imitate/READMEV2.md`, línea 382): `docker run -it --entrypoint bash --gpus all
--network=host --shm-size=16gb`, con `ACCEPT_EULA=Y PRIVACY_CONSENT=Y NVIDIA_DRIVER_CAPABILITIES=all
NVIDIA_VISIBLE_DEVICES=all DISPLAY=:0 GDK_BACKEND=x11 QT_QPA_PLATFORM=xcb SDL_VIDEODRIVER=x11`, y montajes de
`/tmp/.X11-unix`, `~/docker/isaac-sim/cache/kit`, varias carpetas `cache/*`, `logs` y `data` hacia rutas de
`/root/...`, y `~/Documents/gits/robo_imitate:/workspace/robo_imitate`.

### Diferencias del script

| Original | Script | Motivo |
|---|---|---|
| Montajes a `/root/.cache/...`, `/root/.nv`, `/root/.local/...` | Montajes a `/isaac-sim/.cache`, `.nv/ComputeCache`, `.nvidia-omniverse/{logs,config}`, `.local/share/ov/{data,pkg}` | El usuario es `isaac-sim` con HOME `/isaac-sim`, no root: los montajes a `/root` eran inefectivos (carpetas del host vacías, Kit escribió en la capa del contenedor). Solo `kit/cache` funcionaba. |
| Solo X11 | `--display x11|wayland|headless|auto` | Replicar en cualquier sesión |
| Sin etiquetas | `visuomotor.isaac.display`, `visuomotor.isaac.created_by` | Trazabilidad |
| Carpetas del host sin dueño definido | `prepare`: `chown` al UID 1234 con un contenedor desechable | Que Kit pueda escribir |
| Carpetas intermedias de los montajes creadas como root por Docker | El Dockerfile las crea con dueño `isaac-sim` | Sin arreglo post-arranque |
| `docker run` a mano | `Dockerfile` + `compose.yaml` (una sola vía de creación) | Reproducible, con perfiles gui/headless |

## 2. Capa escribible del contenedor actual (no se reproduce)

`./isaac_container.sh inventory` la resume (solo lectura, usa `docker diff` y `docker cp`). Tiene ~190 000
archivos agregados que **no usa el flujo de este repo**: ROS 2 Jazzy por apt (2026-09-18, para un proyecto Husky),
paquetes pip en el Python de Kit (torch 2.14, diffusers, zarr, hydra-core, wandb, opencv, etc., para ReinFlow),
`/isaac-sim/husky*` y `/workspace/ReinFlow`. Dentro de Isaac solo corre
`/isaac-sim/isaac-sim.streaming.sh --no-window ... --exec /workspace/robo_imitate/xarm_bringup/isaac/headless_autorun.py`,
que importa `omni/pxr/isaacsim/carb` y el `rclpy` interno de Isaac (`/isaac-sim/setup_ros_env.sh` viene en la
imagen). Los `source /opt/ros/jazzy` de `run_headless_system.sh` corren en el contenedor `visuomotor_ros2`.

**Arquitectura: dos contenedores, no uno.** Isaac Sim va solo en esta imagen; ROS 2 y el entrenamiento van en
`visuomotor_ros2`, definido en `docker/dev/` (Dockerfile + compose + `requirements-train.txt`). Se comunican por DDS
en la red del host (`ROS_DOMAIN_ID=42`, `ROS_LOCALHOST_ONLY=1`). No se mezclan porque Isaac trae su propio Python,
torch y librerías de ROS (choques de versiones), porque Isaac corre como UID 1234 y `visuomotor_ros2` con el UID del
host, porque una máquina que solo entrena no necesita los 21 GB de Isaac, y porque `run_headless_system.sh` reinicia
Isaac sin tocar ROS ni el entrenamiento. Por eso lo que el contenedor original tenía de más (ROS del Husky, pip de
ReinFlow) no se reproduce.

## 2b. Imagen: Dockerfile y compose

Archivos de esta carpeta: `Dockerfile`, `compose.yaml` (servicios `isaac-gui` e `isaac-headless`) y
`.env.example`. La imagen `visuomotor/isaac-sim:6.0.0` es la oficial de NVIDIA (fijada por digest) con los puntos de
montaje creados con dueño `isaac-sim`; la capa nueva pesa 0 B (construida y verificada en esta máquina el 2026-12-17).
Para una réplica exacta del contenedor original con todo lo agregado a mano: `docker commit` + `save` (sección 5).

Sin internet, tras un `docker load` el digest de la base puede no conservarse: construir con
`ISAAC_BASE_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0` (o `--build-arg ISAAC_BASE_IMAGE=...`).

Uso con el script:

```bash
tools/sim/isaac_container/isaac_container.sh build
tools/sim/isaac_container/isaac_container.sh create --display wayland
```

Uso directo con compose (antes: `isaac_container.sh prepare`, para que las carpetas del host sean del UID 1234):

```bash
cd tools/sim/isaac_container && cp .env.example .env   # opcional: fija ISAAC_NAME, rutas...
docker compose -f tools/sim/isaac_container/compose.yaml --profile gui up -d isaac-gui          # X11 o Wayland
docker compose -f tools/sim/isaac_container/compose.yaml --profile headless up -d isaac-headless
```

Los dos servicios comparten `container_name` (`ISAAC_NAME`): activar un solo perfil a la vez. `.env` está en el
`.gitignore`.

## 3. Paso a paso en otra máquina

Requisitos: driver NVIDIA >= 570.169, Docker con `nvidia-container-toolkit`, ~25 GB libres para la imagen y
~10 GB para caches (el script avisa si hay < 30 GB), y `zstd` (opcional) para `save/load`.

1. Clonar `visuomotor_ros2` y `robo_imitate` (por defecto en `~/Documents/gits/`; `ROBO_IMITATE_DIR` cambia la ruta).
2. **Copiar la carpeta `robo_imitate/xarm_bringup/isaac/` entera con `croc`** (decisión del usuario, 2026-12-17: esa
   carpeta NO se sube a GitHub por ahora; ~1,7 GB). En GitHub falta casi todo lo que necesita la escena:
   - sin versionar: `headless_autorun.py`, `run_headless_stage.py`, `test_live_headless.py` y `tools/`;
   - en 3 commits locales sin subir: `new_world_3.usda` (la escena por defecto de `run_headless_system.sh`, además
     con cambios sin commit), `new_world_2.usda`, `lite6_cam.usd` y los recursos de `others/` que referencia la escena;
   - excluido por el `.gitignore` (`*.exr`): el fondo `others/backgrounds/grasslands_sunset_4k.exr` (96,6 MB). Sin él
     la escena carga pero sin ese cielo, y las imágenes de la cámara simulada cambian.

   ```bash
   # máquina de origen
   cd ~/Documents/gits/robo_imitate/xarm_bringup && croc send isaac
   # máquina nueva (con robo_imitate ya clonado en ROBO_IMITATE_DIR)
   cd ~/Documents/gits/robo_imitate/xarm_bringup && croc <código>   # croc reemplaza archivos solo si se confirma
   ```
   `check` da ERROR si faltan los scripts o la escena, y AVISO si falta el fondo `.exr`.
3. `tools/sim/isaac_container/isaac_container.sh check` (comprueba también `docker compose`)
4. Imagen: `... pull` (verifica el digest; si NVIDIA re-publicó el tag avisa y sugiere
   `docker pull nvcr.io/nvidia/isaac-sim@<digest>` + `docker tag`), o sin internet:
   en la máquina origen `... save isaac-sim-6.0.0` y en la nueva `... load isaac-sim-6.0.0.tar.zst`.
5. `... create --display auto` (o `x11`, `wayland`, `headless`; hace prepare + build + compose up;
   `--dry-run` imprime los pasos y la salida de `docker compose config` sin ejecutar nada).
6. Prueba GUI: `xhost +local:` en el host y `docker exec -it isaac-sim-6.0-wayland ./runapp.sh`.
7. Prueba headless: `tools/sim/run_headless_system.sh sim-only`.

## 4. Modos de pantalla

| Modo | Qué agrega | Cuándo |
|---|---|---|
| `x11` | `DISPLAY`, `GDK_BACKEND=x11`, `QT_QPA_PLATFORM=xcb`, `SDL_VIDEODRIVER=x11`, socket `/tmp/.X11-unix` | Sesión X11 |
| `wayland` | Lo mismo que x11: Isaac Sim (Kit) no habla Wayland nativo y corre por XWayland (exige `DISPLAY`) | Sesión Wayland |
| `headless` | Nada de pantalla | Servidor o clúster |

`auto` elige wayland si hay `WAYLAND_DISPLAY` y `DISPLAY`, x11 si solo hay `DISPLAY`, y headless si no.
El modo queda fijo al crear el contenedor (etiqueta `visuomotor.isaac.display`). Para cambiarlo, crear otro con
`--name` y usar `ISAAC_CONTAINER=<nombre> tools/sim/run_headless_system.sh ...`. Un contenedor creado para GUI
también corre el flujo headless. `create` rechaza un nombre existente: nunca borra ni reemplaza.

## 5. Réplica exacta (con ROS 2, pip y todo lo de la capa)

Solo posible con `docker commit isaac-sim-6.0-wayland <tag-nuevo>` + `docker save <tag-nuevo>`. No modifica el
contenedor ni la imagen originales, pero ocupa mucho disco (capa con ~190 000 archivos, varios GB de torch/CUDA).
El script **no** lo hace; hacerlo solo con decisión del usuario.

## 6. Problemas frecuentes

- **Permisos**: Kit corre como UID 1234. Si las carpetas de `ISAAC_CACHE_ROOT` son de otro usuario, `prepare` (que
  `create` ejecuta) las corrige con un contenedor desechable (`chown -R 1234:1234`); avisa antes.
- **Pantalla**: sin `xhost +local:` en el host, la GUI no abre ("cannot connect to display").
- **Digest distinto**: ver paso 4; compare con `check`.
- **Driver viejo**: `check` da ERROR con driver < 570.169.
- **Dos contenedores con la misma `ISAAC_CACHE_ROOT` a la vez**: Kit bloquea la instancia (locks de caché y
  logs); usar una `ISAAC_CACHE_ROOT` distinta por contenedor activo.
- **Variables**: `ISAAC_NAME`, `ISAAC_IMAGE`, `ISAAC_DIGEST`, `ISAAC_CACHE_ROOT`, `ROBO_IMITATE_DIR`, `ISAAC_SHM`,
  `ISAAC_UID`, `ISAAC_BASE_IMAGE`.
