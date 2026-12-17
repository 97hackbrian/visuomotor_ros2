# Isaac Sim 6.0 en Docker (rootful y rootless)

Script: `docker/isaac/isaac_container.sh` (`-h` muestra la ayuda).
Recrea en otra máquina (con X11, Wayland o solo headless) los contenedores de Isaac Sim 6.0
que usa `tools/sim/run_headless_system.sh`:
- `isaac-sim-6.0-wayland` en la instalación rootful histórica;
- `isaac-sim-6.0-x11` en `practicas-Disc` con Docker rootless (ver
  [`README_DOCKER_ROOTLESS.md`](README_DOCKER_ROOTLESS.md), con la configuración del host,
  lo verificado y los problemas propios de rootless).

El script detecta automáticamente si el daemon de Docker es **rootful o rootless** y adapta
los permisos de las cachés. Para GUI usa siempre **X11 por cookie**
(`compose.x11-cookie.yaml`), sin `xhost +local:`.

## 1. Qué es el contenedor

| Dato | Valor |
|---|---|
| Imagen base | `nvcr.io/nvidia/isaac-sim:6.0.0`, oficial de NVIDIA (NGC), **no se construyó aquí** |
| Digest fijado | manifiesto `nvcr.io/nvidia/isaac-sim@sha256:68735a60b6c15c85e0dd0098570c6d2cc79e928f2d068ce2790aa43284ac165d` |
| Config digest verificado (amd64) | `sha256:8fb4b3a4df6f332cae0849b972dd024c2d312c9348e24f7b38ae2f1968c007d2` (19 capas, 10.706 GB comprimidos) |
| Imagen local | Ubuntu 24.04, `USER isaac-sim` (UID 1234, HOME `/isaac-sim`), `ENTRYPOINT /isaac-sim/runheadless.sh`, `MIN_DRIVER_VERSION=570.169`; 32,27 GB en Docker 29 (vs. 21,1 GB del registro) |
| Imagen derivada | `visuomotor/isaac-sim:6.0.0`, la base con los puntos de montaje creados con dueño `isaac-sim`; la capa nueva pesa 0 B |
| Contenedor rootful | `isaac-sim-6.0-wayland` (histórico), entrypoint `bash`, red host, shm 16 GB, ipc privado, sin restart |
| Contenedor rootless | `isaac-sim-6.0-x11` en `practicas-Disc` (`bd`), perfil `gui`, `healthy`; rutas y permisos en la guía rootless |

Comando original (de `robo_imitate/READMEV2.md`, línea 382): `docker run -it --entrypoint bash --gpus all
--network=host --shm-size=16gb`, con `ACCEPT_EULA=Y PRIVACY_CONSENT=Y NVIDIA_DRIVER_CAPABILITIES=all
NVIDIA_VISIBLE_DEVICES=all DISPLAY=:0 GDK_BACKEND=x11 QT_QPA_PLATFORM=xcb SDL_VIDEODRIVER=x11`, y montajes de
`/tmp/.X11-unix`, `~/docker/isaac-sim/cache/kit`, varias carpetas `cache/*`, `logs` y `data` hacia rutas de
`/root/...`, y `~/Documents/gits/robo_imitate:/workspace/robo_imitate`.

### Diferencias del script

| Original | Script | Motivo |
|---|---|---|
| Montajes a `/root/.cache/...`, `/root/.nv`, `/root/.local/...` | Montajes a `/isaac-sim/.cache`, `.nv/ComputeCache`, `.nvidia-omniverse/{logs,config}`, `.local/share/ov/{data,pkg}` | El usuario es `isaac-sim` con HOME `/isaac-sim`, no root: los montajes a `/root` eran inefectivos (carpetas del host vacías, Kit escribió en la capa del contenedor). Solo `kit/cache` funcionaba. |
| Solo X11 con `xhost +local:` | `--display x11|wayland|headless|auto`; cookie X11 copiada a un archivo legible por UID 1234 y `hostname` del contenedor igual al de `xauth list` | No abrir X11 a clientes locales y funcionar igual en rootful y rootless |
| Sin etiquetas | `visuomotor.isaac.display`, `visuomotor.isaac.created_by` | Trazabilidad |
| Carpetas del host sin dueño definido | `prepare`: rootful `chown -R 1234:1234`; rootless `chown -R 1234:0` + directorios `2775` | Que Kit (UID 1234) pueda escribir y que `bd` conserve acceso en rootless, donde el UID 1234 se ve como subuid en el host |
| Carpetas intermedias de los montajes creadas como root por Docker | El Dockerfile las crea con dueño `isaac-sim` | Sin arreglo post-arranque |
| `docker run` a mano | `Dockerfile` + `compose.yaml` + `compose.x11-cookie.yaml` | Reproducible, con perfiles gui/headless y X11 por cookie |

## 2. Capa escribible del contenedor rootful histórico (no se reproduce)

`./isaac_container.sh inventory` la resume (solo lectura, usa `docker diff` y `docker cp`). Tiene ~190 000
archivos agregados que casi en su totalidad **no usa el flujo de este repo**: ROS 2 Jazzy por apt (2026-09-18, para un
proyecto Husky), paquetes pip en el Python de Kit (torch 2.14, diffusers, zarr, hydra-core, wandb, opencv, etc., para
ReinFlow) y `/workspace/ReinFlow`.

**Excepción crítica descubierta el 2026-12-17 (`/isaac-sim/husky_standalone_5/`):** la escena `new_world_3.usda`
carga `others/husky_A200_robot.usd`, que a su vez referencia `@/isaac-sim/husky_standalone_5/payloads/base.usda@` y
`Physics/physx.usda`. Sin `/isaac-sim/husky_standalone_5/` dentro del contenedor de Isaac, `Geometry/base_link/top_plate_link`
queda sin definir y `lite6_cam` (brazo, cámara `/rgb` e `/isaac/joint_states`) no se instancia en `new_world_3.usda`.
Copiar esa carpeta desde `isaac-sim-6.0-wayland` (`docker cp isaac-sim-6.0-wayland:/isaac-sim/husky_standalone_5 .`)
antes de usar `new_world_3.usda` en una máquina nueva. Dejarla en una ruta permanente del host y apuntar
`ISAAC_HUSKY_DIR` a ella: `compose.yaml` la monta en solo lectura en `/isaac-sim/husky_standalone_5`, así sobrevive a
recrear el contenedor (en un contenedor ya creado, `docker cp <copia> <contenedor>:/isaac-sim/husky_standalone_5`).
En `practicas-Disc` (2026-12-17, llegó por `croc` con `SHA256SUMS`, 9 archivos):
`/mnt/datadrive/hackbrian/isaac_assets/husky_standalone_5` (+ `husky_standalone_5.SHA256SUMS`).

Dentro de Isaac solo corre
`/isaac-sim/isaac-sim.streaming.sh --no-window ... --exec /workspace/robo_imitate/xarm_bringup/isaac/headless_autorun.py`,
que importa `omni/pxr/isaacsim/carb` y el `rclpy` interno de Isaac (`/isaac-sim/setup_ros_env.sh` viene en la
imagen). Los `source /opt/ros/jazzy` de `run_headless_system.sh` corren en el contenedor `visuomotor_ros2`.

**Arquitectura: dos contenedores, no uno.** Isaac Sim va solo en esta imagen; ROS 2 y el entrenamiento van en
`visuomotor_ros2`, definido en `docker/dev/` (Dockerfile + compose + `lock/`, versiones exactas de apt y pip). Se comunican por DDS
en la red del host (`ROS_DOMAIN_ID=42`, `ROS_LOCALHOST_ONLY=1`). No se mezclan porque Isaac trae su propio Python,
torch y librerías de ROS (choques de versiones), porque Isaac corre como UID 1234 y `visuomotor_ros2` con el UID del
host, porque una máquina que solo entrena no necesita los 21 GB de Isaac, y porque `run_headless_system.sh` reinicia
Isaac sin tocar ROS ni el entrenamiento. Por eso lo que el contenedor original tenía de más (ROS del Husky, pip de
ReinFlow) no se reproduce.

En Docker rootless ambos contenedores deben estar en el mismo daemon rootless para compartir DDS: `visuomotor_ros2`
se levanta con `docker compose -f docker/dev/compose.yaml -f docker/dev/compose.rootless.yaml up -d` (ver
[`README_DOCKER_ROOTLESS.md`](README_DOCKER_ROOTLESS.md) §2.1). Así un único contenedor `visuomotor_ros2` ve
simultáneamente las $N$ instancias de Isaac Sim en sus dominios aislados (`ROS_DOMAIN_ID` 42, 43, …, con
`ROS_LOCALHOST_ONLY=1` y `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`).

## 2b. Archivos de esta carpeta

| Archivo | Función |
|---|---|
| `Dockerfile` | Imagen `visuomotor/isaac-sim:6.0.0`: base fijada por digest + puntos de montaje con dueño `isaac-sim` |
| `compose.yaml` | Servicios `isaac-gui` (perfil `gui`) e `isaac-headless` (perfil `headless`), GPU por reserva NVIDIA, red host, shm 16 GB, cachés y `robo_imitate` |
| `compose.x11-cookie.yaml` | Override para `isaac-gui`: `hostname: ${ISAAC_HOSTNAME}`, `XAUTHORITY=/isaac-sim/.Xauthority` y montaje read-only de `${ISAAC_XAUTH_COPY}` |
| `.env.example` | Valores de ejemplo para `.env` (compose lee `.env` junto a `compose.yaml`) |
| `isaac_container.sh` | Instalador: `check`, `pull`, `save`, `load`, `prepare`, `build`, `create`, `refresh-x11`, `shell`, `inventory` |
| `README.md` | Esta guía (rootful y rootless) |
| `README_DOCKER_ROOTLESS.md` | Guía verificada de Docker rootless en `practicas-Disc` y configuración del host |

`create` no usa `xhost +local:`: prepara una copia de la cookie X11 y la monta en el contenedor. El `hostname`
del contenedor se fija al nombre del host (`$(hostname)`) o a `ISAAC_HOSTNAME`; debe coincidir con la entrada
que muestre `xauth list` (por ejemplo `practicas-Disc/unix:20`). La cookie original `~/.Xauthority` no se toca.

## 2c. Imagen: Dockerfile y compose

La imagen `visuomotor/isaac-sim:6.0.0` es la oficial de NVIDIA (fijada por digest) con los puntos de
montaje creados con dueño `isaac-sim`; la capa nueva pesa 0 B (construida y verificada en esta máquina el 2026-12-17).
Para una réplica exacta del contenedor original con todo lo agregado a mano: `docker commit` + `save` (sección 5).

Sin internet, tras un `docker load` el digest de la base puede no conservarse: construir con
`ISAAC_BASE_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0` (o `--build-arg ISAAC_BASE_IMAGE=...`).

Uso con el script (recomendado en ambos modos):

```bash
docker/isaac/isaac_container.sh check
docker/isaac/isaac_container.sh pull      # docker pull por digest fijo + tag 6.0.0
docker/isaac/isaac_container.sh create --display auto
```

Uso directo con compose (requiere `prepare` antes):

```bash
cd docker/isaac && cp .env.example .env   # opcional: fija ISAAC_NAME, rutas...
# GUI con cookie X11 (como hace el script; exportar también ISAAC_HOSTNAME e ISAAC_XAUTH_COPY)
docker compose -f docker/isaac/compose.yaml \
               -f docker/isaac/compose.x11-cookie.yaml \
               --profile gui up -d isaac-gui
# Headless (sin override de X11)
docker compose -f docker/isaac/compose.yaml --profile headless up -d isaac-headless
```

Si se usa `compose.yaml` solo para GUI, sigue funcionando con `xhost +local:` en el host, pero no es el método
recomendado. Los dos servicios comparten `container_name` (`ISAAC_NAME`): activar un solo perfil a la vez.
`.env` está en el `.gitignore`.

## 3. Paso a paso en otra máquina

Requisitos: driver NVIDIA >= 570.169, Docker con `nvidia-container-toolkit` (rootful o rootless), ~25 GB libres
para la imagen y ~10 GB para caches (el script avisa si hay < 30 GB), y `zstd` (opcional) para `save/load`.
Para **Docker rootless** hay requisitos adicionales del host (paquetes, `daemon.json`, NVIDIA CDI/sin cgroups,
systemd de usuario, red slirp4netns) descritos en [`README_DOCKER_ROOTLESS.md`](README_DOCKER_ROOTLESS.md).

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
3. `docker/isaac/isaac_container.sh check` (comprueba Docker rootful/rootless, `docker compose`, GPU, driver,
   espacio, imagen, `robo_imitate`, pantalla y cookie X11).
4. Imagen: `... pull` (descarga `nvcr.io/nvidia/isaac-sim@<digest>` y le pone el tag `:6.0.0`; si NVIDIA
   re-publicó el tag no se usa el tag, se usa siempre el digest), o sin internet:
   en la máquina origen `... save isaac-sim-6.0.0` y en la nueva `... load isaac-sim-6.0.0.tar.zst`.
5. `... create --display auto` (o `x11`, `wayland`, `headless`; hace prepare + cookie X11 si GUI + build +
   compose up; `--dry-run` imprime los pasos y la salida de `docker compose config` sin ejecutar nada).
   El script rechaza un nombre de contenedor existente y no borra ni reemplaza nada.
6. Prueba GUI: `docker exec -it <nombre> ./runapp.sh` (el script ya dejó la cookie X11; no hace falta
   `xhost +local:`). Si se reinicia la sesión X11/Chrome Remote Desktop (la cookie cambia):
   `docker/isaac/isaac_container.sh refresh-x11`.
7. Prueba headless y DDS multi-instancia ($N = 2$, dominios 42 y 43):
   ```bash
   # En rootless (practicas-Disc), levantar primero visuomotor_ros2 en el mismo daemon:
   docker compose -f docker/dev/compose.yaml -f docker/dev/compose.rootless.yaml up -d
   # Lanzar N=2 instancias de Isaac Sim (dominios 42 y 43, cámara nativa 1280x720) + pila cartesiana:
   ISAAC_CONTAINER=isaac-sim-6.0-x11 CAMERA_RESOLUTION=native \
       ./tools/sim/run_headless_system.sh sim-only --instances 2   # (--stage object_picking.usda si falta husky_standalone_5)
   # Verificar desde el único visuomotor_ros2 que ambos dominios responden en /clock y /rgb:
   for d in 42 43; do
     docker exec visuomotor_ros2 bash -c \
       "source /opt/ros/jazzy/setup.bash && RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$d timeout 6 ros2 topic hz /clock"
     docker exec visuomotor_ros2 bash -c \
       "source /opt/ros/jazzy/setup.bash && RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$d timeout 7 ros2 topic hz /rgb"
   done
   # Detener limpio:
   ISAAC_CONTAINER=isaac-sim-6.0-x11 ./tools/sim/run_headless_system.sh stop
   ```
   (En Docker rootful, añadir `-u 1000` al `docker exec` y omitir `ISAAC_CONTAINER` si el contenedor se llama
   `isaac-sim-6.0-wayland`.) Verificado el 2026-12-17 en `practicas-Disc` con `object_picking.usda` (detalles en
   `README_DOCKER_ROOTLESS.md` §2.1).

En `practicas-Disc` (rootless, usuario `bd`) las variables usadas son:

```bash
export ISAAC_NAME=isaac-sim-6.0-x11
export ISAAC_CACHE_ROOT=/mnt/datadrive/hackbrian/docker_rootless/isaac_sim_cache
export ROBO_IMITATE_DIR=/mnt/datadrive/hackbrian/robo_imitate
export ISAAC_HUSKY_DIR=/mnt/datadrive/hackbrian/isaac_assets/husky_standalone_5
export DISPLAY=:20.0
# Opcional en una instalación nueva: cookie fuera de la caché (por defecto $ISAAC_CACHE_ROOT/x11/xauthority)
# export ISAAC_XAUTH_COPY=/mnt/datadrive/hackbrian/docker_rootless/config/xauthority
```

## 4. Modos de pantalla

| Modo | Qué agrega | Cuándo |
|---|---|---|
| `x11` | `DISPLAY`, `GDK_BACKEND=x11`, `QT_QPA_PLATFORM=xcb`, `SDL_VIDEODRIVER=x11`, socket `/tmp/.X11-unix`; el script añade `compose.x11-cookie.yaml` (hostname + cookie) | Sesión X11 |
| `wayland` | Lo mismo que x11: Isaac Sim (Kit) no habla Wayland nativo y corre por XWayland (exige `DISPLAY`) | Sesión Wayland |
| `headless` | Nada de pantalla | Servidor o clúster |

`auto` elige wayland si hay `WAYLAND_DISPLAY` y `DISPLAY`, x11 si solo hay `DISPLAY`, y headless si no.
El modo queda fijo al crear el contenedor (etiqueta `visuomotor.isaac.display`). Para cambiarlo, retirar el
contenedor actual (el script nunca lo hace) y crear otro con `--name` y usar
`ISAAC_CONTAINER=<nombre> tools/sim/run_headless_system.sh ...`. Un contenedor creado para GUI también corre el
flujo headless. `create` rechaza un nombre existente y, si el proyecto compose ya tiene otro contenedor del mismo
servicio (el proyecto se llama `isaac-sim-6`), avisa y no reutiliza silenciosamente el anterior.

## 5. Réplica exacta (con ROS 2, pip y todo lo de la capa)

Solo posible con `docker commit isaac-sim-6.0-wayland <tag-nuevo>` + `docker save <tag-nuevo>`. No modifica el
contenedor ni la imagen originales, pero ocupa mucho disco (capa con ~190 000 archivos, varios GB de torch/CUDA).
El script **no** lo hace; hacerlo solo con decisión del usuario.

## 6. Problemas frecuentes

- **Permisos en rootful**: Kit corre como UID 1234. Si `ISAAC_CACHE_ROOT` es de otro usuario, `prepare` (que
  `create` ejecuta) la corrige con un contenedor desechable (`chown -R 1234:1234`); avisa antes.
- **Permisos en rootless**: el UID 1234 del contenedor se ve en el host como subuid (`166769` en `practicas-Disc`)
  y el GID 0 como el grupo del usuario (`bd`). `prepare` comprueba dentro del contenedor y ajusta a dueño `1234:0`
  con directorios `2775` (setgid + escritura de grupo) para que escriban Kit y `bd`. No usar `chown 1234:1234` en
  rootless: rompe la escritura de `bd`.
- **Pantalla / X11**: se usa una copia de la cookie (dueño `1234:0` en rootless, `1234:1234` en rootful, modo 640)
  y `hostname` del contenedor = entrada de `xauth list` (`ISAAC_HOSTNAME`, por defecto `$(hostname)`). Si la GUI no
  abre, revisar que `ISAAC_XAUTH_SOURCE` (`$XAUTHORITY` o `~/.Xauthority`) sea legible y que el hostname coincida;
  ejecutar `check`. Tras reiniciar la sesión gráfica: `refresh-x11` (conserva el inodo, el contenedor en marcha ve
  la cookie nueva). Si se usa `compose.yaml` solo sin cookie: `xhost +local:` en el host.
- **Digest distinto**: ver paso 4; compare con `check`. En Docker 29 `docker image inspect .Id` de la base puede
  mostrar el digest de manifiesto (`68735...`) y no el config digest (`8fb4...`); el script compara `RepoDigests`.
- **Driver viejo**: `check` da ERROR con driver < 570.169.
- **Dos contenedores con la misma `ISAAC_CACHE_ROOT` a la vez**: Kit bloquea la instancia (locks de caché y
  logs); usar una `ISAAC_CACHE_ROOT` distinta por contenedor activo.
- **Rootless y red**: con `slirp4netns --detach-netns` hay salida a internet (`--network=host`) pero no puertos
  entrantes ni multicast/DDS con el host, el Docker rootful u otros equipos. El contenedor `visuomotor_ros2` debe
  estar en el mismo daemon rootless para hablar con Isaac. Ver `README_DOCKER_ROOTLESS.md`.
- **Variables**: `ISAAC_NAME`, `ISAAC_IMAGE`, `ISAAC_DIGEST`, `ISAAC_CACHE_ROOT`, `ROBO_IMITATE_DIR`, `ISAAC_HUSKY_DIR`, `ISAAC_SHM`,
  `ISAAC_UID`, `ISAAC_BASE_IMAGE`, `ISAAC_HOSTNAME`, `ISAAC_X11_DIR`, `ISAAC_XAUTH_SOURCE`, `ISAAC_XAUTH_COPY`.
- **Resolución de la cámara ROS**: `CAMERA_RESOLUTION` (`256x256` por defecto, `native` o `WxH`) la lee `headless_autorun.py` dentro de Isaac; `run_headless_system.sh` la exporta (ver `tools/sim/RL_SIM_README.md`).
