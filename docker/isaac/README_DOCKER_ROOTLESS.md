# Isaac Sim 6.0 con Docker rootless en `practicas-Disc` (`bd`)

Guía verificada de la instalación hecha el 2026-12-17 en `practicas-Disc` (usuario `bd`,
UID 1001) con Docker rootless, GPU RTX 4090 y datos en `/mnt/datadrive/hackbrian`.
Complementa [`README.md`](README.md) y [`compose.yaml`](compose.yaml): documenta la
configuración del host que el instalador no crea, lo que quedó distinto de la receta
rootful histórica y lo que se verificó. El instalador
[`isaac_container.sh`](isaac_container.sh) ya detecta Docker rootful o rootless y repite
el flujo de este documento salvo la configuración previa del host.

## 0. Por qué Docker rootless en esta máquina

Motivo confirmado por el usuario el 2026-12-22:

- **Principal:** usar el disco montado en `/mnt/datadrive`, porque el disco raíz tenía poco espacio. El `data-root`
  del daemon rootless (imágenes, capas y contenedores) y la caché de Isaac están en
  `/mnt/datadrive/hackbrian/docker_rootless`.
- **Secundarios:** la PC es ajena y compartida. Rootless no toca el daemon rootful (`telegraf`,
  `/etc/docker/daemon.json`), no da a los contenedores permisos de root sobre el host y deja todo en una carpeta propia,
  fácil de quitar.

En una máquina propia y con espacio en el disco raíz basta con Docker rootful.

## 1. Resumen y cumplimiento de las instrucciones originales

El `Dockerfile`, `compose.yaml` y `compose.x11-cookie.yaml` del repo se usan tal cual.
La instalación original de esta sesión se hizo antes de integrar rootless en el script;
los puntos donde no se siguió literalmente la receta rootful de `README.md` ya están
resueltos por el instalador:

| Punto de la receta rootful original | Qué se hizo en esta sesión / qué hace ahora el script |
|---|---|
| `isaac_container.sh pull` por tag y `verify_digest` | Se fijó la imagen por digest de manifiesto (`nvcr.io/nvidia/isaac-sim@sha256:68735a60...`) y se etiquetó `:6.0.0`. `isaac_container.sh pull` ya hace exactamente eso y verifica `RepoDigests`. |
| `prepare` con `chown -R 1234:1234` y `stat -c %u == 1234` | Incompatible con rootless: en el host el UID 1234 del contenedor se ve como subuid (`166769`) y el GID 0 como el grupo del usuario (`bd`). `prepare` ahora comprueba dentro del contenedor y ajusta a dueño `1234:0` con directorios `2775`. |
| `create` + `xhost +local:` | No se usó `xhost`. `create` prepara una copia de la cookie X11 y añade `compose.x11-cookie.yaml` (`hostname` + `XAUTHORITY` + montaje read-only); funciona en rootful y rootless. |
| Rutas por defecto `~/docker/isaac-sim` y `~/Documents/gits/robo_imitate` | En esta máquina se exportaron `ISAAC_CACHE_ROOT=/mnt/datadrive/hackbrian/docker_rootless/isaac_sim_cache` y `ROBO_IMITATE_DIR=/mnt/datadrive/hackbrian/robo_imitate` para no llenar `/`. |
| Nombre `isaac-sim-6.0-wayland` | El contenedor de esta máquina se llama `isaac-sim-6.0-x11` (perfil GUI/X11); `ISAAC_CONTAINER=isaac-sim-6.0-x11` para `tools/sim/run_headless_system.sh`. El valor por defecto del script sigue siendo `isaac-sim-6.0-wayland`. |
| `tools/sim/run_headless_system.sh sim-only` completo | Verificado el 2026-12-17 con `visuomotor_ros2` creado en el mismo daemon rootless (`docker/dev/compose.rootless.yaml`) y $N = 2$ instancias (dominios 42 y 43, `ROS_LOCALHOST_ONLY=1`, CycloneDDS; ver §2.1). |

Estado al terminar la sesión:

| Dato | Valor |
|---|---|
| Contenedor | `isaac-sim-6.0-x11`, perfil `gui` (`DISPLAY=:20.0`), `healthy`, creado con el compose del repo y override local de cookie equivalente a `compose.x11-cookie.yaml` |
| Imagen base | `nvcr.io/nvidia/isaac-sim:6.0.0` (digest de manifiesto `sha256:68735a60b6c15c85e0dd0098570c6d2cc79e928f2d068ce2790aa43284ac165d`) |
| Config digest verificado (amd64) | `sha256:8fb4b3a4df6f332cae0849b972dd024c2d312c9348e24f7b38ae2f1968c007d2` (19 capas, 10.706 GB comprimidos) |
| Imagen derivada | `visuomotor/isaac-sim:6.0.0` (32,27 GB en Docker 29; capa nueva 0 B) |
| Docker rootless | 29.10.1, `overlayfs`, contexto `rootless` por defecto, `data-root` en `/mnt/datadrive/hackbrian/docker_rootless/data` |
| GPU | RTX 4090, driver `580.196.07`, `nvidia-container-toolkit` 1.20.2-1 |
| Caché de Isaac | `/mnt/datadrive/hackbrian/docker_rootless/isaac_sim_cache` (host `166769:bd`, modo `2775`; contenedor `1234:0`) |
| `robo_imitate` | `/mnt/datadrive/hackbrian/robo_imitate` montado en `/workspace/robo_imitate` |
| Rootful | sin cambios: `telegraf` sigue `Up` y `/etc/docker/daemon.json` intacto (2026-12-08) |
| Cookie X11 del contenedor actual | `/mnt/datadrive/hackbrian/docker_rootless/config/xauthority` (host `166769:bd`, modo `640`), montada read-only en `/isaac-sim/.Xauthority` |
| Override local del contenedor actual | `/mnt/datadrive/hackbrian/docker_rootless/config/isaac-gui-x11.override.yaml` (equivalente a `docker/isaac/compose.x11-cookie.yaml`) |

El contenedor que sigue en marcha se creó antes de añadir `compose.x11-cookie.yaml` al
repo y monta la copia de cookie en `/mnt/datadrive/hackbrian/docker_rootless/config/xauthority`.
Para refrescar esa misma copia con el script del repo:

```bash
cd /mnt/datadrive/hackbrian/visuomotor_ros2
ISAAC_CACHE_ROOT=/mnt/datadrive/hackbrian/docker_rootless/isaac_sim_cache \
ISAAC_XAUTH_COPY=/mnt/datadrive/hackbrian/docker_rootless/config/xauthority \
docker/isaac/isaac_container.sh refresh-x11
```

El script local `/mnt/datadrive/hackbrian/docker_rootless/refresh_x11_cookie.sh` hace lo
mismo; el subcomando `refresh-x11` del repo lo reemplaza para nuevas instalaciones.

## 2. Configuración del host rootless (no la crea el instalador)

Todo se ejecuta como `bd` salvo la instalación previa de paquetes. Requisitos de base:

- Docker CE + `docker-ce-rootless-extras` (`dockerd-rootless-setuptool.sh`,
  `dockerd-rootless.sh`), `docker compose` y `containerd.io`.
- Paquetes APT instalados una sola vez en esta sesión (no habilitan servicios ni puertos):
  `uidmap`, `slirp4netns`, `passt`, `fuse-overlayfs` (arrastraron `libsubid4` y `libslirp0`).
- `nvidia-container-toolkit` 1.20.2-1 y driver NVIDIA >= 570.169 (aquí `580.196.07`).
- `Linger=yes` para `bd` (`/var/lib/systemd/linger/bd`), `/etc/subuid` y `/etc/subgid`
  con `bd:165536:65536`.
- Contexto `rootless` por defecto en `~/.docker/config.json`; servicio de usuario
  `~/.config/systemd/user/docker.service` generado por `dockerd-rootless-setuptool.sh`.

```bash
sudo apt-get install -y --no-install-recommends uidmap slirp4netns passt fuse-overlayfs
```

Crear la estructura en `datadrive`:

```bash
ROOT=/mnt/datadrive/hackbrian/docker_rootless
mkdir -p "$ROOT"/{data,tmp,config,logs,isaac_sim_cache}
chmod 700 "$ROOT"   # en esta máquina: 2700 bd:bd, igual que /mnt/datadrive/hackbrian
```

`~/.config/docker/daemon.json` (es el `daemon.json` del daemon **rootless**; no tocar
`/etc/docker/daemon.json` del rootful):

```json
{
    "data-root": "/mnt/datadrive/hackbrian/docker_rootless/data",
    "features": {
        "cdi": true
    },
    "runtimes": {
        "nvidia": {
            "args": [],
            "path": "nvidia-container-runtime"
        }
    },
    "dns": [
        "146.83.123.125",
        "8.8.8.8",
        "1.1.1.1"
    ]
}
```

`/mnt/datadrive/hackbrian/docker_rootless/config/nvidia-config.toml` (la clave para
rootless es `no-cgroups = true`: el daemon rootless no tiene permiso sobre los cgroups del
host):

```toml
disable-require = false
supported-driver-capabilities = "compat32,compute,display,graphics,ngx,utility,video"

[nvidia-container-cli]
environment = []
ldconfig = "@/sbin/ldconfig.real"
load-kmods = true
no-cgroups = true

[nvidia-container-runtime]
log-level = "info"
mode = "auto"
runtimes = ["runc", "crun"]

[nvidia-container-runtime.modes]

[nvidia-container-runtime.modes.cdi]
annotation-prefixes = ["cdi.k8s.io/"]
default-kind = "nvidia.com/gpu"
spec-dirs = ["/etc/cdi", "/var/run/cdi"]

[nvidia-container-runtime.modes.csv]
mount-spec-path = "/etc/nvidia-container-runtime/host-files-for-container.d"

[nvidia-container-runtime.modes.legacy]
cuda-compat-mode = "ldconfig"

[nvidia-container-runtime-hook]
path = "nvidia-container-runtime-hook"
skip-mode-detection = false

[nvidia-ctk]
path = "nvidia-ctk"
```

Override de systemd de usuario en
`~/.config/systemd/user/docker.service.d/override.conf`:

```ini
[Service]
Environment="TMPDIR=/mnt/datadrive/hackbrian/docker_rootless/tmp"
Environment="NVIDIA_CTK_CONFIG_FILE_PATH=/mnt/datadrive/hackbrian/docker_rootless/config/nvidia-config.toml"
Environment="DOCKERD_ROOTLESS_ROOTLESSKIT_NET=slirp4netns"
Environment="DOCKERD_ROOTLESS_ROOTLESSKIT_MTU=1500"
Environment="DOCKERD_ROOTLESS_ROOTLESSKIT_DETACH_NETNS=true"
Environment="DOCKERD_ROOTLESS_ROOTLESSKIT_DISABLE_HOST_LOOPBACK=false"
ExecStartPre=/usr/bin/mountpoint -q /mnt/datadrive
```

`ExecStartPre` evita que el daemon arranque si `datadrive` no está montado (el `fstab`
tiene `nofail`) y escriba en `/`. Aplicar y verificar:

```bash
systemctl --user daemon-reload
systemctl --user restart docker
systemctl --user is-enabled docker    # enabled
systemctl --user is-active docker     # active
docker context show                   # rootless
docker info --format 'Root={{.DockerRootDir}} Driver={{.Driver}} Server={{.ServerVersion}}'
# Root=/mnt/datadrive/hackbrian/docker_rootless/data Driver=overlayfs Server=29.10.1
docker info 2>&1 | grep -iE 'cdi:|rootless|Runtimes:'
# cdi: nvidia.com/gpu=0, nvidia.com/gpu=GPU-..., nvidia.com/gpu=all
# Runtimes: io.containerd.runc.v2 nvidia runc
```

El paquete de NVIDIA trae el CDI del sistema en `/run/cdi/nvidia.yaml` (y
`/var/run/cdi/nvidia.yaml`); el `docker info` rootless lista los dispositivos CDI
`nvidia.com/gpu=...`. Si faltara en otra máquina: `nvidia-ctk cdi generate` y reiniciar
el daemon rootless. En esta máquina se verificó GPU por CDI (`--device
nvidia.com/gpu=all`), por runtime (`--runtime=nvidia`) y por la reserva de GPU de Compose
(`deploy.resources.reservations`).

**Limitación de red rootless:** con `slirp4netns --detach-netns`, `--network=host` da
salida a internet por NAT rootless, pero el contenedor no es alcanzable desde el host o
la LAN ni comparte multicast/DDS con el host, con el Docker rootful ni con otros equipos.
Isaac Sim con descarga de assets funciona; para ROS 2/DDS entre Isaac y
`visuomotor_ros2` ambos deben estar en el mismo daemon rootless, o usar el daemon rootful.

### 2.1 Conexión DDS con `visuomotor_ros2` en Docker rootless ($N \ge 2$ para RL)

Para que un único contenedor `visuomotor_ros2` vea todas las instancias de Isaac Sim
(dominios `ROS_DOMAIN_ID` 42, 43, … con `ROS_LOCALHOST_ONLY=1` y `rmw_cyclonedds_cpp`),
ambos contenedores se ejecutan en el **mismo daemon rootless** con `network_mode: host`
(comparten el netns de `slirp4netns`, incluido `lo`).

```bash
cd /mnt/datadrive/hackbrian/visuomotor_ros2
# 1. Construir la imagen de desarrollo en el daemon rootless y levantar visuomotor_ros2
docker compose -f docker/dev/compose.yaml -f docker/dev/compose.rootless.yaml up -d --build
# 2. Compilar el workspace ROS 2 (sin `-u 1000`: en rootless UID 0 del contenedor = bd en el host)
docker exec -w /ros visuomotor_ros2 bash -c \
    "source /opt/ros/jazzy/setup.bash && source /tmp/xarm_ws/install/setup.bash && colcon build --symlink-install"
```

Detalles clave del perfil rootless (`docker/dev/compose.rootless.yaml`):
- **UID/GID:** en rootless el UID 0 del contenedor es `bd` (1001) y el UID 1000 es un subuid
  (`166535`) sin permiso de escritura en `/ros`. Por eso el contenedor corre como UID 0 y
  los comandos usan `docker exec -w /ros visuomotor_ros2 ...` (sin `-u 1000`).
  `run_headless_system.sh`, `rl_sim_session.sh` y `eval_sharded.sh` detectan rootless
  automáticamente.
- **Sin `CYCLONEDDS_URI`:** `cyclonedds.xml` fija la interfaz `wlo1` del equipo original, que
  no existe en el netns de `slirp4netns`. `VISUOMOTOR_DDS_PROFILE=rootless` evita que
  `/ros/.bashrc` lo exporte; con `ROS_LOCALHOST_ONLY=1`, CycloneDDS usa `lo` limpiamente.

**Verificación con $N = 2$ instancias (dominios 42 y 43, 2026-12-17):**

```bash
# Terminal 1 (o en tmux): lanzar 2 instancias de Isaac Sim con cámara nativa (1280x720) + pila cartesiana
ISAAC_CONTAINER=isaac-sim-6.0-x11 CAMERA_RESOLUTION=native \
    ./tools/sim/run_headless_system.sh sim-only --instances 2 --stage object_picking.usda

# Terminal 2: comprobar /clock y /rgb en cada dominio desde el único contenedor visuomotor_ros2
for d in 42 43; do
  echo "=== Domain $d ==="
  docker exec visuomotor_ros2 bash -c \
    "source /opt/ros/jazzy/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$d && timeout 6 ros2 topic hz /clock"
  docker exec visuomotor_ros2 bash -c \
    "source /opt/ros/jazzy/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$d && timeout 7 ros2 topic hz /rgb"
done

# Detener limpio y liberar VRAM
ISAAC_CONTAINER=isaac-sim-6.0-x11 ./tools/sim/run_headless_system.sh stop
```

Resultados medidos en `practicas-Disc` (RTX 4090, `object_picking.usda`, `CAMERA_RESOLUTION=native`):
- **Dominio 42:** `/clock` 28,0 Hz (ventana 144), `/rgb` 19,4 Hz (1280×720 `rgb8`, ventana 100), pila cartesiana (`/joint_states`, `/current_pose`, `/target_frame`) activa.
- **Dominio 43:** `/clock` 27,4 Hz (ventana 140), `/rgb` 19,4 Hz (1280×720 `rgb8`, ventana 102), pila cartesiana activa.
- **Aislamiento (Dominio 44):** solo `/parameter_events` y `/rosout` (cero fuga entre dominios).
- **VRAM:** 8,7 GiB / 24,6 GiB con las 2 instancias nativas activas; 86 MiB tras `stop`.

**Dependencia faltante para `new_world_3.usda` (`/isaac-sim/husky_standalone_5/`):** con
`new_world_3.usda`, `/clock` publicó a ~57 Hz en ambos dominios, pero `/rgb` e `/isaac/joint_states`
no aparecieron porque `others/husky_A200_robot.usd` referencia `@/isaac-sim/husky_standalone_5/payloads/base.usda@`
y `Physics/physx.usda` (que vivían en la capa escribible de `isaac-sim-6.0-wayland` en el portátil).
Sin esa carpeta, `/World/husky_A200_robot/Geometry` queda sin definir y `lite6_cam` no se instancia.
Una vez copiada `/isaac-sim/husky_standalone_5/` al contenedor, el comando de arriba funciona sin
`--stage object_picking.usda` (usando `new_world_3.usda` por defecto).

## 3. Instalación de Isaac con el instalador del repo

Comandos para esta máquina (rootless, `bd`). El contenedor `isaac-sim-6.0-x11` ya existe:
`create` lo rechaza y nunca lo reemplaza. En una máquina nueva los mismos pasos lo crean
desde cero:

```bash
cd /mnt/datadrive/hackbrian/visuomotor_ros2
export ISAAC_NAME=isaac-sim-6.0-x11
export ISAAC_CACHE_ROOT=/mnt/datadrive/hackbrian/docker_rootless/isaac_sim_cache
export ROBO_IMITATE_DIR=/mnt/datadrive/hackbrian/robo_imitate
export DISPLAY=:20.0
# Opcional: copia de cookie fuera de la caché (por defecto $ISAAC_CACHE_ROOT/x11/xauthority).
# En esta máquina el contenedor actual usa el archivo de config/:
export ISAAC_XAUTH_COPY=/mnt/datadrive/hackbrian/docker_rootless/config/xauthority

docker/isaac/isaac_container.sh check          # detecta rootful/rootless, GPU, imagen, X11...
docker/isaac/isaac_container.sh pull           # pull por digest fijo + tag 6.0.0
docker/isaac/isaac_container.sh prepare        # rootless: 1234:0 + directorios 2775
docker/isaac/isaac_container.sh refresh-x11    # copia/actualiza cookie X11 (conserva inodo)
# En máquina nueva, para crear el contenedor:
# docker/isaac/isaac_container.sh create --display x11
```

`create --display x11` (o `wayland`/`auto`) hace automáticamente `prepare`,
`refresh-x11`, `build` y `docker compose -f compose.yaml -f compose.x11-cookie.yaml
--profile gui up -d --no-recreate isaac-gui`. En rootless no hay que ejecutar nada como
root ni `xhost +local:`; el `hostname` del contenedor toma `$(hostname)` (aquí
`practicas-Disc`) y debe coincidir con la entrada de `xauth list` (`practicas-Disc/unix:20`).
Si no coincide, exportar `ISAAC_HOSTNAME=<nombre-de-xauth>`; si la cookie no está en
`$XAUTHORITY`/`~/.Xauthority`, exportar `ISAAC_XAUTH_SOURCE=<archivo>`.

Equivalente manual con compose (solo como referencia; `check` y `create --dry-run`
muestran la configuración resuelta):

```bash
export ISAAC_HOSTNAME="$(hostname)"
export ISAAC_XAUTH_COPY=/mnt/datadrive/hackbrian/docker_rootless/config/xauthority
docker compose -f docker/isaac/compose.yaml \
               -f docker/isaac/compose.x11-cookie.yaml \
               --profile gui up -d --no-recreate isaac-gui
```

Prueba de la GUI (dentro de la sesión X11 de `bd` / Chrome Remote Desktop):

```bash
docker exec -it isaac-sim-6.0-x11 /isaac-sim/runapp.sh
```

Si se reinicia Chrome Remote Desktop, la cookie X11 cambia y hay que ejecutar
`refresh-x11` (o el script local `refresh_x11_cookie.sh`). Se escribe desde un contenedor
desechable con `>` (truncado) para **conservar el inodo** del bind mount: el contenedor
en marcha ve la cookie nueva sin recrearse. No reemplazar el archivo desde el host
mientras el contenedor esté montándolo.

## 4. Verificación realizada

| Prueba | Comando / resultado |
|---|---|
| Docker rootless | `docker info`: `Server=29.10.1`, `Driver=overlayfs`, `Root=/mnt/datadrive/hackbrian/docker_rootless/data`, `SecurityOptions` con `name=rootless`; `systemctl --user is-active docker` → `active`; `Linger=yes`; guarda `mountpoint` probada tras `daemon-reload`/restart. |
| GPU | `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader` → `NVIDIA GeForce RTX 4090, 580.196.07`; probado en contenedores desechables con `--device nvidia.com/gpu=all`, `--runtime=nvidia` y reserva de Compose. |
| Internet y DNS | `/etc/resolv.conf` del contenedor con `146.83.123.125`, `8.8.8.8`, `1.1.1.1`; `curl -sSI https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Sensors/RealSense/D455/rsd455.usd` → `HTTP/1.1 200 OK`; `https://nvcr.io/v2/` → `401` (esperado). |
| Usuario y X11 | `docker exec isaac-sim-6.0-x11 id` → `uid=1234(isaac-sim) gid=1234(isaac-sim) groups=1234(isaac-sim),44(video),992`; `XOpenDisplay(:20.0)` → `True` con cookie y falla sin cookie; `/home/bd/.Xauthority` intacto. |
| Caché y permisos | `ISAAC_CACHE_ROOT/...` en host `166769:bd`, directorios `2775`; dentro del contenedor `1234:0`; escritura desde UID 1234 y borrado desde `bd` probados; `isaac_container.sh prepare` idempotente (segunda ejecución sin aviso). |
| Cookie X11 | `isaac_container.sh refresh-x11` crea/actualiza la copia (`640`, host `166769:bd`) manteniendo el número de inodo entre ejecuciones; el UID 1234 la lee dentro del contenedor. |
| Instalador rootless | `isaac_container.sh check` → `check: sin errores` (con las variables de esta máquina); `create --display x11 --dry-run` resuelve `compose.yaml + compose.x11-cookie.yaml`; `create --display x11` probado de punta a punta con contenedor temporal (`COMPOSE_PROJECT_NAME=isaac-test-script`, caché y cookie temporales): arrancó y `XOpenDisplay` dio `True`; el contenedor temporal se eliminó y el `isaac-sim-6.0-x11` real no se tocó. |
| GUI | `docker exec -it isaac-sim-6.0-x11 /isaac-sim/runapp.sh` abrió `Isaac Sim Full 6.0.0` en `:20.0` (1440×900), log con `app ready`, ~2,4 GB de VRAM; se cerró `kit` tras la prueba. |
| Headless | `isaac-sim.streaming.sh --no-window` con `STAGE_NAME=new_world_3.usda` y `--exec /workspace/robo_imitate/xarm_bringup/isaac/headless_autorun.py`; el log contiene `Stage cargado exitosamente` y descargas de assets; aparecen warnings de `_MarkSprimDirty` y de resolución DLSS 128×128 sin impedir la carga; tras cerrar `kit`, GPU 85 MiB / 0 %. |
| Rootful intacto | `telegraf` sigue `Up`; `/etc/docker/daemon.json` del 2026-12-08 sin cambios; sin servicios de sistema nuevos; solo paquetes `uidmap`, `slirp4netns`, `passt`, `fuse-overlayfs` (+ dependencias) instalados a las 05:18. |

Comando headless directo usado (equivalente al bloque que
`tools/sim/run_headless_system.sh` genera para `ISAAC_CONTAINER`, pero sin ROS del host):

```bash
docker exec -d isaac-sim-6.0-x11 bash -c '
ulimit -n 524288 2>/dev/null || ulimit -n 65536 2>/dev/null || true
cd /isaac-sim || exit 1
if [ -f /isaac-sim/setup_ros_env.sh ]; then source /isaac-sim/setup_ros_env.sh; fi
export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42
export STAGE_NAME=new_world_3.usda
export LD_LIBRARY_PATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:${LD_LIBRARY_PATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES CAMERA_FRAME_SKIP=1
/isaac-sim/isaac-sim.streaming.sh --no-window \
  --/app/omni.graph.scriptnode/enable_opt_in=false \
  --/app/omni.graph.scriptnode/opt_in=true \
  --/app/runLoops/main/rateLimitEnabled=false \
  --/app/runLoops/rendering/rateLimitEnabled=false \
  --/app/player/playEveryFrame=true \
  --/persistent/simulation/minFrameRate=0 \
  --/rtx/ecoMode/enabled=true --/rtx/rt/ecoMode/enabled=true \
  --/rtx/post/aa/op=3 --/rtx/post/dlss/execMode=0 \
  --/rtx/dlss/frameGeneration=true --/rtx-transient/dlssg/enabled=true \
  --/rtx-transient/internal/dlssg/rtpt/interpolatedFrameCount=1 \
  --exec /workspace/robo_imitate/xarm_bringup/isaac/headless_autorun.py > /tmp/isaac_headless.log 2>&1
'
```

Cerrar Isaac tras una prueba: `docker exec isaac-sim-6.0-x11 pkill -TERM -f "/isaac-sim/kit/kit"`
(o `docker stop isaac-sim-6.0-x11` para detener el contenedor).

## 5. Operación diaria y problemas encontrados

```bash
# Arrancar el contenedor existente
docker start isaac-sim-6.0-x11
# Shell de Isaac
docker/isaac/isaac_container.sh shell --name isaac-sim-6.0-x11
# GUI
docker exec -it isaac-sim-6.0-x11 /isaac-sim/runapp.sh
# Refrescar cookie X11 (Chrome Remote Desktop reiniciado)
ISAAC_CACHE_ROOT=/mnt/datadrive/hackbrian/docker_rootless/isaac_sim_cache \
ISAAC_XAUTH_COPY=/mnt/datadrive/hackbrian/docker_rootless/config/xauthority \
docker/isaac/isaac_container.sh refresh-x11
# Detener
docker stop isaac-sim-6.0-x11
```

Problemas y soluciones:

- **UID/GID rootless y `prepare`:** en rootless el UID 1234 del contenedor es el subuid
  `166769` en el host y el GID 0 es `bd` (`1001`). El `chown -R 1234:1234` original y la
  comprobación `stat -c %u == 1234` hacían que `prepare` viera siempre `166769 != 1234`,
  rehiciera el `chown` y dejara el grupo `166769` sin escritura para `bd`. La solución
  implementada en el script es comprobar dentro del contenedor y aplicar
  `chown -R 1234:0` + `chmod 2775` a los directorios (host `166769:bd`, dentro `1234:0`).
- **X11 sin `xhost`:** la cookie se copia a un archivo con dueño `1234:0` (rootless) o
  `1234:1234` (rootful) y modo `640`; `hostname` del contenedor = nombre de `xauth list`.
  Si se reinicia la sesión gráfica cambia la cookie; `refresh-x11` la actualiza
  conservando el inodo. Si `XAUTHORITY` no es `~/.Xauthority`, exportarlo o usar
  `ISAAC_XAUTH_SOURCE`.
- **Montaje `nofail` de `datadrive`:** sin la guarda `ExecStartPre=/usr/bin/mountpoint -q
  /mnt/datadrive`, un arranque sin `datadrive` haría que Docker rootless escriba la imagen
  en `/`. La guarda está en el override de systemd y se probó.
- **DNS explícitos:** `daemon.json` fija `146.83.123.125`, `8.8.8.8` y `1.1.1.1`; con
  `slirp4netns` la resolución y la salida a S3 de NVIDIA funcionan.
- **CDI y `no-cgroups`:** `nvidia-container-toolkit` en rootless necesita
  `no-cgroups = true` en `nvidia-config.toml`; `features.cdi=true` y el runtime `nvidia`
  en `daemon.json`. Verificado con GPU real en RTX 4090.
- **Docker 29 y digest:** `docker image inspect .Id` de la base puede mostrar el digest
  de manifiesto (`68735a60...`), no el config digest (`8fb4b3a4df6f...`). `check` compara
  `RepoDigests`; `docker buildx imagetools inspect --raw` sobre el manifiesto amd64
  confirmó el config digest. No usar `.Id` como comprobación de ID.
- **Proyecto compose fijo:** `compose.yaml` declara `name: isaac-sim-6`. Si ya existe otro
  contenedor del mismo proyecto/servicio con otro `ISAAC_NAME`, `docker compose up
  --no-recreate` lo reutilizaría; el script ahora lo detecta y se niega a crear nada con
  un nombre distinto mientras exista el anterior (no borra ni reemplaza).
- **`run_headless_system.sh` completo:** verificado el 2026-12-17 con `visuomotor_ros2` en el
  mismo daemon rootless (`docker/dev/compose.rootless.yaml`) y $N = 2$ instancias (dominios 42
  y 43; ver §2.1). Pendiente copiar `/isaac-sim/husky_standalone_5/` desde el portátil para
  que `new_world_3.usda` instancie `lite6_cam`.
- **Tamaño en disco:** el README histórico cita 21,1 GB (registro); `docker images` en
  Docker 29 muestra 32,27 GB locales (19 capas comprimidas: 10,706 GB). `docker system
  df` al terminar: imágenes 32,27 GB, contenedor 169 MB, caché de build 10,75 GB
  (reclamable con `docker builder prune` si hace falta). Todo está en `datadrive`; `/`
  quedó con 83 GB libres.
- **Aviso de grupo 992:** `groups: cannot find name for group ID 992` en logs del
  contenedor es inocuo (grupo del host sin nombre dentro de la imagen).
- **Imágenes de prueba:** se usaron `alpine:3.20` y `ubuntu:24.04` en contenedores
  desechables para verificar CDI/runtime y se eliminaron; no quedan residuos.
- **Rootful:** no se tocó el daemon rootful ni `/etc/docker/daemon.json`; `telegraf`
  sigue corriendo allí y no es visible desde el contexto rootless. Los
  `unattended-upgrade` de las 06:18 son actualizaciones automáticas de Ubuntu ajenas a
  esta instalación.

## 6. Notas para el próximo agente

- El instalador del repo ya soporta rootful y rootless: `prepare` y `refresh-x11`/
  `create` detectan el modo. No usar la versión antigua de `prepare` (`chown
  1234:1234` + `stat %u == 1234`) en rootless; rompería la escritura de `bd` en la caché.
- No ejecutar `xhost +local:`: el flujo del script usa `compose.x11-cookie.yaml` y la
  copia de la cookie con el `hostname` correcto. En esta máquina el contenedor actual
  sigue montando `/mnt/datadrive/hackbrian/docker_rootless/config/xauthority` (ver §1).
- Mantener `ISAAC_CACHE_ROOT` y `ROBO_IMITATE_DIR` en `datadrive`. No recrear ni borrar
  `isaac-sim-6.0-x11` sin pedido explícito del usuario.
- Para ROS 2/DDS en rootless, `visuomotor_ros2` debe estar en el mismo daemon rootless;
  el contenedor rootful no es visible y `slirp4netns` no expone multicast.
- El detalle del instalador y de los modos de pantalla está en [`README.md`](README.md);
  la configuración de host y el estado de esta sesión, en este documento.
