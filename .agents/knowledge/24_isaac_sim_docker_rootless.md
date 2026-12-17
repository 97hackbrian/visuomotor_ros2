# Isaac Sim 6.0 en Docker rootful y rootless

Instalación verificada el 2026-12-17 en `practicas-Disc` (usuario `bd`, UID 1001,
GPU RTX 4090, driver 580.196.07) con Docker rootless 29.10.1, y en paralelo la receta
rootful histórica (`isaac-sim-6.0-wayland`). El instalador del repo
`docker/isaac/isaac_container.sh` sirve para ambos modos y detecta el daemon solo.

## 1. Archivos y responsabilidad

| Archivo | Función |
|---|---|
| `docker/isaac/Dockerfile` | Imagen `visuomotor/isaac-sim:6.0.0`: base NVIDIA fijada por digest + puntos de montaje con dueño `isaac-sim` (capa nueva de 0 B) |
| `docker/isaac/compose.yaml` | Servicios `isaac-gui` (perfil `gui`) e `isaac-headless` (perfil `headless`); GPU por reserva NVIDIA, `network_mode: host`, shm 16 GB, cachés en `/isaac-sim/...` y `robo_imitate` |
| `docker/isaac/compose.x11-cookie.yaml` | Override de `isaac-gui`: `hostname: ${ISAAC_HOSTNAME}`, `XAUTHORITY=/isaac-sim/.Xauthority` y montaje read-only de `${ISAAC_XAUTH_COPY}` |
| `docker/isaac/.env.example` | Valores de ejemplo; compose lee `.env` junto a `compose.yaml` |
| `docker/isaac/isaac_container.sh` | `check`, `pull`, `save`, `load`, `prepare`, `build`, `create`, `refresh-x11`, `shell`, `inventory` |
| `docker/isaac/README.md` | Receta general rootful/rootless, modos de pantalla y problemas frecuentes |
| `docker/isaac/README_DOCKER_ROOTLESS.md` | Guía verificada de Docker rootless en `practicas-Disc`, configuración del host y estado de la sesión |
| `docker/README.md` | Índice de contenedores y enlace a la guía rootless |

El contenedor `isaac-sim-6.0-x11` quedó `healthy` en `practicas-Disc` (perfil `gui`,
`DISPLAY=:20.0`, hostname `practicas-Disc`), montando la caché
`/mnt/datadrive/hackbrian/docker_rootless/isaac_sim_cache` y `robo_imitate` en
`/mnt/datadrive/hackbrian/robo_imitate`. El daemon rootful no se tocó: `telegraf`
sigue activo y `/etc/docker/daemon.json` permanece intacto.

## 2. Diferencias rootful frente a rootless

Detección: `docker info --format '{{.SecurityOptions}}'` contiene `name=rootless`.
El resto del flujo (imagen, compose, perfiles, comprobaciones) es común.

| Aspecto | Rootful | Rootless (`practicas-Disc`) |
|---|---|---|
| Cachés del host (`ISAAC_CACHE_ROOT`) | Dueño `1234:1234`; `prepare` corrige con `chown -R 1234:1234` si `stat %u != 1234` | Dueño `1234:0` dentro del contenedor; directorios `2775`; en el host se ve `166769:bd` (subuid de UID 1234 y GID 0 = `bd`) |
| Comprobación de permisos en `prepare` | `stat` en el host | Se ejecuta dentro de un contenedor desechable `-u 0` (el `stat` del host siempre daría `166769 != 1234` y reharía el ajuste); comprueba `maxdepth 2` y `-perm -2775` en directorios |
| Cookie X11 (`refresh-x11`) | Copia con dueño `1234:1234`, modo `640` | Copia con dueño `1234:0`, modo `640` |
| `create` GUI | Añade `compose.x11-cookie.yaml` | Igual |
| `-u 0` en contenedor desechable | root real | Se mapea a `bd` en el host |
| Volumen de red | Normal | Con `slirp4netns --detach-netns`: salida a internet por NAT; sin puertos entrantes ni multicast/DDS hacia host/LAN/rootful |

**Por qué `1234:0` + `2775` en rootless:** `chown 1234:1234` en rootless deja el grupo
del host en un subgid al que `bd` no pertenece y le quita escritura; con `1234:0`,
el GID 0 del contenedor es el grupo primario de `bd` en el host. Los directorios con
setgid y `2775` permiten que tanto Kit (UID 1234) como `bd` creen y borren entradas.
`prepare` es idempotente: la segunda ejecución no muestra aviso ni repite el `chown`.

## 3. X11 por cookie y refresco sin recrear el contenedor

- `ISAAC_HOSTNAME` (por defecto `$(hostname)`) debe coincidir con la entrada de
  `xauth list` (en esta máquina `practicas-Disc/unix:20` para `DISPLAY=:20.0`).
- `ISAAC_XAUTH_SOURCE` por defecto es `$XAUTHORITY` o `~/.Xauthority`; el usuario `bd`
  no es legible por el UID 1234 de la imagen, por eso se copia.
- `refresh-x11` ejecuta un contenedor desechable con `-u 0`, monta el directorio de
  destino en `/c` y la fuente `:ro`, y escribe con `cat /xauthority-src > /c/$DST_NAME`
  (truncado) para **conservar el inodo** del bind mount. Un contenedor GUI ya creado
  ve la cookie nueva sin recrearse.
- Probado: `XOpenDisplay(:20.0)` dio `True` dentro del contenedor temporal antes y
  después de `refresh-x11`; `/home/bd/.Xauthority` quedó intacto. No se usa `xhost +local:`.
- Tras reiniciar Chrome Remote Desktop, la cookie cambia: ejecutar
  `isaac_container.sh refresh-x11` (o el script local `refresh_x11_cookie.sh`).

## 4. Imagen y verificación de digest (Docker 29)

- Digest de manifiesto fijado:
  `nvcr.io/nvidia/isaac-sim@sha256:68735a60b6c15c85e0dd0098570c6d2cc79e928f2d068ce2790aa43284ac165d`.
- Config digest verificado (amd64): `sha256:8fb4b3a4df6f332cae0849b972dd024c2d312c9348e24f7b38ae2f1968c007d2`
  (19 capas, 10.706 GB comprimidos).
- `pull` descarga por `ISAAC_IMAGE@ISAAC_DIGEST`, hace `docker tag` a
  `nvcr.io/nvidia/isaac-sim:6.0.0` y comprueba que el digest aparezca en `RepoDigests`.
- En Docker 29 `docker image inspect .Id` de la base puede mostrar el digest de
  manifiesto (`68735a60...`), no el config digest (`8fb4b3a4...`); no usar `.Id` para
  comparar. Tamaño local observado: 32,27 GB (vs. ~21 GB del registro); la imagen
  derivada `visuomotor/isaac-sim:6.0.0` se construyó sin agregar bytes.
- Sin internet tras `docker load`, fijar `ISAAC_BASE_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0`
  (o `--build-arg ISAAC_BASE_IMAGE=...`), porque `load` puede no conservar el digest de la base.

## 5. Proyecto compose y protección de contenedores existentes

`compose.yaml` declara `name: isaac-sim-6`; `COMPOSE_PROJECT_NAME` lo sobrescribe.
Con `--no-recreate`, si ya existe otro contenedor del mismo proyecto/servicio con
otro `ISAAC_NAME`, compose lo reutilizaría silenciosamente. Por eso `create` consulta
las etiquetas `com.docker.compose.project` / `service` antes de crear, avisa en
`--dry-run` y rechaza en la ejecución real. `create` nunca borra ni reemplaza un
contenedor con el nombre pedido.

## 6. Configuración del host rootless (no la crea el instalador)

Detalle completo y comandos en `docker/isaac/README_DOCKER_ROOTLESS.md` §2. Resumen:

- Paquetes: `uidmap`, `slirp4netns`, `passt`, `fuse-overlayfs`; `Linger=yes` para `bd`;
  `/etc/subuid` y `/etc/subgid` con `bd:165536:65536`.
- `~/.config/docker/daemon.json` (rootless): `data-root` en
  `/mnt/datadrive/hackbrian/docker_rootless/data`, `features.cdi=true`, runtime
  `nvidia` y DNS `146.83.123.125`, `8.8.8.8`, `1.1.1.1`.
- `/mnt/datadrive/hackbrian/docker_rootless/config/nvidia-config.toml`:
  `no-cgroups = true` (clave para GPU en rootless).
- Override systemd de usuario (`~/.config/systemd/user/docker.service.d/override.conf`):
  `TMPDIR` en datadrive, `NVIDIA_CTK_CONFIG_FILE_PATH`, red rootless
  (`slirp4netns`, `MTU=1500`, `DETACH_NETNS=true`, `DISABLE_HOST_LOOPBACK=false`) y
  `ExecStartPre=/usr/bin/mountpoint -q /mnt/datadrive` para no escribir en `/` si
  `datadrive` (`nofail`) no está montado.
- `systemctl --user daemon-reload && systemctl --user restart docker`; verificar
  `systemctl --user is-active docker`, `docker context show` (`rootless`) y
  `docker info --format '{{.DockerRootDir}}'`.

## 7. Red rootless y conexión DDS con `visuomotor_ros2` ($N \ge 2$)

Con `slirp4netns --detach-netns`, `--network=host` permite salida a internet desde el
contenedor (DNS y descarga de assets de NVIDIA verificados con HTTP 200), pero:
- no acepta conexiones entrantes desde el host ni la LAN;
- no comparte multicast/DDS con el host, el daemon rootful ni otros equipos;
- los contenedores rootless solo son visibles dentro de su daemon.

**Solución verificada el 2026-12-17:** construir y levantar `visuomotor_ros2` (`visuomotor_ros2:dev`)
en el **mismo daemon rootless** con `docker/dev/compose.yaml` + `docker/dev/compose.rootless.yaml`.
Ambos contenedores comparten el netns de `slirp4netns` (`lo`/`tap0`):
- En rootless el UID 0 del contenedor se mapea a `bd` (1001) y el UID 1000 a un subuid sin permiso
  en `/ros`; por eso el contenedor corre como UID 0 y los comandos se lanzan sin `-u 1000`.
  `run_headless_system.sh`, `rl_sim_session.sh` y `eval_sharded.sh` detectan rootless automáticamente.
- `VISUOMOTOR_DDS_PROFILE=rootless` evita cargar `cyclonedds.xml` (que fija `wlo1`, ausente en slirp).
- **Verificación $N = 2$ (dominios 42 y 43, `ROS_LOCALHOST_ONLY=1`, `rmw_cyclonedds_cpp`, `CAMERA_RESOLUTION=native`):**
  con `ISAAC_CONTAINER=isaac-sim-6.0-x11 CAMERA_RESOLUTION=native ./tools/sim/run_headless_system.sh sim-only --instances 2 --stage object_picking.usda`,
  el único `visuomotor_ros2` vio `/clock` (28,0 / 27,4 Hz), `/rgb` (19,4 / 19,4 Hz a 1280×720 `rgb8`),
  `/isaac/joint_states` y la pila cartesiana (`/joint_states`, `/current_pose`, `/target_frame`) en ambos
  dominios, con dominio 44 aislado (cero fuga) y 8,7 GiB / 24,6 GiB de VRAM en la RTX 4090.
- **Dependencia faltante de `new_world_3.usda`:** `others/husky_A200_robot.usd` referencia
  `@/isaac-sim/husky_standalone_5/payloads/base.usda@` y `Physics/physx.usda` (de la capa escribible de
  `isaac-sim-6.0-wayland` en el portátil). Sin `/isaac-sim/husky_standalone_5/`, `Geometry` queda sin
  definir y `lite6_cam` (brazo, `/rgb` e `/isaac/joint_states`) no se instancia aunque `/clock` sí
  publiques a ~57 Hz. Copiar esa carpeta desde el portátil antes de lanzar RL con `new_world_3.usda`.

## 8. Comandos y pruebas

En `practicas-Disc` (rootless):

```bash
export ISAAC_NAME=isaac-sim-6.0-x11
export ISAAC_CACHE_ROOT=/mnt/datadrive/hackbrian/docker_rootless/isaac_sim_cache
export ROBO_IMITATE_DIR=/mnt/datadrive/hackbrian/robo_imitate
export ISAAC_XAUTH_COPY=/mnt/datadrive/hackbrian/docker_rootless/config/xauthority
export DISPLAY=:20.0

docker/isaac/isaac_container.sh check
docker/isaac/isaac_container.sh create --display x11 --dry-run   # no crea: el nombre ya existe
docker/isaac/isaac_container.sh refresh-x11
docker/isaac/isaac_container.sh shell --name isaac-sim-6.0-x11
```

Verificaciones hechas:
- `bash -n docker/isaac/isaac_container.sh` OK.
- `check` con las variables de esta máquina: sin errores; detecta rootless, RTX 4090
  driver 580.196.07, digest correcto, `robo_imitate` y cookie X11 con entrada para `:20.0`.
- `prepare` en caché temporal: host `166769:bd`, directorios `2775`; segunda pasada
  idempotente.
- `refresh-x11` en copia temporal: dueño `166769:bd`, modo `640`, inodo conservado
  entre dos ejecuciones; lectura desde UID 1234 dentro de un contenedor.
- `create --display x11` de punta a punta con `COMPOSE_PROJECT_NAME=isaac-test-script`,
  nombre, caché y cookie temporales: arrancó y `XOpenDisplay` dio `True`; contenedor
  temporal eliminado; `isaac-sim-6.0-x11` real no se tocó.
- Dry-run headless rootless y rootful; `check` y dry-run rootful (solo lectura con
  `DOCKER_HOST=unix:///var/run/docker.sock`) detectaron rootful y `data-root`
  `/var/lib/docker`.
- Instalación real: GUI abrió `Isaac Sim Full 6.0.0` en `:20.0`; headless cargó
  `new_world_3.usda`; warnings de `_MarkSprimDirty` y DLSS 128×128 no impiden la carga;
  tras cerrar `kit`, GPU en 85 MiB / 0 %. Disco: `/` con 83 GB libres tras la
  instalación; `docker system df`: imágenes 32,27 GB, contenedor ~169 MB, caché de
  build 10,75 GB (reclamable con `docker builder prune`).

## 9. Lecciones

1. No adaptar rootless copiando la receta rootful con `chown 1234:1234`: rompe la
   escritura en el host y la comprobación `stat %u == 1234` nunca se cumple.
2. En rootless los permisos se verifican dentro del espacio de nombres del contenedor;
   en el host el UID 1234 se ve como subuid (`subuid_start + 1233`).
3. Para X11 no hace falta `xhost +local:`; la cookie se copia con `hostname` correcto
   y el refresco se escribe truncando dentro de un contenedor para no cambiar el inodo
   del bind mount.
4. Fijar la imagen por digest y verificar `RepoDigests`: el `.Id` local en Docker 29 no
   es el config digest.
5. Antes de `create`, comprobar el proyecto compose: `--no-recreate` puede reutilizar
   otro contenedor del mismo proyecto/servicio con distinto `ISAAC_NAME`.
6. La guarda `ExecStartPre mountpoint` en el override de systemd evita que el daemon
   rootless arranque sobre `/` si falla el montaje de `datadrive`.
