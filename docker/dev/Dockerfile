# ==============================================================================
# Contenedor de desarrollo y entrenamiento de visuomotor_ros2 (PC x86_64 con GPU NVIDIA)
# ==============================================================================
# Reproduce el contenedor `visuomotor_ros2` del PC de desarrollo (con el que se entrenaron T1, T3 y T6) tal como estaba
# el 2026-12-17, y es un superconjunto de la imagen congelada `visuomotor_ros2_vo:jazzy` (docker commit del
# 2026-11-17, contenedor de la cámara `visuomotor_vo_active`): mismo apt y mismo pip, más 4 paquetes que esa imagen no
# tiene (avahi-daemon, libavahi-core7, libdaemon0, libnss-mdns) y /opt/xarm_ws.
#
# De dónde salen las versiones (todo en docker/dev/lock/, leído del contenedor SOLO en lectura):
#   - lock/apt-packages.lock : 238 paquetes apt con versión exacta (`paquete versión manual|auto`).
#   - lock/ros-snapshots.asc : clave de los snapshots de ROS (vence 2027-06-01).
#   - lock/requirements.lock : 71 paquetes pip con versión exacta (`# directo` = los 14 pedidos a mano).
#   - Se regeneran / comparan con docker/dev/extract_recipe.sh [--check]. Índice: docker/README.md.
#   - Base: osrf/ros:jazzy-desktop-full por digest (abajo); Python 3.12.3, ROS 2 Jazzy, PyTorch 2.14.0 con CUDA 13.0.
#   - Workspaces del xArm: commits fijos recuperados de los .git del contenedor (ARG de abajo).
#
# Diferencias con el contenedor original, a propósito:
#   - Todo el pip va en el sistema; en el original, parte (diffusers, datasets, ...) quedó en /ros/.local (HOME=/ros,
#     dentro del repo y fuera de git). fsspec se fija en 2026.6.0 (la que veía el usuario 1000; el sistema tenía 2026.9.0).
#   - visuomotor_core se instala editable al arrancar el contenedor (compose.yaml), no en la imagen; el
#     `visuomotor_core.egg-info` que deja en el repo queda del UID 1000 (en el original quedó de root).
#   - Los workspaces /tmp/xarm_ws y /opt/xarm_ws se compilan aquí, no a mano. Si el original tuvo cambios locales sobre
#     esos árboles, no se pudieron verificar y no se reproducen.
#   - `pip check` del original da UN conflicto conocido (colcon-core 0.21.1 pide setuptools<80 y hay 84.0.0); aquí se
#     tolera ese y solo ese.
#   - coloredlogs y humanize no están instalados: visuomotor_core.utils.logger funciona sin ellos.
#
# Estado: SIN PROBAR. Nunca se construyó (ver docker/README.md, "Pendientes de prueba").
#
# Uso (desde la raíz del repo; crea el contenedor `visuomotor_ros2` con el repo montado en /ros):
#   docker compose -f docker/dev/compose.yaml up -d --build
#   docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "colcon build --symlink-install"
# Solo para entrenar, sin ROS: visuomotor_core/environment_train.yml (conda).
# ==============================================================================

ARG BASE_IMAGE=osrf/ros:jazzy-desktop-full@sha256:ae7ad3ac243da1dfd8bd402a2fa08e149ffbf7a385013bd8ef798d0800accdc8
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1

# 1. Paquetes apt con la versión exacta del lock. El repo de ROS solo guarda la última versión de cada paquete, así
#    que se instala desde snapshots fechados (snapshot.ubuntu.com y snapshots.ros.org). Con solo estas fuentes, una
#    simulación (`apt-get install -s`) instaló exactamente los 238 paquetes del lock y no quitó nada. Las fuentes
#    normales se apartan durante la instalación y se restauran al final, para que apt funcione igual dentro del
#    contenedor. La clave de los snapshots de ROS vence el 2027-06-01: después hay que renovar lock/ros-snapshots.asc.
ARG UBUNTU_SNAPSHOT=20261118T000000Z
ARG ROS_SNAPSHOTS="2026-09-11 2026-11-16"
COPY lock/apt-packages.lock /tmp/apt-packages.lock
COPY lock/ros-snapshots.asc /tmp/ros-snapshots.asc
RUN set -eux; \
    mkdir -p /tmp/sources.orig; \
    mv /etc/apt/sources.list.d/*.sources /tmp/sources.orig/; \
    gpg --dearmor < /tmp/ros-snapshots.asc > /usr/share/keyrings/ros-snapshots.gpg; \
    { \
        echo "Types: deb"; \
        echo "URIs: https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}"; \
        echo "Suites: noble noble-updates noble-security"; \
        echo "Components: main universe restricted multiverse"; \
        echo "Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg"; \
        echo; \
        echo "Types: deb"; \
        echo "URIs: $(for d in ${ROS_SNAPSHOTS}; do printf 'http://snapshots.ros.org/jazzy/%s/ubuntu ' "$d"; done)"; \
        echo "Suites: noble"; \
        echo "Components: main"; \
        echo "Signed-By: /usr/share/keyrings/ros-snapshots.gpg"; \
    } > /etc/apt/sources.list.d/snapshots.sources; \
    apt-get update; \
    pkgs="$(grep -v '^#' /tmp/apt-packages.lock | awk '{print $1 "=" $2}' | tr '\n' ' ')"; \
    apt-get install -y --no-install-recommends ${pkgs}; \
    grep -v '^#' /tmp/apt-packages.lock | awk '$3 == "auto" {print $1}' | xargs apt-mark auto; \
    rm /etc/apt/sources.list.d/snapshots.sources /usr/share/keyrings/ros-snapshots.gpg; \
    mv /tmp/sources.orig/*.sources /etc/apt/sources.list.d/; \
    rmdir /tmp/sources.orig; \
    rm -rf /var/lib/apt/lists/* /tmp/apt-packages.lock /tmp/ros-snapshots.asc

# 2. Python con la versión exacta del lock (torch 2.14.0 con CUDA 13.0, diffusers, zarr, ...). Sin resolver
#    dependencias: el lock ya las trae todas. `pip check` debe dar solo el conflicto conocido del original.
#    `--ignore-installed`: PyYAML 6.0.1 lo instaló Debian (apt, sin RECORD) y pip 25.x se niega a desinstalarlo;
#    con --ignore-installed la versión del lock (6.0.3) queda en /usr/local/lib/python3.12/dist-packages, que va
#    delante de /usr/lib/python3/dist-packages en sys.path. Las dependencias de apt no se tocan.
COPY lock/requirements.lock /tmp/requirements.lock
RUN set -eux; \
    pip3 install --no-cache-dir --no-deps --ignore-installed -r /tmp/requirements.lock; \
    rm /tmp/requirements.lock; \
    out="$(pip3 check || true)"; \
    rest="$(printf '%s\n' "${out}" | grep -vxF 'colcon-core 0.21.1 has requirement setuptools<80,>=30.3.0, but you have setuptools 84.0.0.' || true)"; \
    test -z "${rest}" || { echo "pip check: conflictos nuevos:"; echo "${rest}"; exit 1; }

# 3. Workspaces del xArm, compilados como ROOT con commits fijos (patrón de deploy/jetson/Dockerfile.jetson).
#    Dos copias de xarm_ros2 en commits distintos son la foto fiel del contenedor original (los comandos del repo
#    usan ambas rutas); unificarlas es una mejora futura que requiere probar. Tras compilar se borran src/, build/ y
#    log/ (solo hace falta install/): se pierde `colcon build` incremental, pero la imagen queda más pequeña.
#    Cada workspace en su propio RUN (descarga y compilación separadas) para que la caché de capas sea razonable.
#    No hay `apt-get update` ni `rosdep install`: todas las dependencias de estos workspaces ya están en
#    lock/apt-packages.lock (en el original rosdep las instaló a mano y quedaron como `manual`).
ARG XARM_ROS2_COMMIT=3dc2b5e8294758d96b54b15fa5920d581b7cbb3d
# Commit del submódulo xarm_sdk/cxx que apunta XARM_ROS2_COMMIT (se comprueba en el build)
ARG XARM_SDK_COMMIT=d84a2b7d533ff988bf1c2197ed50dd0d6723cf30
ARG CARTESIAN_CONTROLLERS_COMMIT=f8aad77697802d9b9ca08d044b87ce58167e4bf9
ARG TOPIC_BASED_COMMIT=aa9f9ef9525a60f8becea322537dd1d6d1bf9123
ARG XARM_ROS2_OPT_COMMIT=d837f2e17f7f36043103b367fca3af8172626245

# 3a. /tmp/xarm_ws: driver, MoveIt y descripción del xArm (rama jazzy) + controladores cartesianos + ros2_control por tópicos
#     No se compilan `cartesian_controller_simulation` ni `cartesian_controller_tests`: dependen de MuJoCo 3.0.0 en
#     /root/mujoco-3.0.0 (no está en la imagen ni se usa en este proyecto; la simulación es Isaac Sim).
RUN mkdir -p /tmp/xarm_ws/src && cd /tmp/xarm_ws/src && \
    git init -q xarm_ros2 && cd xarm_ros2 && \
    git remote add origin https://github.com/xArm-Developer/xarm_ros2.git && \
    git fetch -q --depth 1 origin ${XARM_ROS2_COMMIT} && git checkout -q FETCH_HEAD && \
    git submodule update -q --init --depth 1 xarm_sdk/cxx && \
    test "$(git -C xarm_sdk/cxx rev-parse HEAD)" = "${XARM_SDK_COMMIT}" && \
    cd /tmp/xarm_ws/src && git init -q cartesian_controllers && cd cartesian_controllers && \
    git remote add origin https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers.git && \
    git fetch -q --depth 1 origin ${CARTESIAN_CONTROLLERS_COMMIT} && git checkout -q FETCH_HEAD && \
    cd /tmp/xarm_ws/src && git init -q topic_based_ros2_control && cd topic_based_ros2_control && \
    git remote add origin https://github.com/PickNikRobotics/topic_based_ros2_control.git && \
    git fetch -q --depth 1 origin ${TOPIC_BASED_COMMIT} && git checkout -q FETCH_HEAD
RUN /bin/bash -c "source /opt/ros/jazzy/setup.bash && cd /tmp/xarm_ws && \
        colcon build --packages-select xarm_api xarm_sdk xarm_msgs xarm_description xarm_controller xarm_gazebo \
            xarm_moveit_config xarm_moveit_servo xarm_planner uf_ros_lib mbot_demo realsense_gazebo_plugin \
            cartesian_controller_base cartesian_controller_handles cartesian_controller_utilities \
            cartesian_motion_controller cartesian_compliance_controller cartesian_force_controller \
            topic_based_ros2_control --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF" && \
    rm -rf /tmp/xarm_ws/build /tmp/xarm_ws/log /tmp/xarm_ws/src

# 3b. /opt/xarm_ws: solo la descripción (URDF/mallas) del xArm, en otro commit de xarm_ros2 (la usa RViz2 remoto y
#     tools/xarm5/freedrive/fd_iden_payload.sh). Sin submódulos.
RUN mkdir -p /opt/xarm_ws/src && cd /opt/xarm_ws/src && \
    git init -q xarm_ros2 && cd xarm_ros2 && \
    git remote add origin https://github.com/xArm-Developer/xarm_ros2.git && \
    git fetch -q --depth 1 origin ${XARM_ROS2_OPT_COMMIT} && git checkout -q FETCH_HEAD
RUN /bin/bash -c "source /opt/ros/jazzy/setup.bash && cd /opt/xarm_ws && \
        colcon build --packages-select xarm_description \
            --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF" && \
    rm -rf /opt/xarm_ws/build /opt/xarm_ws/log /opt/xarm_ws/src

RUN echo "source /opt/ros/jazzy/setup.bash" >> /etc/bash.bashrc
WORKDIR /ros
