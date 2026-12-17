# ==============================================================================
# Contenedor de desarrollo y entrenamiento de visuomotor_ros2 (PC x86_64 con GPU NVIDIA)
# ==============================================================================
# Reproduce el contenedor `visuomotor_ros2` del PC de desarrollo, con el que se entrenaron T1, T3 y T6.
# Versiones leídas de ese contenedor el 2026-12-11:
#   - Imagen base: osrf/ros:jazzy-desktop-full (digest abajo), Ubuntu 24.04.4, Python 3.12.3, ROS 2 Jazzy
#     (ros-jazzy-desktop-full 0.11.0-1noble.20260616).
#   - PyTorch 2.14.0 con CUDA 13.0 y cuDNN 9.24 (driver NVIDIA >= 580); resto de Python en requirements-train.txt.
#   - Del sistema (apt): opencv 4.6.0, scipy 1.11.4, matplotlib 3.6.3, transforms3d 0.4.1.
#   - ROS agregado a mano (apt): realsense2-camera 4.59.1, rtabmap-ros 0.23.13, imu-filter-madgwick 2.1.6,
#     rmw-cyclonedds-cpp 2.2.4, MoveIt y ros2_control (lista abajo). El repo apt de ROS solo guarda la última
#     versión, así que estos paquetes no se pueden fijar: una imagen nueva puede traer versiones más recientes.
#   - coloredlogs y humanize no están instalados: visuomotor_core.utils.logger funciona sin ellos.
#
# Diferencias con el contenedor original, a propósito:
#   - Las dependencias de Python van en el sistema; en el original, diffusers, datasets, etc. quedaron en
#     /ros/.local (HOME=/ros, dentro del repo y fuera de git).
#   - Los workspaces /tmp/xarm_ws y /opt/xarm_ws se compilan aquí en la imagen, con commits fijos recuperados de los
#     .git del contenedor original (en el original se compilaron a mano). Si el original tuvo cambios locales sobre
#     esos árboles, no se pudieron verificar y no se reproducen.
#
# Qué reproduce y estado:
#   - El contenedor `visuomotor_ros2` (servicio `visuomotor_ros2` de compose.yaml) y la imagen congelada
#     `visuomotor_ros2_vo:jazzy` (docker commit del 2026-11-17, contenedor de la cámara `visuomotor_vo_active`;
#     servicio `vo` de compose.yaml). Misma receta para ambos.
#   - Nada de esto se construyó todavía: SIN PROBAR. Pendientes de prueba en docker/README.md.
#   - Lo que no se puede fijar: las versiones apt de los paquetes ROS (el repo de ROS solo guarda la última).
#
# Uso (desde la raíz del repo; crea el contenedor `visuomotor_ros2` con el repo montado en /ros):
#   docker compose -f docker/dev/compose.yaml up -d --build
#   docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "colcon build --symlink-install"
# Solo para entrenar, sin ROS: visuomotor_core/environment_train.yml (conda).
# Índice de todos los contenedores del repo: docker/README.md
# ==============================================================================

ARG BASE_IMAGE=osrf/ros:jazzy-desktop-full@sha256:ae7ad3ac243da1dfd8bd402a2fa08e149ffbf7a385013bd8ef798d0800accdc8
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1

# 1. Paquetes del sistema y de ROS que se agregaron al contenedor original (historial de apt).
RUN apt-get update && apt-get install -y --no-install-recommends \
        git python3-pip python3-transforms3d qt5ct libnss-mdns \
        ros-jazzy-rmw-cyclonedds-cpp ros-jazzy-foxglove-bridge \
        ros-jazzy-launch-param-builder ros-jazzy-joint-state-publisher \
        ros-jazzy-gz-ros2-control ros-jazzy-diff-drive-controller ros-jazzy-position-controllers \
        ros-jazzy-ros2-control-test-assets ros-jazzy-ros-testing ros-jazzy-picknik-ament-copyright \
        ros-jazzy-moveit ros-jazzy-moveit-msgs ros-jazzy-moveit-ros-planning-interface ros-jazzy-moveit-servo \
        ros-jazzy-realsense2-camera ros-jazzy-rtabmap-odom ros-jazzy-rtabmap-ros ros-jazzy-rtabmap-rviz-plugins \
        ros-jazzy-image-transport-plugins ros-jazzy-imu-filter-madgwick \
    && rm -rf /var/lib/apt/lists/*

# 2. Python para entrenar, fijado (torch 2.14.0 con CUDA 13.0, diffusers, zarr, ...).
COPY requirements-train.txt /tmp/requirements-train.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements-train.txt && rm /tmp/requirements-train.txt

# 3. Workspaces del xArm, compilados como ROOT con commits fijos (patrón de deploy/jetson/Dockerfile.jetson).
#    Dos copias de xarm_ros2 en commits distintos son la foto fiel del contenedor original (los comandos del repo
#    usan ambas rutas); unificarlas es una mejora futura que requiere probar. Tras compilar se borran src/, build/ y
#    log/ (solo hace falta install/): se pierde `colcon build` incremental, pero la imagen queda más pequeña.
#    Cada workspace en su propio RUN (descarga y compilación separadas) para que la caché de capas sea razonable.
ARG XARM_ROS2_COMMIT=3dc2b5e8294758d96b54b15fa5920d581b7cbb3d
# Commit del submódulo xarm_sdk/cxx que apunta XARM_ROS2_COMMIT (se comprueba en el build)
ARG XARM_SDK_COMMIT=d84a2b7d533ff988bf1c2197ed50dd0d6723cf30
ARG CARTESIAN_CONTROLLERS_COMMIT=f8aad77697802d9b9ca08d044b87ce58167e4bf9
ARG TOPIC_BASED_COMMIT=aa9f9ef9525a60f8becea322537dd1d6d1bf9123
ARG XARM_ROS2_OPT_COMMIT=d837f2e17f7f36043103b367fca3af8172626245

# 3a. /tmp/xarm_ws: driver, MoveIt y descripción del xArm (rama jazzy) + controladores cartesianos + ros2_control por tópicos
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
        apt-get update && rosdep install --from-paths src --ignore-src -y && \
        colcon build --packages-select xarm_api xarm_sdk xarm_msgs xarm_description xarm_controller xarm_gazebo \
            xarm_moveit_config xarm_moveit_servo xarm_planner uf_ros_lib mbot_demo realsense_gazebo_plugin \
            cartesian_controller_base cartesian_controller_handles cartesian_controller_utilities \
            cartesian_controller_simulation cartesian_controller_tests cartesian_motion_controller \
            cartesian_compliance_controller cartesian_force_controller topic_based_ros2_control \
            --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF" && \
    rm -rf /var/lib/apt/lists/* /tmp/xarm_ws/build /tmp/xarm_ws/log /tmp/xarm_ws/src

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
