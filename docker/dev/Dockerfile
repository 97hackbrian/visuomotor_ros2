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
#   - El workspace /tmp/xarm_ws del original (xarm_ros2, cartesian_controllers y topic_based_ros2_control,
#     compilados a mano, sin commit registrado) no se incluye. Solo lo usan las verificaciones de lazo cerrado
#     simulado (AGENTS §7, comando 18).
#
# Uso (desde la raíz del repo; crea el contenedor `visuomotor_ros2` con el repo montado en /ros):
#   docker compose -f docker/dev/docker-compose.yml up -d --build
#   docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "colcon build --symlink-install"
# Solo para entrenar, sin ROS: visuomotor_core/environment_train.yml (conda).
# ==============================================================================

ARG BASE_IMAGE=osrf/ros:jazzy-desktop-full@sha256:ae7ad3ac243da1dfd8bd402a2fa08e149ffbf7a385013bd8ef798d0800accdc8
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1

# 1. Paquetes del sistema y de ROS que se agregaron al contenedor original (historial de apt).
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-transforms3d qt5ct libnss-mdns \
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

RUN echo "source /opt/ros/jazzy/setup.bash" >> /etc/bash.bashrc
WORKDIR /ros
