# syntax=docker/dockerfile:1
# ==============================================================================
# Isaac Sim 6.0 para visuomotor_ros2 (multi-stage: base | ros | full)
# ==============================================================================
# Réplica reproducible del contenedor `isaac-sim-6.0-wayland`. Uso recomendado:
#   tools/sim/isaac_container/isaac_container.sh build --target base|ros|full
# Documentación: tools/sim/isaac_container/README.md
#
# Imagen base oficial de NVIDIA, fijada por digest. Sin internet, tras un
# `docker load` el digest puede no conservarse: usar entonces
#   --build-arg ISAAC_BASE_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0
ARG ISAAC_BASE_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0@sha256:68735a60b6c15c85e0dd0098570c6d2cc79e928f2d068ce2790aa43284ac165d

# ------------------------------------------------------------------------------
# base: lo que usa este repo. Solo prepara los puntos de montaje con dueño
# isaac-sim (UID 1234) para que Docker no los cree como root.
# ------------------------------------------------------------------------------
FROM ${ISAAC_BASE_IMAGE} AS base
LABEL org.opencontainers.image.title="isaac-sim 6.0.0 (visuomotor_ros2)" \
      org.opencontainers.image.description="Imagen oficial de NVIDIA con los puntos de montaje preparados" \
      visuomotor.isaac.origin="nvcr.io/nvidia/isaac-sim:6.0.0" \
      visuomotor.isaac.origin_digest="sha256:68735a60b6c15c85e0dd0098570c6d2cc79e928f2d068ce2790aa43284ac165d" \
      visuomotor.isaac.built_from="visuomotor_ros2/tools/sim/isaac_container/Dockerfile"

USER root
# Solo carpetas nuevas (vacías) y sus padres; nunca chown -R sobre /isaac-sim
# (duplicaría GB en una capa nueva).
RUN mkdir -p /isaac-sim/.cache \
             /isaac-sim/.nv/ComputeCache \
             /isaac-sim/.nvidia-omniverse/logs \
             /isaac-sim/.nvidia-omniverse/config \
             /isaac-sim/.local/share/ov/data \
             /isaac-sim/.local/share/ov/pkg \
             /isaac-sim/kit/cache \
             /workspace/robo_imitate \
 && chown isaac-sim:isaac-sim /isaac-sim/.nv /isaac-sim/.nvidia-omniverse /isaac-sim/.local \
             /isaac-sim/.local/share /isaac-sim/.local/share/ov /workspace \
 && chown -R isaac-sim:isaac-sim \
             /isaac-sim/.cache /isaac-sim/.nv/ComputeCache \
             /isaac-sim/.nvidia-omniverse/logs /isaac-sim/.nvidia-omniverse/config \
             /isaac-sim/.local/share/ov/data /isaac-sim/.local/share/ov/pkg \
             /isaac-sim/kit/cache /workspace/robo_imitate

ENV ACCEPT_EULA=Y \
    PRIVACY_CONSENT=Y

USER isaac-sim
WORKDIR /isaac-sim
# Se mantiene el ENTRYPOINT de NVIDIA; compose lo cambia a bash como el original.

# ------------------------------------------------------------------------------
# ros: base + ROS 2 Jazzy por apt, como el contenedor original (sin probar aquí)
# ------------------------------------------------------------------------------
FROM base AS ros
USER root
ENV DEBIAN_FRONTEND=noninteractive
# Si la descarga de ros.key falla, el método actual de ROS es el paquete
# `ros2-apt-source`.
RUN apt-get update \
 && apt-get install -y locales software-properties-common curl \
 && add-apt-repository -y universe \
 && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" > /etc/apt/sources.list.d/ros2.list \
 && apt-get update \
 && apt-get install -y \
        ros-jazzy-ros-base git python3-colcon-common-extensions python3-rosdep python3-vcstool \
        ros-jazzy-joint-state-publisher ros-jazzy-joint-state-publisher-gui ros-jazzy-rviz2 \
        ros-jazzy-controller-interface ros-jazzy-controller-manager ros-jazzy-xacro \
        ros-jazzy-diff-drive-controller ros-jazzy-interactive-marker-twist-server \
        ros-jazzy-joint-state-broadcaster ros-jazzy-joint-trajectory-controller ros-jazzy-joy \
        ros-jazzy-robot-localization ros-jazzy-teleop-twist-joy ros-jazzy-twist-mux \
        ros-jazzy-realsense2-description ros-jazzy-microstrain-inertial-driver \
        ros-jazzy-realsense2-camera ros-jazzy-robot-upstart ros-jazzy-urg-node \
        ros-jazzy-velodyne-driver ros-jazzy-velodyne-pointcloud \
 && rm -rf /var/lib/apt/lists/*
ENV DEBIAN_FRONTEND=
USER isaac-sim

# ------------------------------------------------------------------------------
# full: ros + paquetes pip en el Python de Kit (paridad con el original, ReinFlow).
# Riesgo: torch 2.14 en el site-packages de Kit puede chocar con el torch que
# trae Isaac; solo para paridad, no lo usa el flujo de este repo.
# ------------------------------------------------------------------------------
FROM ros AS full
USER root
COPY requirements-kit-extras.txt /tmp/requirements-kit-extras.txt
RUN /isaac-sim/python.sh -m pip install --no-cache-dir -r /tmp/requirements-kit-extras.txt \
 && rm -f /tmp/requirements-kit-extras.txt
USER isaac-sim
