# syntax=docker/dockerfile:1
# ==============================================================================
# Isaac Sim 6.0 para visuomotor_ros2
# ==============================================================================
# Réplica reproducible del contenedor `isaac-sim-6.0-wayland`. Uso recomendado:
#   docker/isaac/isaac_container.sh build
# La imagen es la misma con Docker rootful o rootless; el script se encarga del
# dueño de las cachés (1234:1234 en rootful, 1234:0 + 2775 en rootless) y del
# acceso X11 por cookie (compose.x11-cookie.yaml, sin xhost +local:).
# Solo Isaac Sim: ROS 2 y el entrenamiento van en otro contenedor (docker/dev, `visuomotor_ros2`),
# conectados por DDS en la red del host. No mezclar sus dependencias en esta imagen.
# Documentación: docker/isaac/README.md y docker/isaac/README_DOCKER_ROOTLESS.md
#
# Imagen base oficial de NVIDIA, fijada por digest. Sin internet, tras un
# `docker load` el digest puede no conservarse: usar entonces
#   --build-arg ISAAC_BASE_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0
ARG ISAAC_BASE_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0@sha256:68735a60b6c15c85e0dd0098570c6d2cc79e928f2d068ce2790aa43284ac165d

# ------------------------------------------------------------------------------
# Solo prepara los puntos de montaje con dueño
# isaac-sim (UID 1234) para que Docker no los cree como root.
# ------------------------------------------------------------------------------
FROM ${ISAAC_BASE_IMAGE}
LABEL org.opencontainers.image.title="isaac-sim 6.0.0 (visuomotor_ros2)" \
      org.opencontainers.image.description="Imagen oficial de NVIDIA con los puntos de montaje preparados" \
      visuomotor.isaac.origin="nvcr.io/nvidia/isaac-sim:6.0.0" \
      visuomotor.isaac.origin_digest="sha256:68735a60b6c15c85e0dd0098570c6d2cc79e928f2d068ce2790aa43284ac165d" \
      visuomotor.isaac.built_from="visuomotor_ros2/docker/isaac/Dockerfile"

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
