# Programa de escaneo con la D435i (tools/scan/capture): ROS 2 Jazzy + Open3D (TSDF en la GPU, CPU de respaldo) + OpenCV
# con ventana. La cámara corre aparte, con su driver (visuomotor_bringup/launch/d435i_scan_camera.launch.py).
# Licencias (uso académico permitido): ROS 2 (Apache-2.0), realsense2_camera_msgs (Apache-2.0), Open3D (MIT),
# OpenCV (Apache-2.0), numpy/scipy (BSD, de pip), PyYAML (MIT), dependencias de Open3D por pip (MIT/BSD: dash, plotly, flask, …).
#   docker build -t visuomotor_scan_capture:v1 tools/scan/capture
FROM ros:jazzy-ros-base
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip python3-yaml \
      ros-jazzy-realsense2-camera-msgs ros-jazzy-rmw-cyclonedds-cpp libgl1 libgomp1 libegl1 libx11-6 libxext6 libxrender1 libsm6 libice6 libxkbcommon-x11-0 libfontconfig1 libdbus-1-3 \
      && rm -rf /var/lib/apt/lists/*
# OpenCV de pip (4.10: el detector ChArUco nuevo, que el de apt 4.6 no tiene; ventana con Qt incluida).
# Open3D 0.19 de pip trae CUDA (solo necesita el driver de NVIDIA y --gpus all); sin GPU cae a la CPU. numpy < 2 como ROS.
RUN pip install --break-system-packages --ignore-installed "numpy<2" scipy opencv-python==4.10.0.84 open3d==0.19.0
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
WORKDIR /ros
