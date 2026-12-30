# F5: refinado del escaneo (gsplat 2DGS + TSDF). Solo para practicas-Disc; nada se instala en el host.
# Licencias (uso academico permitido): CUDA base (NVIDIA EULA), PyTorch (BSD-3), gsplat (Apache-2.0), Open3D (MIT),
# trimesh (MIT), xatlas-python (MIT), usd-core (Apache-2.0 modificada), OpenCV (Apache-2.0), numpy/scipy (BSD), imageio (BSD-2), plyfile (GPL-3.0, solo E/S).
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=16
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-dev git ninja-build \
      libgl1 libglib2.0-0 libgomp1 libegl1 libx11-6 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --upgrade pip wheel setuptools && \
    pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 && \
    pip install numpy==1.26.4 scipy opencv-python-headless==4.10.0.84 open3d==0.19.0 trimesh xatlas imageio plyfile tqdm jaxtyping rich
# gsplat compilado para sm_89 al construir la imagen (sin JIT en cada corrida)
RUN pip install --no-build-isolation "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3"
WORKDIR /work
# Refinado (tools/scan/refine): USD de la herramienta. usd-core: licencia Tomorrow Open Source Technology (Apache-2.0 modificada).
RUN pip install usd-core==25.5.1
