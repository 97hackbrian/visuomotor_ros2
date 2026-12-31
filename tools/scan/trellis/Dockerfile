# TRELLIS (la primera versión, microsoft/TRELLIS) para rehacer la forma fina de una herramienta escaneada a partir de su ocupación y de fotos.
# Solo la malla: no se instalan diffoctreerast ni mip-splatting (licencia Inria) ni nvdiffrast (NVIDIA, solo investigación); la salida en malla no los usa.
# Licencias (uso académico permitido; ninguna limita usar las salidas para entrenar otros modelos ni publicarlas):
#   TRELLIS código y pesos microsoft/TRELLIS-image-large: MIT. FlexiCubes modificado: Apache-2.0. DINOv2 (dinov2_vitl14_reg): Apache-2.0.
#   PyTorch (BSD), xformers (BSD), spconv (Apache-2.0), utils3d (MIT), Open3D (MIT), trimesh (MIT), easydict (LGPL-3.0, sin modificar), transformers (Apache-2.0).
# Construir (una vez):   docker build -t visuomotor_trellis:v1 tools/scan/trellis
# Los pesos se bajan la primera vez a /cache (montar /mnt/datadrive/hackbrian/modelos_cache/trellis), nunca al host.
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 TORCH_CUDA_ARCH_LIST="8.9" \
    HF_HOME=/cache/hf TORCH_HOME=/cache/torch ATTN_BACKEND=xformers SPCONV_ALGO=native
RUN apt-get update && apt-get install -y --no-install-recommends python3.10 python3-pip python3.10-dev git libgl1 libglib2.0-0 && \
    ln -sf /usr/bin/python3.10 /usr/bin/python && rm -rf /var/lib/apt/lists/*
RUN pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install spconv-cu120==2.3.6 "numpy<2" pillow imageio tqdm easydict opencv-python-headless==4.10.0.84 scipy ninja trimesh open3d==0.19.0 \
                transformers==4.46.0 safetensors huggingface_hub pyyaml
# código fijado por commit (2026-10-27) y su FlexiCubes modificado
RUN git clone https://github.com/microsoft/TRELLIS.git /opt/TRELLIS && cd /opt/TRELLIS && git checkout 193e0502b5cb3eb5997ec457d5340e95d09b158e && \
    git clone https://github.com/MaxtirError/FlexiCubes.git trellis/representations/mesh/flexicubes && \
    cd trellis/representations/mesh/flexicubes && git checkout 815e075a2a400d06c48d94c347674344ed6ae5c5
# el pip de Ubuntu 22.04 no lee el pyproject de utils3d (lo instala como "UNKNOWN"): primero se actualiza
RUN pip install -U pip setuptools wheel && pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8 && \
    python -c "import utils3d"
ENV PYTHONPATH=/opt/TRELLIS
WORKDIR /ros
