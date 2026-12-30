# Refinado de los escaneos (tools/scan/refine/refine.py) en la portátil: sobre la imagen que ya tiene PyTorch con CUDA (la de DROID-SLAM,
# tools/xarm5/vio_gt/frameworks/learned) solo agrega Open3D, xatlas, trimesh y usd-core. En la PC de escritorio se usa visuomotor_scan:v2 (tools/scan/sintetico).
# Licencias (uso académico permitido): Open3D (MIT), xatlas-python (MIT), trimesh (MIT), usd-core (Apache-2.0 modificada), OpenCV (Apache-2.0), SciPy (BSD), PyYAML (MIT).
#   docker build -t visuomotor_scan_refine:v1 tools/scan/refine
FROM visuomotor_learned_vo:v1
ENV PIP_NO_CACHE_DIR=1
RUN pip install --ignore-installed "numpy<2" scipy pyyaml opencv-python-headless==4.10.0.84 open3d==0.19.0 xatlas usd-core==25.5.1
RUN pip install --no-deps trimesh rtree
WORKDIR /ros
