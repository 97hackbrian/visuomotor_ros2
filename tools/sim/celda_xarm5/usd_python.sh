#!/usr/bin/env bash
# Python de Isaac Sim solo con la biblioteca de USD (pxr), sin abrir Kit: arranca en un segundo. Uso: bash usd_python.sh script.py ...
# numpy, cv2 y yaml vienen dentro de extensiones de Isaac, y su carpeta cambia entre instalaciones: se buscan todas.
L=$(ls -d /isaac-sim/extscache/omni.usd.libs* | head -1)
B=$(ls -d /isaac-sim/{extscache,exts,kit/exts,kit/extscache}/omni.{kit.pip_archive,pip.compute,cip.pip}*/pip_prebundle 2>/dev/null | paste -sd:)
export PYTHONPATH="$L:${PYTHONPATH:-}:$B" LD_LIBRARY_PATH="$L/bin:/isaac-sim/kit:/isaac-sim/kit/python/lib:${LD_LIBRARY_PATH:-}" PYTHONDONTWRITEBYTECODE=1
exec /isaac-sim/kit/python/bin/python3 "$@"
