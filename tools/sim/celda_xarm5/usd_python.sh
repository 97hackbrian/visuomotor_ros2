#!/usr/bin/env bash
# Python de Isaac Sim solo con la biblioteca de USD (pxr), sin abrir Kit: arranca en un segundo. Uso: bash usd_python.sh script.py ...
L=$(ls -d /isaac-sim/extscache/omni.usd.libs* | head -1)
export PYTHONPATH="$L:${PYTHONPATH:-}" LD_LIBRARY_PATH="$L/bin:/isaac-sim/kit:/isaac-sim/kit/python/lib:${LD_LIBRARY_PATH:-}" PYTHONDONTWRITEBYTECODE=1
exec /isaac-sim/kit/python/bin/python3 "$@"
