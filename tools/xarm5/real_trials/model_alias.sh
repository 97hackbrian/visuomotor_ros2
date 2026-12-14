#!/usr/bin/env bash
# Alias de modelo para los ensayos: se usa con 'source'. Define resolve_model_dir, que lee MODEL y MODEL_DIR del entorno
# y deja MODEL_DIR resuelto (ruta dentro del contenedor de la Jetson).
#   MODEL=e125 -> /ros_ws/model ; MODEL=v7 -> /ros_ws/model_v7 ; MODEL=T7_e30 -> /ros_ws/models/T7_e30 ; MODEL=T7 -> el único T7_*
# Los IDs válidos son las carpetas de deploy/jetson/models/ del PC. Sin MODEL no cambia nada. Código 2 si es inválido.
_MA_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
resolve_model_dir() {
  [ -n "${MODEL:-}" ] || return 0
  local mdir="$_MA_REPO/deploy/jetson/models" res="" d ids="" found=()
  for d in "$mdir"/*/; do [ -d "$d" ] && { d=$(basename "$d"); ids="$ids $d"; }; done
  case "$MODEL" in
    e125) res=/ros_ws/model ;;
    v7) res=/ros_ws/model_v7 ;;
    *)
      if [ -d "$mdir/$MODEL" ]; then res=/ros_ws/models/$MODEL
      else
        for d in "$mdir"/"$MODEL"_*/; do [ -d "$d" ] && found+=("$(basename "$d")"); done
        if [ "${#found[@]}" -eq 1 ]; then res=/ros_ws/models/${found[0]}
        elif [ "${#found[@]}" -gt 1 ]; then
          echo "ERROR: MODEL=$MODEL es ambiguo (${found[*]}); usa el ID completo" >&2; return 2
        else
          echo "ERROR: MODEL=$MODEL no es válido. Válidos: e125 v7${ids}" >&2; return 2
        fi
      fi ;;
  esac
  if [ -n "${MODEL_DIR:-}" ] && [ "$MODEL_DIR" != "$res" ]; then
    echo "ERROR: MODEL=$MODEL ($res) y MODEL_DIR=$MODEL_DIR no coinciden" >&2; return 2
  fi
  MODEL_DIR=$res
}
