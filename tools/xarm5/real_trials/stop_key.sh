#!/usr/bin/env bash
# stop_key.sh: panel de "parada suave" para los ensayos con el xArm5 real.
#
# Uso (normalmente lo lanza trial_tmux.sh en el panel inferior de la sesión tmux):
#   tools/xarm5/real_trials/stop_key.sh
#
# Pulsar S (o ESPACIO / ENTER) pide la parada SUAVE del intento en curso: ejecuta
# `run_trial_fast.sh stop`, que crea la marca STOP_TRIAL en la Jetson; el vigilante
# desarma el puente y el brazo queda sostenido donde está.
#   - La parada de emergencia FÍSICA sigue mandando; esto no la reemplaza.
#   - Pulsarla entre intentos no hace nada: el vigilante borra la marca al empezar cada intento.
#
# Variables (opcionales):
#   STOP_CMD   comando de parada (defecto: <repo>/tools/xarm5/real_trials/run_trial_fast.sh stop);
#              permite probar sin robot. JETSON/CONTAINER del entorno los hereda run_trial_fast.sh.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO" || exit 1
STOP_CMD="${STOP_CMD:-$REPO/tools/xarm5/real_trials/run_trial_fast.sh stop}"

while true; do
  printf '\n\033[1;33m>>> Pulsa S (o ESPACIO / ENTER) para DETENER el intento en curso <<<\033[0m\n'
  IFS= read -rsn1 k
  case "$k" in
    s|S|' '|'') printf '\033[1;31mdeteniendo...\033[0m\n'; bash -c "$STOP_CMD"; sleep 1 ;;
    *) ;;
  esac
done
