#!/bin/bash
# Uso: measure_phases.sh <etiqueta> <n_fases>   (mide en cada fase: RTF por /clock, Hz de /rgb, %CPU de kit y GPU)
# Espera a que la sonda [SPEED] cambie de fase; mide ~45 s dentro de la fase. Salida: <etiqueta>_phase<i>_<nombre>.*
L=$1; N=$2; DIR=$(dirname "$0"); LOG=/tmp/isaac_headless.log
for ((i=0;i<N;i++)); do
  while :; do
    ph=$(docker exec isaac-sim-6.0-wayland grep -a '^\[SPEED\] {' $LOG | tail -1 | sed -n 's/.*"phase": "\([a-z_]*\)".*/\1/p')
    cnt=$(docker exec isaac-sim-6.0-wayland grep -a -c '^\[SPEED\] {' $LOG)
    [ -n "$ph" ] && [ "$ph" != "${prev:-}" ] && break; sleep 2
  done
  prev=$ph; echo "fase $i $ph" ; sleep 15
  T=$DIR/${L}_phase${i}_${ph}
  ( docker exec isaac-sim-6.0-wayland top -b -n 3 -d 10 -w 200 > $T.top 2>&1; docker exec isaac-sim-6.0-wayland top -H -b -n 2 -d 5 -w 200 -o %CPU > $T.threads 2>&1 ) &
  ( nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 5 > $T.gpu 2>&1 & echo $! > /tmp/smi.pid; sleep 40; kill $(cat /tmp/smi.pid) ) &
  docker exec -u 1000 -w /ros visuomotor_ros2 bash -c "source /opt/ros/jazzy/setup.bash && source install/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42 && python3 tools/sim/measure_sim_rtf.py --duration 40 --warmup 1 --sim-rates" > $T.rtf 2>&1
  wait
done
