#!/usr/bin/env bash
# Funciones de limpieza de run_headless_system.sh (se pueden probar aparte: tests/test_sim_cleanup.py).
#
# `docker exec ... bash -c "pkill -9 -f 'lite6_cartesian'; ..."`: el texto del bash -c va en su argv, así que
# `pkill -f` encontraba (y mataba) a su propio shell y los pkill siguientes nunca corrían. Truco del corchete:
# el patrón '[l]ite6_cartesian' reconoce el proceso 'lite6_cartesian' pero no su propia línea de comandos.

# Nodos ROS que se detienen en `stop` y en el cleanup de salida
SIM_ROS_KILL_PATTERNS=(lite6_cartesian ros2_control_node pose_smoother spawner pickup_approximate rl_train_node
                       policy_node robot_state_publisher republish)
# Limpieza previa al lanzamiento de la pila cartesiana (conjunto más corto, como antes)
SIM_ROS_PRELAUNCH_PATTERNS=(ros2_control_node pose_smoother spawner pickup_approximate lite6_cartesian)

# '[x]resto' a partir de 'xresto'
sim_bracket_pattern() { printf '[%s]%s' "${1:0:1}" "${1:1}"; }

# Imprime una línea `pkill -9 -f '[p]atrón' ...` por cada patrón recibido (para embeber en un bash -c)
sim_pkill_script() {
    local p
    for p in "$@"; do
        printf "pkill -9 -f '%s' 2>/dev/null || true\n" "$(sim_bracket_pattern "$p")"
    done
}
