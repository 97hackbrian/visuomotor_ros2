# 25. Fidelidad del entorno de simulación frente al lazo de v7 (RL en simulación v2, 2026-12-17)

Contexto: ajuste con RL (DPPO) de la DP de simulación `train_500_dataV7_fixed` (entrenada con
`demonstrations_v7_done_fixed.zarr`, grabado con la GUI de Isaac el 2026-10-11). En headless la base fallaba todos los
episodios (piloto 0/3, diagnósticos 0/4 y 0/6). En lazo abierto sobre cuadros de v7 acierta con 3–5 mm, así que el
modelo y el adaptador están bien: el entorno no reproducía el lazo de control con que se grabaron las demos.

## 1. Diferencias encontradas y arreglos

Todas medidas; cada una es un parámetro del entorno (`visuomotor_ros2/config/rl_training_params.yaml`) o del lanzador.

| # | Diferencia | Medida | Arreglo |
|---|---|---|---|
| 1 | `GymROS2Env.step()` avanzaba con cada imagen | cámara a ~45 Hz sim: la política iba 2,2× más rápido que las demos | `control_period_s: 0.05` (`control_schedule.py`, calendario en tiempo sim) |
| 2 | `headless_autorun.py` forzaba la cámara a 256×256 nativos | v7: 1280×720 reducida con INTER_AREA; otro campo visual | `CAMERA_RESOLUTION=native` + `image_resize_interpolation: area` |
| 3 | El entorno publicaba en `/target_frame_raw` (pasa por `pose_smoother`) | el experto de v7 publicaba directo en `/target_frame`; el suavizador iba hasta 46 mm atrás | `target_frame_topic: "/target_frame"` |
| 4 | Estado con el cuaternión crudo del TF | qw < 0 en el 75 % de los pasos; v7 tiene qw ≥ 0 siempre | `state_quaternion_hemisphere: qw_positive` |
| 5 | Controlador cartesiano | v7 se grabó con ganancias 10/5 (el 2026-10-21 pasaron a 8/7) y reloj de pared; desde el 2026-11-01 la pila usa el reloj sim | `controller_param_names/values`: 10/5 y `solver.error_scale` 0,25, aplicados y verificados en cada reset |
| 6 | Reset solo cartesiano | la muñeca se enrollaba entre episodios (J4 −360°, en su límite; J6 ≈ +356°) y la pinza no giraba (pide −20°, queda en −4°). HOME tiene dos soluciones de muñeca; con la volteada, J6 parte en ~180° y se traba al girar ~220° | `joint_unwind_mode: home` + `home_joint_positions_deg` (solución no volteada, J4 y J6 al centro): JTC en el reset, como el recolector de v7 |
| 7 | Corte de la pinza −0,001 | en v7, action[7] vale solo 0 o −0,01; la política daba −0,002 en el aire y cerraba a 13–22 cm del objeto | `gripper_binary_closed_threshold: -0.005` (punto medio) |

Identificación del controlador (#5): `replay_sysid.py` reproduce en la sim las acciones grabadas de v7 (fase de
aproximación de los episodios 2, 3 y 9) y compara la respuesta con los estados grabados. Configuración vieja: 5,4 mm y
10° (p50); 10/5 + `error_scale` 0,25: 1,3 mm y 0,9°. El 0,25 es el equivalente con el reloj sim; al grabar v7 era 1,0
con reloj de pared.

Reset (#6) en tiempo sim: HOME con tolerancia sostenida (`reset_home_*`), desenrollado con `joint_trajectory_controller`
(cambio de controlador STRICT y vuelta al cartesiano verificada en un `finally`), asentamiento en segundos sim. Las
llamadas a servicios van por un nodo interno `<nombre>_svc` con su propio ejecutor: `rclpy.spin_until_future_complete`
deja `node.executor` puesto y la segunda llamada quedaba sin respuesta.

## 2. Validación

- **Física y lazo:** 8/8 episodios de v7 reproducidos en la sim (acciones grabadas con la pinza, objeto puesto donde
  agarró el experto, trayectoria trasladada a HOME) agarran a 0,6–2,5 mm del objeto y lo levantan 23–31 cm.
- **Base desde HOME, 10 poses del benchmark de octubre, evaluador real (`eval_policies_sim.py`):** 4/10. En octubre
  (GUI, reloj de pared, `pose_smoother`): 8/10, con agarres a 0,9–6,8 mm. Hoy los éxitos agarran a 4–15 mm y las
  fallas quedan a 11–69 mm. Con N = 10, 4/10 frente a 8/10 no es una diferencia significativa (Fisher p ≈ 0,17).
- **Brillo:** la imagen headless sale ~15 % más clara que v7 (RGB 61/51/51 frente a 52/44/45, +2,4 a +2,6 desviaciones).
  No viene de AO/reflejos (`RENDER_PROFILE=gui` da lo mismo). En lazo abierto sobre v7 con esa ganancia, el error de la
  política apenas cambia (p90 6,4 → 7,9 mm lejos del agarre; 8,0 → 9,9 cerca). Nitidez igual a v7 (DLSS no difumina).

## 3. Atajo en el dataset v7

El recolector (`pickup_approximate.py`, versión del 2026-10-11) aleatorizaba el inicio del robot (x ±5 cm, y ±10 cm,
roll/pitch/yaw ±0,1 rad) y la pose del objeto con secuencias de Halton que avanzan juntas. En 60 episodios, la posición
inicial del robot está correlacionada con la del objeto: r = 0,975 en x y 0,941 en y (residuo 7 mm y 49 mm frente a una
dispersión de 33 mm y 144 mm). La base puede inferir dónde está el objeto desde el estado inicial, sin mirar.

Decisión: evaluar siempre desde HOME (como el benchmark de octubre), que es el centro de la distribución de inicios, y
reportarlo como limitación del dataset. Empezar en la posición "correlacionada" le daría la respuesta a la política.

## 4. Herramientas y rutas

- Diagnósticos: `experiments/rl_sim_v2/diagnostics/2026-12-17/` (`oct_poses.json`, `sysid_oct10*`, `env_v2_oct10_a8`,
  `render_gui_home`).
- Render: `RENDER_PROFILE=fast|gui` y `SIM_TOPIC_WAIT_S` en `tools/sim/run_headless_system.sh` (el primer arranque con
  `gui` tarda más de 300 s).
- `install/visuomotor_ros2` es una copia aunque se use `--symlink-install`: recompilar tras cada cambio.
- El portátil admite una sola instancia con la cámara nativa; dos más la política agotaron los 8 GB de la GPU.
- Toda evaluación headless de modelos de simulación posterior al 2026-11-01 sin estos arreglos es sospechosa.

## 5. Corrida larga y lecciones de operación (2026-12-17/18)

- **Cadena supervisada en `practicas-Disc`** (`tools/sim/rl_supervisor.sh`, unidad systemd de usuario, trabajos en
  `tools/sim/jobs/`): evaluación base (300 poses test) -> entrenamiento `dppo_v7_sim_v2` (300 iteraciones o hasta el
  2026-12-19 12:00) -> evaluación final de `last/`. Mismo equipo y N = 3 en las tres etapas. Detalle de uso:
  `tools/sim/RL_SIM_README.md`.
- **Prueba corta antes de lanzar una corrida larga:** `smoke_dppo_v2_20261217` mostró que el nodo moría con
  `TypeError` al cerrar el PRIMER episodio (la firma de `_close_episode` no coincidía con `VectorRollout`). Ninguna
  prueba unitaria lo cubría; ahora `tests/test_rl_node_callbacks.py` compara las firmas de los callbacks. Sin la prueba
  corta, el supervisor habría relanzado hasta su tope de 20 reinicios. La prueba debe llegar al cierre de un episodio y
  a una reanudación (`smoke2_dppo_v2_20261217`: episodio cerrado en la iteración 2, reanudó en la 3).
- **`grasped` no mide agarre:** es `is_clamped` en algún paso, y se activa también al cerrar la pinza en el aire. En
  la validación ID de la base, 11 de 22 fracasos lo marcaron con la pinza a 18–113 mm del objeto. El éxito no se ve
  afectado (exige además 8 cm de elevación). Para el contacto: `lifted` y `min_dist_tcp_obj_m`.
- **`visibility_unknown` en `eval_poses.json`** describe la etapa de candidatos; la etapa final se validó en simulación
  (0 descartes por visibilidad). `eval_policies_sim.visibility_status()` lo distingue.
- **Ritmo con la política (N = 3, RTX 4090):** RTF efectivo ~0,22 por instancia (120 s simulados ≈ 525–581 s de pared),
  ~22 episodios de evaluación por hora. Sin la política, ~0,26 (`experiments/rl_sim_v2/render_matrix/README.md`).
