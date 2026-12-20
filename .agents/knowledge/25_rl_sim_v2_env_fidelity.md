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
  No viene de AO/reflejos (`RENDER_PROFILE=gui` da lo mismo): **viene de la escena** (2026-12-18, a partir de lo que
  recordó el usuario). `new_world_3.usda` se guardó por última vez el 2026-10-26, después de v7 (copia del 11-10); la
  versión de la grabación no se conservó. **Después de v7 el robot se trasladó dentro de la escena:** la base Husky con
  el brazo pasó de (0, −0,917, 0,20) a (−0,734, −0,836, 0,129) y la mesa con ella (la mesa es la placa superior del Husky) (límites de aparición del recolector:
  x 0,25..0,365 / y −0,64..−1,14 en `86057cb` del 11-10; x −0,35..−0,52 / y −0,56..−1,08 desde `6f5750c` del 28-10).
  Las plantas (`mini_farm_1`, `_34991_GEO_2`) y las luces no se movieron; el terreno se aplanó (`surface` z 0,4 → 0,11)
  y se reagruparon objetos (`others`). El benchmark de octubre (27-10) y v8 (01-11) ya son de la posición nueva. En el primer cuadro,
  la reja de arriba a la derecha de v7 ya no aparece y la mesa recibe más luz (luminancia +19 %; +34 % abajo a la
  izquierda). `experiments/rl_sim_v2/diagnostics/2026-12-18_scene_light/` (figura y `compare_scene_frames.py`). En el
  informe: la base se evalúa en otra escena y una mejora con DPPO incluye adaptarse a ella. En lazo abierto sobre v7 con esa ganancia, el error de la
  política apenas cambia (p90 6,4 → 7,9 mm lejos del agarre; 8,0 → 9,9 cerca). Nitidez igual a v7 (DLSS no difumina).
- **Escena reconstruida con la disposición de v7 (2026-12-18):** `xarm_bringup/isaac/new_world_3_v7layout.usda` (sin
  versionar en robo_imitate; copia y generador en `experiments/rl_sim_v2/diagnostics/2026-12-18_scene_v7layout/`):
  `Static_obs` y `_34991_GEO_2` trasladados en xy por (Husky_ahora − Husky_v7); el robot no se mueve, así que las poses
  en mundo valen igual. Vuelve la reja, luminancia 45,6 (v7 45,7; actual 54,6). **Base en las 30 poses ID de validación:
  25/30 (Wilson 66–93 %) frente a 8/30 en la escena actual; 17 discordantes, todas a favor de la reconstruida (McNemar
  exacto p = 1,5e-5); mediana hasta el éxito 21 s frente a 37 s en las 8 comunes.** La caída de la base es sobre todo
  visual (fondo y luz sobre la mesa). Salvedad: la escena actual se midió el 12-17 con `36168d6` (antes de la
  comprobación de apoyo); la celda `base_now` del 2×2 la repitió con el mismo código: **9/30** (16,7–47,9 %), 16
  discordantes todas a favor de la reconstruida (p = 3,1e-5; Holm ×3 = 9,2e-5); frente al 12-17, 3 vs 2 (p = 1).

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

## 6. Fallos de la base y reparto de regiones del entrenamiento (2026-12-18)

- **Diagnóstico** (fragmentos de `eval_base_test` a las ~05:40, 175/300; columna de distancia al casco: `ood_dist_m`):
  - ID (70 fallos: 69 por tiempo, 1 caída): `min_dist_tcp_obj_m` p10/p50/p90 = 13,5 / 39,3 / 111,9 mm; 24 a < 3 cm. Solo
    3 de 70 levantan el objeto: la base se acerca y falla al tomar o levantar.
  - OOD-cerca: hasta 5 mm del casco se comporta como ID (11 de 17 a < 3 cm, incluido el único éxito); a más de 5 mm casi
    nunca se acerca (1 de 58 a < 3 cm). Con éxito disperso, esas poses y las OOD-lejos no dan señal.
  - La distancia ya es desde el TCP (brida + 79 mm) hasta `pick_target`, el punto de agarre del experto. Éxitos de la
    validación: 0,7–20 mm; fracasos: desde 18 mm.
- **Decisión** (pedida al agente por el usuario, tomada antes de empezar el entrenamiento y sin resultados del RL):
  pesos 2:1 caja de v7 : anillo (`experiments/rl_sim_v2/regions/train_v2.yaml`, mismo generador `make_train_v1.py`):
  id 56 %, ood_near 15 %, ood_far 19 %, franja 10 % (train_v1 1:2: 28/27/40/5). Éxitos esperados en el entrenamiento a
  las tasas de la base: ~100 frente a ~45. El informe lo declara (sección de poses de entrenamiento).

## 7. Velocidad de la simulación (2026-12-18)

- **Medido** (portátil RTX 4060, una instancia, sin política; `experiments/rl_sim_v2/speed_probe/2026-12-18/`):
  0,30× con el lanzador actual (streaming + eco/DLSS/frame generation forzados), 0,33× con `isaac-sim.sh --no-window`
  sin esos flags, 0,32× con la ventana de Isaac (GUI). Apagar la vista principal: +6 a +8 %; DLSS-FG, eco y
  `useFixedTimeStepping` False: ±3 % (ruido). En la RTX 4090, 0,26× por instancia con N = 2 o 3
  (`render_matrix/README.md`).
- **Mecánica:** cada actualización de Kit avanza exactamente un paso de física de 1/60 s (también en la GUI y con el
  paso fijo apagado, porque `playEveryFrame` sigue activo); RTF = actualizaciones por segundo / 60. El límite es un hilo
  de CPU, "Render Async" de Kit, al 100 %; la GPU queda al 55–76 %. Los cuadros que inventa DLSS-FG no avanzan la
  simulación: el contador de la ventana puede subir sin que la simulación acelere.
- **Historia** (`experiments/experiments.db`, tabla `dataset_episodes`): la recolección headless de v8 (1000 episodios,
  2026-11-01/02) corrió a 0,261× (13,7 s simulados en 52,7 s de pared por episodio). Nunca hubo headless a 1×; la
  impresión de tiempo real viene de la grabación de v7 con GUI, que no quedó registrada. Con la escena y la cámara
  actuales, la GUI tampoco llega a 1×. Las afirmaciones anteriores de que RTPT, DLSS y eco aceleraban la simulación no
  se sostienen con estas mediciones.
- **Consistencia temporal** (por segundo simulado): `/clock` 60/s con Δt constante y `/rgb` ~45/s en todas las fases.
  `/isaac/joint_states` sale a 18–22 por segundo simulado y sigue al RTF: su publicador (`lite6.usda`,
  `ros2_publish_joint_state`) no tiene conectada la entrada `timeStamp`. Revisarlo antes de cambiar la velocidad.
- **Camino a ≥ 1× (sin implementar):** que la física dé 3 pasos de 1/60 s por cada imagen (cámara a 20 Hz, lo que usa
  la política) y que el reloj, las juntas y los comandos pasen a `OnPhysicsStep`. Para que los programas vean el tiempo
  como real, el controlador cartesiano (otro proceso) debe actuar en cada paso: la simulación tiene que esperarlo
  (avance sincronizado) y la política también (hoy la inferencia no pausa la simulación: 28 ms de pared son ~7 ms
  simulados a 0,27×, pero serían 28–56 ms a 1–2×). Cualquier cambio así obliga a rehacer la evaluación de la base.
- **Modo "Play de la GUI" probado (R4, 2026-12-18):** sin paso fijo ni play-every-frame (también al arrancar Kit), el
  timeline sigue avanzando 1/60 s por cuadro (RTF 0,29–0,30). Revertido.
- **Por qué en octubre "tardaba máximo 120 s":** el benchmark de octubre (`compare_models.py`, GUI) medía la duración y
  el límite con el reloj de pared: éxitos de 43–62 s de pared, fracasos cortados a ~120 s de pared. Hoy el límite es
  de 120 s simulados; a 0,22–0,27× un fracaso cuesta 8–9 min. Acelerar el brazo no ayuda: los fracasos (~75 %) duran
  el límite completo, y cambiaría la tarea frente a las demos. Los éxitos de la base tardan 11–116 s simulados
  (mediana ~26; 33 de 40 antes de 60 s).
- **Decisión del usuario (2026-12-18):** la cadena del informe sigue con la configuración actual (opción A); el modo
  rápido queda para después. Pausa de 06:32 a 07:17: al detener Isaac, los dominios 43 y 44 escribieron `sim_timeout`
  para el episodio en curso (`ood_near_test_101` y `ood_near_test_088`), y `load_done_keys` no los repite. Se dejan así:
  `analyze_rl_eval.py` los excluye como fallas de infraestructura; repetirlos después cambiaría la carga y el momento.
  Lección: una pausa con `stop` del supervisor puede dejar filas `sim_timeout`; revisar los fragmentos al reanudar.
- **Herramientas:** `run_headless_system.sh` acepta `ISAAC_LAUNCHER=streaming|nowindow|gui` y `FORCE_RTX_FLAGS=0|1`
  (por defecto, lo de antes) y propaga `SPEED_PROBE*` y `VIEW_CAM*`; `headless_autorun.py` (no versionado; copia en
  `experiments/rl_sim_v2/speed_probe/2026-12-18/headless_autorun_2026-12-18.py`) tiene la sonda `[SPEED]` con fases en
  vivo; `measure_sim_rtf.py --sim-rates` cuenta tópicos por segundo simulado.

## 8. Videos de episodios (2026-12-18)

- Ya existía un grabador de la cámara de la muñeca con HUD (`tools/evaluate_convergence_checkpoints.py`;
  `tools/visualize_dataset.py --save-video --h264` para datasets). La cámara de la muñeca no ve los dedos de la pinza,
  así que se agregó una vista externa: `VIEW_CAMERA=1` crea `/World/ViewCam_Recorder` y la publica en `rgb_view`
  (`VIEW_CAM_POS=-0.42,-1.40,0.85 VIEW_CAM_TARGET=-0.42,-0.80,0.50`, 640x480).
- `tools/sim/record_policy_videos.sh` + `record_episode_video.py`: externa | muñeca con distancia TCP–objeto, elevación y
  pinza; H.264 y GIF. Resultados en `experiments/rl_sim_v2/videos/2026-12-18/README.md`.
- Al crear la cámara, Isaac escribe ~300 avisos `_MarkSprimDirty` (sin caída). Falta ver si salen sin `VIEW_CAMERA`.
- La simulación no repite un episodio exactamente: `id_val_004` falló en la validación y tuvo éxito al grabarla.

**Lazo de octubre con ventana (2026-12-18, `experiments/rl_sim_v2/gui_october_check/2026-12-18/`):** con el lazo
previo a las correcciones, Isaac con ventana y el controlador con reloj de pared, la base logra 2/30 en las 30 poses
ID de validación frente a 8/30 con el entorno v2 (6 discordantes, todas a favor de v2; McNemar exacto p = 0,031). La
ventana y el reloj no explican la diferencia con el 8/10 de octubre.

## Resultado final de la campaña DPPO v2 (2026-12-20)

Registro completo (diseño, tablas, archivos, decisiones y lecciones): conocimiento 26.

- **Test (300 poses, N = 3, `practicas-Disc`):** ID 46/100 con DPPO (iteración 233) frente a 30/100 con la base: +16,0 pp
  (Newcombe 6,0–25,5), McNemar exacto p = 0,004, Holm 0,011. Fuera de la envolvente no hay cambio: ood_near 2/100
  frente a 2/98, ood_far 0/100 frente a 0/100. DPPO no es más rápido; gana porque sigue sumando éxitos entre ~25 y 45 s,
  cuando la base se estanca. `experiments/rl_sim_v2/eval_v1/analysis_final/`.
- **Escena (2×2 en validación, portátil):** la base pasa de 9/30 a 25/30 en la escena reconstruida. DPPO no la mejora
  ahí (23/29 vs 24/29) y en la actual gana 3 (n.s.). Parte de la ganancia en test puede ser adaptación visual a la
  escena de entrenamiento.
- **iter_80 era peor que la base** (18/30 vs 25/30 en la reconstruida, p = 0,016). La mejora apareció más tarde, y en el
  entrenamiento solo se ve como tendencia ruidosa. No evaluar puntos intermedios con la expectativa de que anticipen
  el final.
- **Lección de infraestructura:** una instancia de Isaac puede perder la física a mitad de una evaluación larga, sin
  colgarse. Lo que se vio: `spawn_invalid (fell)` con dz ≈ −0,39 m, `dropped` en menos de 5 s con elevación de hasta 1 m
  y sin contacto, y éxitos con la pinza a más de 10 cm. Ante el primer `fell` en una evaluación, revisar esa instancia.
  Los episodios afectados se repiten todos, sin mirar el resultado, en instancias nuevas (`rl_test_rerun_d42/`).
- **Sin señal fuera de la envolvente:** con recompensa dispersa hubo 3 éxitos en 145 episodios de entrenamiento en OOD.
  Más presupuesto, recompensa con forma o un currículo serían el siguiente paso, y también entrenar en la escena
  reconstruida o con variaciones de luz y fondo.
