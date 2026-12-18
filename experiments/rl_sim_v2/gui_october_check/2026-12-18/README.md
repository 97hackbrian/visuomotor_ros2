# Lazo de octubre con interfaz gráfica, en tiempo real (portátil, 2026-12-18)

**Pregunta.** ¿La base `train_500_dataV7_fixed` rinde mejor con el lazo de control de octubre en Isaac Sim con
ventana (controlador con reloj de pared), como en las pruebas manuales de entonces?

**Configuración.** `ISAAC_LAUNCHER=gui FORCE_RTX_FLAGS=0 CART_USE_SIM_TIME=false CAMERA_RESOLUTION=native
RENDER_PROFILE=gui`; entorno con los valores de octubre (`october_loop_params.yaml`: sin período de control, `/target_frame_raw`
con `pose_smoother`, sin hemisferio, ganancias del controlador sin cambiar (8/7, error_scale 1,0), sin desenrollado,
pinza −0,001, redimensión lineal). Mismas 30 poses ID de validación, semilla, recorte (x,y 1,8) y 8 pasos ejecutados
que la corrida de `../../equivalence/2026-12-17/` (entorno v2, 8/30). Las 4 primeras poses se corrieron antes de que un
`timeout` del lanzador cortara la simulación (`sim_launch_1_cortado_por_timeout.log`); el resto, al reanudar.

**Resultado.** 2/30 éxitos (`id_val_007` a 10,3 s y `id_val_008` a 55,0 s); 28 `time_limit`. Pareado con el entorno
v2 en las mismas poses: 8/30 frente a 2/30; 6 poses solo con v2, 0 solo con el lazo de octubre (McNemar exacto
p = 0,031). Distancia mínima TCP-objeto en los fracasos, mediana: 113 mm (octubre) frente a 60 mm (v2).

**Lectura.** El lazo de octubre con interfaz gráfica no reproduce el 8/10 del benchmark de octubre en estas poses y
rinde peor que el entorno v2: las correcciones del conocimiento 25 ayudan. La diferencia con octubre no viene del modo
sin ventana ni del reloj del controlador. Queda como explicación candidata el cambio de escena después de v7
(`../../diagnostics/2026-12-18_scene_v7layout/`), aunque el benchmark de octubre ya era de la escena nueva.
