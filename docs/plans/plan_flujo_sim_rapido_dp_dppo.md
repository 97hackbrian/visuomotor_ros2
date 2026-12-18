# Plan: flujo demos → DP → DPPO rápido, igual en GUI y transferible al xArm5 (después del 2026-12-20)

Estado: propuesta (2026-12-18). No se toca la cadena de RL en simulación v2 ni el informe del 2026-12-20.

## 1. Objetivo y regla de fondo

Que el robot "viva" lo mismo en la simulación rápida, en la GUI a tiempo real y en el xArm5 real, y que ningún
resultado dependa de la velocidad de la máquina. Lo que costó la semana del 2026-12-14 vino de romper esa regla:

- v7 se grabó con el controlador sobre el reloj de pared, y el entorno de RL actuaba con cada imagen (~45 Hz
  simulados, 2,2 veces más rápido que las demos). Corregido en el entorno v2 (conocimiento 25 §1).
- La simulación no espera a la política: el retardo de cada acción es la latencia × RTF y cambia con el equipo
  (limitación del informe final).
- Un episodio fallido cuesta 120 s simulados = 8–9 min de reloj a 0,22× (conocimiento 25 §7).

## 2. Punto de partida (medido)

| Qué | Valor | Fuente |
|---|---|---|
| RTF por instancia, con la política (RTX 4090, N = 3) | 0,22 (p10–p90 0,19–0,23) | `eval_v1/base_test`, 297 episodios |
| Cuello de botella | hilo "Render Async" de Kit al 100 %; 1 paso de física de 1/60 s por cuadro | `speed_probe/2026-12-18` |
| Efecto de DLSS, eco, resolución y GUI | ±3–8 % | ídem |
| Latencia de la política base (4090, 10 DDIM) | 28,3 ms | `render_matrix/README.md` |
| Latencia en la Jetson (5 DDIM, CUDA Graph) | 69 ms | AGENTS §18 |
| Duración de las demos | v7 ~30 s de mediana; v8 (sim) 13,7 s de media | informe; `experiments.db` |
| Robot en la simulación / en el laboratorio | Lite6 con pinza / xArm5 sin pinza | `lite6.usda`; `gripper_type:=none` |
| Tarea en la simulación / en el laboratorio | tomar y levantar / acercarse y detenerse sobre la herramienta | ídem |

## 3. ¿Es posible? Por partes

| Parte | ¿Posible? | Seguridad | Por qué / riesgo principal |
|---|---|---|---|
| A. Avance sincronizado (la simulación espera a la política) | Sí | Alta | Isaac Sim permite avanzar la simulación a mano. El controlador cartesiano corre en otro proceso (ros2_control por tópicos): hay que esperarlo en cada paso de física (60 idas y vueltas locales por segundo simulado, ~1 ms cada una). No viene hecho: hay que escribir el protocolo y probarlo. |
| B. Render a 20 Hz + 3 pasos de física por cuadro | Muy probable | Media | Isaac Sim separa `physics_dt` y `rendering_dt`. Con el render como cuello, el techo sube ~3× (~0,7–1× por instancia), pero no está medido: queda el costo fijo de cada actualización de Kit. Un día de prueba lo decide. 2× por instancia es poco probable sin bajar más el render. |
| C. GUI a tiempo real con el mismo comportamiento | Sí | Alta | Con A, la GUI es solo un visor limitado a 1×; nada depende del reloj de pared. |
| D. xArm5 + D435i en la simulación | Sí | Alta | Hay URDF del xArm5 (`xarm_ros2`) e importador de URDF; la extrínseca de la cámara está medida (AGENTS §18). Trabajo de días, no de investigación. |
| E. Controlador de la simulación igual al del robot | Sí, aproximado | Media | Identificación con los encoders de los ensayos y de Free-Drive, como la de v7 (1,3 mm). El puente real pasa por `pose_smoother` (1,5 Hz) y `set_servo_cartesian`: hay que reproducir esa respuesta, no copiar el código. |
| F. Demos de experto en simulación, rápidas y sin atajos | Sí | Alta | Ya existe el recolector con FSM; falta el inicio independiente del objeto (v7: r = 0,97), la rejilla de 20 Hz con sellos y la tarea del laboratorio. |
| G. DPPO más rápido en simulación | Sí | Alta | Con A + B + episodios cortos: ~3× (B) × ~2× (experto rápido) × ~1,3× (4.ª instancia, si la CPU del i9 aguanta). Estimaciones; se miden en el paso 1. |
| H. Que la política ajustada en simulación funcione en el xArm5 real | **Incierto** | Baja | La política usa imágenes RGB: la diferencia entre el render y la D435i real es el riesgo grande. DPPO (Ren et al., 2025) transfirió a un robot real con estado, no con píxeles. Mitigaciones: gemelo digital de la celda (mesa, mantel, ArUco, herramientas), aleatorización de luz y texturas, entrenamiento conjunto con las demos reales (v8 + v9 + Free-Drive) y validar en el robot con el procedimiento de siempre. Es una pregunta de investigación, no un paso de ingeniería. |
| I. Isaac Lab vectorizado (decenas de entornos en un proceso) | Sí | Media | Da 10–50×, pero saca a ROS del lazo de entrenamiento y obliga a reimplementar el controlador dentro de la simulación, equivalente al identificado (E). Solo si A + B no alcanzan. |

Conclusión: A–G son ingeniería con resultado esperable, y B es lo único que hay que medir antes de comprometerse. H
(transferir una política de imágenes ajustada en simulación al robot real) no está garantizada por nadie: se ataca
con gemelo digital, aleatorización y datos reales, y se decide con ensayos en el robot.

## 4. Pasos, criterio de aceptación y costo estimado

1. **Medir B y hacer A en la pila actual (Lite6), ~3–4 días.**
   - Física a 60 Hz, render y cámara a 20 Hz; reloj, juntas y comandos en cada paso de física; conectar `timeStamp`
     del publicador de `/isaac/joint_states` (`lite6.usda`).
   - Avance sincronizado: la simulación espera al controlador en cada paso de física y a la política en cada paso de
     control; latencia de la política modelada como retardo fijo configurable (por defecto, la medida en la Jetson).
   - Acepta si: RTF por instancia ≥ 0,7 con la política; las 8 demos de v7 reproducidas siguen agarrando (8/8); la
     base en las 30 poses ID de validación queda dentro del IC de 8/30; el mismo episodio con la misma semilla da el
     mismo resultado a 0,2× y a la velocidad máxima.
2. **xArm5 + D435i + tarea del laboratorio en la simulación, ~1–2 semanas.**
   - Importar el xArm5 (sin pinza, como en los ensayos), la cámara en la brida con la extrínseca medida, HOME3, la
     caja del puente y la mesa de la celda con sus herramientas.
   - Identificar el controlador contra los registros reales (encoders de ensayos y de Free-Drive).
   - Un solo archivo de parámetros (período de control, imagen, HOME, límites) para recolector, entorno,
     `policy_node` y la Jetson.
   - Acepta si: seguimiento de trayectorias reales con error mediano ≤ 2 mm; vistas de la cámara simulada comparables
     a las reales en HOME3 (mismos ArUco a la vista).
3. **Demos de experto en simulación, ~2 días.**
   - Rejilla de 20 Hz con sellos de tiempo simulado; inicio del robot independiente de la pose del objeto; experto
     rápido; aleatorización de luz, texturas y pequeña perturbación de la cámara.
   - Acepta si: reproducir las acciones grabadas en el entorno cumple la tarea en ≥ 95 % de una muestra de 30 demos.
4. **DP, ~1–2 días.** La receta del robot real (`relative_ee`, EMA, validación por episodio); la época se elige con
   éxito en lazo cerrado en la simulación (≥ 30 poses fijas), no con la pérdida. Comparar solo simulación frente a
   simulación + demos reales.
5. **DPPO, días.** N instancias con avance sincronizado, recompensa dispersa, terminación temprana solo para fallas
   claras, poses de evaluación fijas y separadas, evaluación pareada como en el informe (McNemar, Holm).
6. **Robot real.** Procedimiento de siempre (`xarm5-real-robot-trials`: tmux, tecla S, piso de 0,15 m), base frente a
   ajustada con DPPO en las mismas posiciones.

## 5. Plan B: más instancias en paralelo en vez de una simulación más rápida

Si la medición de B (render a 20 Hz) no da la ganancia esperada, el rendimiento se sube con más simulaciones a la vez.
Es lo que ya hace la cadena actual (N = 3 en la RTX 4090).

| Recurso | Medido | Límite |
|---|---|---|
| RTF por instancia al pasar de N = 2 a N = 3 | 0,257 → 0,265 (sin pérdida) | N = 4–5 sin medir: el equipo se reinició al relanzar la matriz |
| VRAM | 14,9 GB con N = 3 sin política; 16,9 GB con N = 3 + aprendiz | 24 GB: cabe una 4.ª instancia (~5 GB), no una 5.ª |
| CPU | un hilo de render de Kit al 100 % por instancia, más los nodos de ROS de cada una | i9-13900K inestable bajo carga (STATE) |
| Portátil | 1 instancia (8 GB) | 0,26–0,30× |

- **Recolección de demos:** escala sin trabajo extra. Cada instancia graba su lote y `merge_zarr_batches.py` los une;
  sirve igual con instancias en otros equipos (por croc, con `SHA256SUMS`).
- **DPPO en un equipo:** ya funciona con N instancias. Pasar de 3 a 4 da ~+30 %; más allá, VRAM y CPU lo impiden.
- **DPPO con varios equipos:** las simulaciones de otros equipos tendrían que conectarse al aprendiz por la red. Con
  Docker rootless (`practicas-Disc`) no hay puertos entrantes ni multicast (conocimiento 24): requiere un puente
  propio (p. ej. un servidor de pasos por TCP) o Docker rootful. Es trabajo de días.
- **Varias instancias exigen igual el avance sincronizado (A):** sin él, más instancias bajan el RTF de cada una, el
  retardo de las acciones cambia y los resultados dependen de N (por eso el informe fija N = 3). Con A, N y la carga
  del equipo dejan de importar.
- **Ganancia realista del plan B solo:** ~1,3× con una 4.ª instancia; ~1,7× sumando el portátil a la recolección.
  Factores de 10× o más solo con más equipos o con Isaac Lab (I). El plan B no ayuda con la transferencia al robot
  real (H).

## 6. Riesgos y decisiones abiertas

- **H (transferencia visual)** es el riesgo principal. Si el paso 6 falla, el valor del refuerzo queda en simulación;
  la alternativa es refuerzo residual sobre la política real (conocimiento 10, ResiP/TRANSIC).
- Si B da < 0,5× por instancia, evaluar Isaac Lab (I) antes de seguir.
- El i9-13900K de `practicas-Disc` es inestable bajo carga (STATE): más instancias pueden empeorar los reinicios.
- Cambiar el entorno obliga a reevaluar la base: los resultados del informe del 2026-12-20 no se mezclan con los del
  entorno nuevo.
- El dataset de simulación `demonstrations_v8.zarr` (1000 episodios, experto a 0,20 m/s) puede servir para probar el
  paso 1 con episodios cortos antes del paso 2; está archivado en el disco WD.
