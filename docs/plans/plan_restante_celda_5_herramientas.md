# Lo que falta para el paper: de la celda con las cinco herramientas al robot real

Estado al 2027-01-01, 16:30. La celda simulada tiene las cinco herramientas reales, con los agarres que pidió el usuario y el brazo quieto al cerrar: **experto 200 de 200 en cada uno de los dos juegos de posiciones**. El grabador y el
evaluador están listos. **El usuario autorizó grabar los cinco catálogos el 2027-01-01, a las 17:20.** Entrenar, todavía no.

**Hecho el 2026-12-31:** el rociador y la tijera de fruta, rehechos con las mismas fotos; la hoz y las dos tijeras aparecen por sus dos caras; la tijera de fruta se toma por los dos mangos y se
cierra con su bisagra (`experiments/celda_xarm5/2026-12-31_agarres/`, §9 a §11). Después, las cinco se rehicieron pieza por pieza y con materiales que brillan
(`experiments/escaneo_3d/2026-12-31_parts_and_materials/`), y todo lo que varía de una demostración a otra se elige en porcentajes exactos (`demo_recipe.yaml`; §13 y §14).

**Hecho el 2027-01-01:** el brazo nunca queda a menos de 15 mm de sí mismo, con el acople de la cámara, la cámara y la garra (`experiments/celda_xarm5/2027-01-01_self_collision/`).

**Comprobado el 2027-01-01, idea del usuario:** el T7, entrenado solo con datos reales, se acerca a la tijera roja en el mundo actual (26 de 28; con la cámara como en diciembre, 10 de 10, y casi por el mismo camino que el robot
real). La simulación se parece a la realidad (`experiments/celda_xarm5/2027-01-01_real_model_T7/`).

**Los catálogos, listos para grabar** (usuario, 2027-01-01): cinco, uno por herramienta, de 400 demostraciones, con las cinco herramientas en la mesa en el 35 % (§B). Los dos equipos tienen el mismo mundo
(sha256 `ba55d4d12d53119e`, huella completa `6932f1be2e719dc4`) y el mismo plan. **Hecho el 2027-01-01, de 17:27 a 20:28.**

**Del usuario, con el robot delante:** cerrar la garra real sobre la tijera de fruta (¿la cierra?) y sobre la de poda (¿no puede?): la fuerza de los resortes está estimada, y es el argumento para el
artículo. Y decidir si el límite de altura del puente baja de 0,205 a 0,198 m, que es lo que pide el agarre por los dos mangos.

## A. En la PC de escritorio: hecho la noche del 2026-12-30, salvo el punto 5

Resultado en `experiments/celda_xarm5/2026-12-30_evaluador/`. Al revisarlo, la portátil corrigió la forma de choque de las herramientas, la profundidad del agarre y el sorteo
de las demostraciones, y puso el recolector rodado al azar (`experiments/celda_xarm5/2026-12-31_agarres/`). Desde el 2027-01-01 el escritorio tiene el mundo final.
Ninguna de estas tareas graba demostraciones ni entrena:

1. **Instalar el mundo nuevo y comprobarlo.** `git pull`, desempaquetar `celda_xarm5_2026-12-31.tar.gz` (`sha256sum -c SHA256SUMS`), sha256 del mundo `496e5627e00b4d1e…` (enviado el
   2026-12-31 a las 05:00). `check_ros_flow.py` con cada herramienta (9/9) y `ensayo_numerico.py` (acostadas `--alto 0.0285 0.0622 0.1373`; rociador `--alto 0.2043 0.3083 --inclinado 19.5 --x 0.455 0.595`).
2. **Evaluador de políticas en la celda** (`tools/sim/celda_xarm5/evaluar_politica.py`): es la pieza que falta entre entrenar y el paper. Dentro de Isaac, sin ROS, como
   `record_demos.py`, y con sus mismas funciones (puente simulado, caja de control, cámara, ambiente):
   - la política corre en otro proceso (`visuomotor_core`, con los pasos DDIM, la ejecución de 3 acciones y el auto-stop de la Jetson) y recibe imagen 256 × 256 y estado 8D;
   - posiciones fijas y registradas de antemano por herramienta, ambiente y altura de mesa, distintas de las de entrenamiento;
   - por intento: llegó o no, error en el punto de sujeción (mm y grados), si cerró en el lugar, si la herramienta sube 4 cm, choques (C31), tiempo y señal de término; CSV e imagen final;
   - para comprobar el evaluador antes de tener un modelo: el experto como «política perfecta» (tiene que dar ~100 %) y una política quieta (0 %). No se guardan episodios.
3. **Diseño de la evaluación simulada** (`docs/plans/plan_evaluacion_simulada_5_herramientas.md`): cuántos intentos por herramienta para la precisión que pide el paper (intervalo de
   Wilson), semillas, criterio de éxito único y análisis fijado antes de ver resultados. Reusar lo del robot real (`plan_evaluacion_robot_real.md`).
4. **Revisar el entrenamiento para la tarea nueva.** Es la primera vez que la garra se cierra: comprobar en `zarr_dataset.py`, `train.py` y la normalización que `action[7]` (cerrar) y
   `action[8]` (término) se aprenden como dos cosas distintas, con el orden acercarse → cerrar → terminar. Pruebas con datos sintéticos. Dejar escrito el comando de entrenamiento y su
   duración estimada en la RTX 4090.
5. Recolector por simetría: hecho en la portátil el 2026-12-31 (`experiments/escaneo_3d/2026-12-31_jaula_recolector/`).

Los commits quedan locales y vuelven a la portátil por `git bundle`: los push salen solo de la portátil.

## B. Grabar (HECHO el 2027-01-01: 2000 de 2000, dataset verificado)

**Qué:** cinco catálogos de 400, 2000 demostraciones (`experiments/celda_xarm5/catalogs_v1/plan.json`; guía: README de la celda, «Los catálogos»). En cada uno, 130 + 130 con su herramienta sola y 70 + 70 con las cinco en
la mesa, en la mesa real y al aire libre. Las 700 con las cinco son 350 escenas grabadas dos veces, una para cada una de las dos herramientas al alcance.

1. **Hecho.** Una demostración de cada herramienta a la vista del usuario, antes del lote.
2. **Hecho.** En cada equipo, su parte de los cinco catálogos:
   - `COMPUTER=laptop tools/sim/celda_xarm5/record_catalogs.sh experiments/celda_xarm5/catalogs_v1` (288 de cada uno, 1440);
   - `COMPUTER=desktop tools/sim/celda_xarm5/record_catalogs.sh experiments/celda_xarm5/catalogs_v1` (112 de cada uno, 560).
   Si se corta, el mismo comando sigue. Las carpetas se juntan por croc: los números de episodio no se pisan.
3. **Hecho.** Dataset y copia congelada `demonstrations_sim_v1_xarm5_2027-01-01.zarr`, en la PC de escritorio: 1802 para entrenar y 198 para validar. Comprobaciones: `experiments/celda_xarm5/2027-01-01_catalogs/README.md`.
4. **Pendiente.** `build_geometry_targets.py`, si el modelo lleva la ayuda 3D (5a): con las cinco en la mesa tiene que reconstruir solo la pedida. Falta hacerlo; cada episodio lleva dónde está cada una (`others`).
5. **Pendiente, y necesita su propia autorización.** Estudio secundario: 100 con el PID clásico (`record_demos.py --expert pid`), con las mismas escenas.

A 0,10 m/s y 0,67 rad/s como máximo (usuario; `experiments/celda_xarm5/2027-01-01_speed/`). Ensayado sin guardar nada: resultados en `experiments/celda_xarm5/2027-01-01_catalogs/`.

**Después de grabar y antes de entrenar:** poner el selector en la red, primero en la visión y en las acciones (D), con un interruptor para dejarlo solo en las acciones (B) (conocimiento 27, §5c).

## C. Cuando el usuario lo pida: entrenar (escritorio, RTX 4090)

Con la copia congelada y `--val_episodes_file …_val_episodes.json`: nunca `--val_ratio`, que repartiría entre los dos lados las dos grabaciones de una misma escena.
Un entrenamiento a la vez y con el CPU limitado (equipo inestable). La época se elige con el evaluador de A2, no con la pérdida.

**En marcha desde el 2027-01-02** (usuario: «empieza a entrenar con el dataset que ya se tiene»; solo en la PC de escritorio): `train_sim_v1_T7_selector_vision`, el T7 con el selector en la visión y en las acciones. Las formas 3D son
solo de la herramienta pedida (`tool_places.sh` y `build_geometry_targets.py --tool-places`). Registro: `experiments/celda_xarm5/2027-01-02_training/README.md`.

**Después de probarlo, y cuando el usuario lo diga:** un porcentaje de imágenes en gris, `docs/plans/plan_grayscale_augmentation.md`.

## C2. La última evaluación, antes del robot real (usuario, 2027-01-01)

Las demostraciones y la comparación entre modelos van sin retardos. Con el modelo ya elegido, y antes de llevarlo al brazo, se le ponen los de la Jetson:

1. **En la celda, con los retardos medidos en el robot** (imagen y pose atrasadas, 72 ms de inferencia con el brazo en movimiento, órdenes a ráfagas y filtro; `tools/sim/celda_xarm5/jetson_loop.py`):
   `evaluar.sh modelo experiments/celda_xarm5/evaluation_v11/all_tools.json <nombre> <checkpoint> --jetson-delays`. Son las mismas 200 posiciones, así que se compara por pares con el mismo modelo sin
   retardos. El techo es el experto con esos mismos retardos. Si el modelo pierde éxitos ahí, se corrige antes de tocar el robot.
2. **Con ROS, como en el robot real:** `policy_node`, `pose_smoother`, el puente y el driver oficial contra el robot simulado, en unos 10 casos. Mejor todavía con `policy_node` corriendo en la Jetson y la celda
   en la portátil: ahí los retardos son los de verdad (falta la red entre los dos). En un solo equipo: `tools/sim/celda_xarm5/ros_policy_trials.sh <posiciones> <nombre> <checkpoint>`.

## D. Robot real

1. Imprimir y montar el acople de 18° y la garra; calibrar cámara y brida (lo aprendido del lente y de la profundidad: `experiments/escaneo_3d/2026-12-30_cinco_herramientas/`).
2. Llevar a la Jetson el puente nuevo (abrir la garra al armar; el brazo no se acerca a sí mismo), `xarm5_wrist_v2_params.yaml`, las formas de choque (`xarm5_wrist_v2.npz`, por scp: no están en git) y el modelo.
   Antes de mover: `ros2 run visuomotor_bringup self_collision_benchmark.py` en la Jetson tiene que decir FITS, y con el usuario en la parada de emergencia se comprueba que la caja de control detiene sola a J5 cerca de 95° (`tools/xarm5/collision/README.md`).
   **HOME2 queda prohibida con el acople nuevo:** lo deja a 4 mm del antebrazo.
   **Los topes del puente, los mismos de las demostraciones (0,10 m/s y 0,67 rad/s).** `xarm5_real_params.yaml` trae 0,05 y 0,5, que eran para la muñeca anterior: con la cámara nueva la brida tiene que ir más rápido para
   apuntar igual, y a 0,05 el T7 perdió la tijera en un lugar donde a 0,10 llega (`experiments/celda_xarm5/2027-01-01_real_model_T7/`, §3). El techo lo decide el usuario.
3. Ensayos con el protocolo de `plan_evaluacion_robot_real.md`, ahora con las cinco herramientas y cierre de la garra.
