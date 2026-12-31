# 27 · La celda del xArm5 en Isaac Sim y las cinco herramientas escaneadas (2026-12-29 → 2026-12-31)

Base del paper de revista: Diffusion Policy con cinco herramientas, en simulación y en el robot real. Uso diario: `tools/sim/celda_xarm5/README.md`. Aquí queda lo que no se ve en el código:
qué se decidió, por qué, y en qué se falló.

## 1. Decisiones del usuario que mandan

- **Tarea:** aproximarse y cerrar la garra en el punto de sujeción. **No se levanta.** La subida de 4 cm del evaluador y del grabador es una comprobación oculta que nunca se guarda.
- **Herramientas:** `tijera_poda`, `tijera_fruta`, `recolector`, `rociador`, `hoz`. El usuario marca los puntos de sujeción; no se cambian sin avisarle.
- **El brazo llega, se queda quieto y recién entonces cierra la garra.** Nada de movimientos mientras cierra.
- **Agarres:** hojas siempre adelante en la imagen; tijera roja por un solo mango y naranja por los dos, con bisagra (usuario, 2026-12-31); rociador de frente, perpendicular al mango y cerca del cabezal (su segunda marca, 2026-12-31); recolector boca arriba, rodado al azar, con la cámara siempre en
  el mismo ángulo respecto de él, en su punto exacto y con la garra abierta del todo desde el inicio.
- **Ambiente:** mitad `mesa_real` (fiel a las fotos) y mitad `exterior`; mesa baja o +10,4 cm; corrida hasta 7 cm; ArUco tapados al azar; la cámara no se mueve.
- **Experto:** el campo autónomo (`experts.Campo`). El PID, solo para un estudio secundario chico.
- **Grabar y entrenar, solo con su autorización expresa.** Antes del lote, una demostración de cada herramienta a la vista.

## 2. Cómo está hecha

- **El control va dentro del USD.** `virtual_control_box.py` habla el protocolo de la caja de UFACTORY (puertos 502 y 30001–30003), así que el driver y el puente reales se conectan
  cambiando solo la IP (`robot_ip:=127.0.0.5`). Es lo que hace creíble la prueba con ROS (`check_ros_flow.py`).
- **Dos caminos con las mismas funciones:** con ROS (driver y puente) y sin ROS (`simulated_bridge.py` + `xarm5_interface.py`), más rápido, para grabar y evaluar. Difieren 0,3 mm en la
  mediana y 3,8 mm en el peor instante.
- **Un solo mundo** (`isaac_worlds/celda_xarm5.usda`, fuera de git): los modos son del nodo de ambiente. Se arma con `build_cell.py` desde `cell_params.yaml`, y se lleva a otro PC con
  `pack_cell.sh`.
- **El tiempo es el simulado:** el archivo sale igual si el equipo va rápido o lento. Portátil, 615 demostraciones por hora con dos simuladores; escritorio, 530–640 con tres.

## 3. Lo que se aprendió de los agarres (`experiments/celda_xarm5/2026-12-31_agarres/`)

1. **Una forma de choque inflada miente dos veces.** La descomposición automática engordaba los mangos hasta 11 mm: la garra se detenía antes de tocar y la herramienta resbalaba. `colision.py`
   arma piezas que siguen la superficie (0,6 mm junto al agarre). Con eso la apertura medida coincide con el ancho real.
2. **Mirar el agarre en las posiciones difíciles, no en las de frente.** Una variante sujetaba 3 de 3 en las posiciones ideales y 26 de 40 en las sorteadas.
3. **El brazo no se mueve mientras la garra cierra** (usuario, 2026-12-31). La primera solución para el gancho del recolector bajaba los últimos 14 mm con la garra cerrándose: sujetaba 40 de 40,
   pero en el video se veía como un empujón, y en el robot real lo sería. Si un dedo bajaría sobre algo, primero se busca una orientación en que pase libre: con la garra girada 10° alrededor del
   cuello llega abierta hasta el final, con el punto del usuario intacto (`--mira` y `brida_m`). Se calcula en un minuto con `tools/xarm5/gripper_model.py` contra la malla.
   - Probar la opción elegida con error de altura: de frente exacto sujetaba 20 de 20, y con 4 mm de error, 14 de 20; girada, 40 de 40 en los dos casos.
   - Que la prueba automática pase no basta: hay que mirar el movimiento como lo miraría el usuario. Ahora se mide (`brazo_al_cerrar_mm`).
4. **El piso del puente también vale para el experto** (brida a 0,205 m con la mesa baja): con el recolector muy ladeado, la garra se endereza 2–4° y toma 8 mm menos profundo.
5. **Un sorteo por turnos puede atar factores.** Con Halton y cinco herramientas, cada una veía un quinto de los giros. `sorteo.py` reparte por bloques.
6. **Una herramienta que rueda tiene pocas posiciones naturales.** Se encuentran soltándola en la física (`asentar_herramienta.py`) y se usan las que el robot puede alinear.
7. **`done` = garra que ya no cambia y brazo quieto.**
8. **El umbral de la garra está en dos lados** (`xarm5_real_params.yaml` y `jetson_policy_params.yaml`) y tiene que ser el mismo: cierra al 50 % y reabre bajo el 10 %.

## 4. Lo que se aprendió del escaneo (`experiments/escaneo_3d/`)

1. **Cada forma pide su método.** Profundidad cara por cara en tijeras y rociador; chapa y cilindro con el espesor del calibre en la hoz; lámina con ventanas en la jaula del recolector.
   Las que quedaron mejor son las que usan lo que la pieza es, no la medición cruda.
2. **Exigir que todas las fotos coincidan rompe las piezas caladas.** Un reflejo borra una barra. Contar qué fracción de las fotos ve cada punto como fondo separa bien (27 % en una ventana,
   1 % en una barra) y deja aprovechar la simetría (`lamina_jaula.py`).
3. **La D435i real no es la ideal:** lente con k1 = +0,11, cámara de profundidad girada 0,6° y corrida 2 mm, y cada material se ve hundido distinto (0,6 a 1,8 mm). Todo se corrige por pasada.
   Olvidar el giro entre cámaras arruinó en silencio los splats con datos reales.
4. **El splat y los modelos generativos no reemplazan a la malla.** El splat ensancha lo delgado y su ventaja de color son los brillos. Hunyuan3D no permite usar lo que genera para entrenar
   modelos. TRELLIS (MIT) con tres fotos inventa barras y proporciones, y partiendo del escaneo solo lo copia y lo suaviza: todo lo correcto viene del escaneo.
5. **La medida de parecido no lo dice todo:** 90,8 % contra 91,6 % separa una jaula astillada de una limpia. Hay que mirarla junto a la foto.
6. **Bordes ondulados: primero la unión de las caras.** En la tijera de fruta estaba corrida 1,8 mm y girada 0,8°, con un error declarado de 0,3 mm. Se vio ubicando el eje, los remaches y
   las puntas en 3D por separado en cada cara: dentro de una cara cierran a 0,2–0,5 mm, y entre caras no (`experiments/escaneo_3d/2026-12-31_tijera_y_rociador/`).
7. **Un medidor también se calibra.** El de bordes (`contorno_fotos.py`) tenía dos sesgos de ~0,25 mm que se cancelaban en lo negro sobre blanco y se sumaban en lo naranja sobre negro.
   Se destapó con una foto sintética de medida conocida (`tests/test_contorno_fotos.py`).
8. **Una pieza conocida se modela como lo que es.** Votar vóxel por vóxel dejó los mangos de la tijera con escalones; un tubo suave ajustado a las tangentes de las fotos, no. Igual las hojas (placas
   curvas), el resorte (hélice) y la correa (cinta). Como quedan piezas sueltas, separar la tijera en dos mitades con bisagra fue directo (`articular_tijera.py`).
9. **Agarre de una tijera por los dos mangos:** muy abiertos, los dedos quedan 1 cm más arriba que cerrados, así que tienen que entrar por debajo de la mitad del mango y no tocar la mesa al
   terminar. Eso deja ±1,5 mm de altura (`experiments/celda_xarm5/2026-12-31_agarres`, §11).

## 5. Evaluación (`docs/plans/plan_evaluacion_simulada_5_herramientas.md`, fijada antes de tener modelos)

- 200 posiciones: 5 herramientas × 2 ambientes × 2 alturas × 10. Definitivas: `evaluacion_sim_v5` (y `v5_b`, el segundo juego, sin mirar), que se sortean con el mundo final. Un archivo de posiciones no se reescribe: si algo
  cambia, versión nueva y registro en §9 del plan.
- **Techo del experto: 200 de 200.** Política quieta: 0. Cualquier cambio del mundo, del experto o de una herramienta obliga a repetir esa comprobación.
- Con ROS: 63 comprobaciones de 63 en 7 casos (2026-12-31).

## 6. Errores propios que conviene no repetir

- Dar por resuelto el agarre con tres posiciones de frente (después dio 26 de 40).
- Leer al revés hacia dónde va la boca del recolector.
- Proponer mover el punto del usuario antes de buscar cómo respetarlo; se podía.
- Descartar su sospecha sobre el escaneo porque el gancho estaba bien ubicado: el resto de la jaula sí estaba mal.
