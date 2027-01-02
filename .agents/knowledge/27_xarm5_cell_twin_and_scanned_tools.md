# 27 · La celda del xArm5 en Isaac Sim y las cinco herramientas escaneadas (2026-12-29 → 2027-01-01)

Base del paper de revista: Diffusion Policy con cinco herramientas, en simulación y en el robot real. Uso diario: `tools/sim/celda_xarm5/README.md`. Aquí queda lo que no se ve en el código:
qué se decidió, por qué, y en qué se falló.

## 1. Decisiones del usuario que mandan

- **Tarea:** aproximarse y cerrar la garra en el punto de sujeción. **No se levanta.** La subida de 4 cm del evaluador y del grabador es una comprobación oculta que nunca se guarda.
- **Herramientas:** `pruning_shears` (tijera roja de poda), `fruit_shears` (naranja), `fruit_picker`, `sprayer`, `sickle`. Los escaneos conservan su carpeta en español (`datasets/scans/tijera_poda`…). El
  usuario marca los puntos de sujeción; no se cambian sin avisarle.
- **El brazo llega, se queda quieto y recién entonces cierra la garra.** Nada de movimientos mientras cierra.
- **Agarres:** hojas siempre adelante en la imagen; tijera roja por un solo mango y naranja por los dos, con bisagra (usuario, 2026-12-31); rociador de frente, perpendicular al mango y cerca del cabezal (su segunda marca, 2026-12-31); recolector boca arriba, rodado al azar, con la cámara siempre en
  el mismo ángulo respecto de él, en su punto exacto y con la garra abierta del todo desde el inicio.
- **Ambiente:** mitad `real_table` (fiel a las fotos) y mitad `outdoor`; mesa baja o +10,4 cm; corrida hasta 7 cm; la cámara no se mueve. El trapo, el papel o las hojas tapan cada ArUco a medias o del
  todo. **Todo lo que varía se elige en porcentajes exactos y repetibles** (`demo_recipe.yaml`; usuario, 2026-12-31).
- **Cinco catálogos de 400 demostraciones, uno por herramienta** (usuario, 2027-01-01; antes, un lote de 500). Los mismos porcentajes en todos: la mitad como su mesa real, limpia, y la otra mitad repartida entre
  las demás condiciones; y en el 35 %, **las cinco herramientas en la mesa y el robot va solo a la del catálogo**. Nada de catálogos de parejas: le parecieron muchos datos y mucho disco.
- **Dónde puede aparecer cada herramienta** (usuario, 2027-01-01: que quede escrito): la tabla está en el README de la celda, «Dónde puede aparecer cada herramienta». En corto, la que se pide: en la franja que el brazo alcanza
  (0,46–0,66 m adelante, ±0,24 m), nunca con las hojas o la boca hacia el robot, entera sobre la mesa; **el rociador, de pie y de frente (±5°), ni volteado ni lejos**; el recolector, boca arriba y en cuatro apoyos; las tijeras y
  la hoz, por sus dos caras. Las que solo acompañan pueden estar en cualquier lugar y giro, porque nadie las pide en esa escena.
- **Un solo modelo con un selector** de cinco números, como entrada aparte del estado (usuario, 2027-01-01). Quiere empezar con el selector también dentro de la visión. Sin implementar (§5c).
- **Las dos evaluaciones del artículo** (usuario, 2027-01-01): todas las herramientas en la mesa, y que vaya a la indicada; y solo la indicada en la mesa.
- **Nombres en inglés** en todo lo nuevo: archivos, parámetros, opciones y claves (usuario, 2026-12-31).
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
5. **Un sorteo por turnos puede atar factores.** Con Halton y cinco herramientas, cada una veía un quinto de los giros. `pose_draw.py` reparte por bloques.
6. **Una herramienta que rueda tiene pocas posiciones naturales.** Se encuentran soltándola en la física (`asentar_herramienta.py`) y se usan las que el robot puede alinear.
7. **`done` = garra que ya no cambia y brazo quieto.** Los 2 s finales se cuentan desde ahí, no desde la orden de cerrar: con la bisagra de la tijera de fruta la garra se asienta 0,13 s después y quedaban 38 imágenes. Con menos de 40, la demostración no se guarda ni entra al dataset.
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

10. **Los brillos los pone el simulador, no la foto** (`materials.py`, `experiments/escaneo_3d/2026-12-31_parts_and_materials/`). El usuario notó que al sol no brillaban: el trazado de rayos
   funciona, pero las herramientas tenían un solo material mate con los brillos de la foto pintados. Ahora cada parte lleva rugosidad y metal por texel (`orm.png`), y de la foto queda solo el
   dibujo: cada píxel dividido por el promedio de alrededor, sin salirse de su pieza. Índice 1,4: con 1,5 lo negro salía gris, porque en la mesa simulada la luz llega pareja.
11. **Un metal brillante muestra cada bulto.** Con el material bueno, las ondas de 0,5 mm de la profundidad parecían papel de aluminio arrugado. Primero la forma lisa, después el brillo.
12. **La foto del teléfono del usuario es el mejor plano:** 0,09 mm por píxel contra 0,2 de la D435i. Su pose sale de detalles triangulados con el escaneo (≤ 0,4 mm), y se comprueba dejando libre la
   distancia focal: tiene que volver a la de fábrica. Ahí se leen los contornos, y la misma foto pinta la pieza en su lugar. Las cinco herramientas quedaron hechas así (`*_parts.py` y
   `assemble_parts.py`).
13. **Pensar cómo se fabricó la pieza.** Las ventanas del recolector son cortes planos del molde: definidas así dejaron de ondular.
14. **Si solo cambia lo que se ve, la física se copia, no se recalcula** (`FISICA_DE`), y se comprueba dato por dato: así no hay que repetir los agarres.
15. **Una posición de descanso tiene que aguantar que la pongan de nuevo.** `asentar_herramienta.py` guardaba equilibrios de canto: el recolector se iba 51 mm. Ahora la repone y descarta la que se mueve.
16. **Desde la foto todo calza; hay que mirarla en varias poses** (`lamina_realismo.py --en-poses 6`). Así aparecieron un hueco junto a la boquilla, la correa hundida en la mesa por una cara, y papel
    pintado en la punta de un mango. Lo blando (la correa) lleva una forma por cara, y el nodo de ambiente muestra la que toca.
17. **Al rehacer un modelo se pueden perder sus reglas de agarre en silencio.** El recolector perdió la marca `alinear` y salía boca abajo; el experto seguía dando 97 %. Después de cambiar una herramienta,
    `compare_worlds.py ANTERIOR.usda NUEVO.usda`: solo tiene que cambiar lo que se quiso cambiar. Armar el mundo falla si `mira_max_deg` y la marca no van juntas.
18. **Lo que solo se ve también tiene que respetar la física.** Las hojas del ambiente no chocan con nada, y por eso atravesaban las herramientas (lo vio el usuario). Se apoyan con un programa lineal
    de tres incógnitas sobre un mapa de alturas (`leaves.py`: el centro de la hoja baja hasta que tres puntos lo sostienen) y siguen a la herramienta si se mueve. `check_leaves.py` lo comprueba contra las
    mallas. El Script Node ejecuta el guion con globales y locales separados: dentro de una clase, al definirla, no se ven los nombres del propio guion.
19. **El archivo del mundo no identifica al mundo:** solo nombra a las herramientas. El grabador y el evaluador guardan también `world_full_sha256` (`world_fingerprint.py`), con mallas y texturas.
    Cuenta solo los archivos que el mundo usa, los mismos 56 del paquete: la primera versión contaba toda la carpeta, y con el mismo mundo daba una huella distinta en cada equipo.

## 4b. Lo que se aprendió al parametrizar el ambiente (2026-12-31)

1. **Probabilidad no es porcentaje.** Con un sorteo por demostración, «10 % tapado del todo» da entre 37 y 64 de 500. `demo_recipe.py` reparte cuotas exactas en cada catálogo, parejas a lo largo de él,
   y elige entre 40 órdenes el que menos ata un grupo con otro (V de Cramér dentro de cada escena: 0,17 como máximo con 400).
2. **Si no cabe, cambia el lugar y no el porcentaje.** El plan de lo que tapa los ArUco y de las hojas es puro cálculo (`_plan_covers`), así que el grabador lo prueba antes de mover nada, y vuelve a sortear el
   lugar de la herramienta. Lo aplicado se compara con lo pedido, y si difiere la demostración no se guarda.
3. **Cada opción tiene que verse dentro de la demostración,** que dura unos 12 s. Con los tiempos viejos, la primera nube podía llegar a los 18 s, y la sombra de quien pasa apenas rozaba el borde de la mesa:
   esas opciones habrían sido solo un número. Se ve con una imagen cada medio segundo, no con una foto.
4. **Una capa más fuerte puede anular lo que escribe un nodo, sin error.** Isaac pone su exposición (0,02 s) en la capa de sesión de USD, y la automática de la cámara escribía en la raíz: no hacía nada.
   Los valores se leían bien, pero la imagen no cambiaba. Lo mostró seguir la exposición cuadro por cuadro (había llegado a su tope). Lo que corrige algo se comprueba en el resultado, aquí el brillo de la
   imagen, y el programa se niega a seguir si no llega.
5. **Lo blando y visual (la correa) también tiene que apoyarse.** Al no chocar, queda donde la deje la pieza rígida: se aplasta contra la mesa con las mallas de las dos caras.
6. **La misma semilla no basta para tener la misma escena** (2027-01-01). Una hoja es simétrica y puede caer hacia cualquiera de sus dos lados: lo decidía el último decimal, y `@` y `np.linalg` suman en otro
   orden en cada procesador. En 76 de 100 escenas de afuera había hojas en otro lugar al cambiar de biblioteca. Lo que coloca algo usa `matmul` (siempre el mismo orden) y redondea antes de comparar; hay una
   prueba que lo vigila. Se comprueba sin otro equipo: `OPENBLAS_CORETYPE=Prescott` y `NPY_DISABLE_CPU_FEATURES=AVX2,FMA3,F16C,AVX` tienen que dar el mismo `scene_sha`.
7. **Una escena no puede heredar nada de la anterior.** Sin viento, la cámara se quedaba con el último temblor (hasta 0,2° y 0,5 mm), y las motas, la bruma y el ruido seguían el reloj del simulador. Repetir en
   el mismo orden no lo muestra: hay que mostrar las mismas escenas **en otro orden** y comparar las imágenes.
8. **La última imagen no es la de ahora** (2027-01-01). El render la entrega 2 cuadros después en la portátil y 1 en el escritorio. Para grabar no importa (cada imagen lleva su hora y la pose se empareja con ella);
   para evaluar un modelo, sí: `c.esperar_imagen()` vuelve a dibujar con `/app/player/playSimulations` apagado, sin que pase el tiempo, hasta tener la de ese instante.
9. **Lo que cuelga o vuela se revisa contra todo el camino del robot,** no contra la pose final, y desde afuera (2027-01-01). La rama estaba «al lado del camino de la garra», pero el brazo gira hacia la herramienta
   y la atravesaba en 4 de cada 10. `check_clearance.py` corre el experto en números contra cápsulas del robot; la imagen de la muñeca no lo mostraba.
10. **El robot no sabe lo que lleva en la muñeca** (2027-01-01): ni la caja de control, ni el driver, ni la física importada del URDF contaban con el acople, que pasaba a 8 mm del antebrazo. Ahora es parte del modelo del
    robot en la cinemática inversa (`self_collision.py`; `tools/xarm5/collision/README.md`), con 15 mm como mínimo. La caja de control no acepta mallas, pero sí un rango por articulación: el puente se lo da al armar.
11. **Con cinco ejes, una pose de la garra tiene una sola postura:** la cinemática inversa puede elegir cuándo girar o cuánto inclinarse en el camino, no cómo llegar a una pose final que no cabe. Con 15 mm y este acople, la
    muñeca gira de −138° a 94°, y las herramientas con las hojas hacia el robot quedan fuera (95 de 400 posiciones).
12. **Para aprender a obedecer, ninguna otra pista puede delatar la respuesta** (2027-01-01). Con las cinco en la mesa y solo la pedida al alcance, en el 40 a 50 % de las escenas era también la más cercana: un modelo
    podía ignorar el selector. Por eso quedan siempre dos al alcance y la misma escena se graba para las dos. Tiene que ser la misma hasta la última hoja: lo que rodea (hojas, rama, hoja que vuela) se coloca
    mirando a todas las herramientas por igual, nunca a la pedida (`_on_table`, `near` en `environment_node.py`; lo vigila una prueba).
13. **Con las cinco, lo que manda es la mesa, no el brazo:** mide 70 × 75 cm. Dos al alcance y las cinco a la vista caben siempre que se sortee bastante; las cinco al alcance, nunca. Con la mesa elevada la cámara
    queda 10 cm más cerca y alguna de las otras sale cortada por el borde: se acepta la mitad. Una rama solo cabe con las dos al alcance del mismo lado.
14. **El plan se calcula una vez y se guarda** (`plan_catalogs.sh` → `catalogs_v1/plan.json`), con el lugar de cada herramienta y el `scene_sha` que tiene que salir. Los dos equipos lo siguen, y el grabador se niega si
    la escena es otra. Un procesador sin AVX da las 2000 iguales.
15. **Una malla de URDF no es un sólido:** los eslabones son cascarones abiertos, y preguntar «¿está adentro?» contando cruces de un rayo dio choques que no existían. Toda medida de choque se compara con otra hecha por
    otro método (FCL, `judge.sh`) antes de informarla.

## 5. Evaluación (`docs/plans/plan_evaluacion_simulada_5_herramientas.md`, fijada antes de tener modelos)

- 200 posiciones: 5 herramientas × 2 escenas × 2 alturas × 10, con la misma receta que las demostraciones. Definitivas: `evaluation_v11` (`all_tools.json` y `one_tool.json`, las mismas escenas con las cinco y con una) y
  `evaluation_v11_b`, el segundo juego, sin mirar. Los intentos 2k y 2k+1 son la misma escena pidiendo una u otra herramienta. Un archivo de posiciones no se reescribe: si algo
  cambia, versión nueva y registro en §9 del plan.
- **Techo del experto: 200 de 200 en cada juego.** La portátil y el escritorio dan lo mismo cifra por cifra (46 datos de 200 intentos), y las mismas imágenes a igual marca de tiempo. Política quieta: 0. Cualquier cambio del mundo, del experto o de una herramienta obliga a repetir esa comprobación.
- Con ROS: 90 de 90 (10 casos, 9/9 en cada uno) (2026-12-31).

## 5b. ¿Se parece la simulación a la realidad? El T7 con la tijera roja (2027-01-01, `experiments/celda_xarm5/2027-01-01_real_model_T7/`)

Idea del usuario: un modelo entrenado solo con datos reales, en el mundo actual y sin tocarlo. Si se acerca a la tijera como en el laboratorio, la simulación sirve.

- **Sí se parece.** Con la cámara donde estaba en diciembre, 10 de 10; en el lugar del ensayo real 39 el camino queda a 15 mm del real (mediana) y la señal de término llega a 0,19 en los dos. La tijera reconstruida calza con
  la de las fotos reales a 1 mm.
- **Mundo actual tal cual: 26 de 28** sobre la tijera (mediana 30 mm). Las dos que pierde son con la tijera girada −90° y +45°.
- **No es por ver la garra** (con ella sin dibujar, lo mismo), sino por el lugar nuevo de la cámara: inclinada 18° y a 11 cm del eje, en un brazo de cinco ejes, girarla la hace mirar hacia un lado. Un modelo de antes no
  lo sabe; el nuevo se entrena con esa muñeca.
- **El tope de velocidad del puente importa con la cámara nueva:** la brida va a 7–9 cm/s (p95) para que la cámara vaya a 4–5. Con 5 cm/s se recorta el avance y no el giro, y en un lugar de diez la pierde. En el robot real,
  los topes de las demostraciones (0,10 y 0,67).
- **La cinemática que evita choques, con un modelo de verdad:** nada en 23 de 28; en las cuatro junto a la base el giro de la muñeca queda en su tope (94°) y llega igual.
- Cómo correrlo: `try_real_model.sh` y, por la cadena de ROS, `DECEMBER=1 ros_policy_trials.sh`. La cámara de diciembre tiene el sensor RGB 31 mm a un costado (`december_wrist.py`).

## 5c. Un modelo con selector (implementado el 2027-01-02: `train.py --selector vision|actions`; registro: `experiments/celda_xarm5/2027-01-02_training/`)

**Opciones.** B: el selector entra solo en la red de acciones. D: además, dentro de la visión, con FiLM en los 8 bloques de la ResNet-18. Con la parte de la visión apagada, D es exactamente B: un desarrollo, dos
modelos y la comparación del artículo.

- **Comprobado en memoria sobre el T7, sin entrenar ni guardar:** 55 040 parámetros más (0,19 %), salida idéntica a la del T7 antes de entrenar; con el selector vacío la visión trabaja igual que hoy (capas sin sesgo
  propio); el CUDA Graph lo acepta y cambia de herramienta sin volver a capturar; la visión pasa de 2,17 a 2,26 ms en la portátil (falta medirlo en la Jetson).
- **Trampa:** sumar el selector como canales constantes justo antes del *spatial softmax* no cambia nada, porque el softmax los cancela.
- **El problema que ataca, medido:** 8 de los 32 puntos del T7 siguen a la tijera y, con dos tijeras (12 imágenes reales unidas), quedan a medio camino (mediana 0,41 a 0,63). Aun así, en los 4 ensayos reales con dos tijeras
  llegó a una, dos veces a cada una: lo que falta es poder elegir.
- **Límite:** FiLM elige por aspecto, no por lugar. No distingue dos iguales, y el par difícil serán las dos tijeras (en el robot real la política se guio mucho por el color naranja rojizo).
- **La ayuda 3D del T7 (5a)** reconstruía toda la escena: desde el 2027-01-02 reconstruye solo la pedida (`build_geometry_targets.py --tool-places`, con los lugares que da el simulador). **En demostraciones reales** la posición la da
  la garra al terminar: separa bien 95 de 100 con el ruido y los huecos de la cámara real, sin ningún modelo (`experiments/celda_xarm5/2027-01-02_tool_from_the_gripper/`). Falta integrarlo y probarlo con grabaciones reales.
- **Selector vacío:** dejarlo en cero en ~10 % de los ejemplos, para que también funcione sin pedir ninguna (BESO, RSS 2023, lo hace con la meta).
- **Literatura (versiones publicadas; los números, leídos en las copias abiertas, hay que cotejarlos):** a favor, DeL-TaCo (ICLR 2023), con ResNet-18 y spatial softmax y tres objetos en la mesa: 22,4 % con FiLM contra 7,9 % uniendo la
  tarea después de la visión; BC-Z (CoRL 2021), 100 tareas en una ResNet-18 con FiLM. En contra, BAKU (NeurIPS 2024): 0,90 contra 0,87 en LIBERO-90 y 0,79 contra 0,79 en Meta-World. Sobre la capacidad: BAKU con 10 M de
  parámetros aprende 90 tareas, y con 114 M empeora; *Data Scaling Laws* (ICLR 2025): agrandar la U-Net no ayuda. El T7 ya memoriza sus 421 demostraciones (ADE 2,8 mm en las suyas y 9,0 en las nuevas): falta variedad, no
  tamaño. IROS 2020 (Gubbi et al.): el spatial softmax promedia la posición de varios objetos.

## 5d. Las 2000 demostraciones: cómo se grabaron y cómo se sabe que están bien (2027-01-01)

**2000 de 2000 al primer intento, 0 con fallas, 507 955 imágenes (7,1 h).** Dataset para entrenar, en la PC de escritorio: `demonstrations_sim_v1_xarm5_2027-01-01.zarr` (97 GB, congelado), 1802 para entrenar y 198 para validar.
Cifras: `experiments/celda_xarm5/2027-01-01_catalogs/README.md`. Procedimiento para otra tanda: skill `sim-demo-recording`.

1. **Repartir y transferir a la vez.** La portátil grabó el 72 % de cada catálogo y la PC de escritorio el 28 %, en 3 h; lo de la portátil fue llegando allá por croc mientras se grababa (`share_catalogs.sh`).
2. **Medir de nuevo, no creer.** `check_catalogs.py` no usa lo que anotó el grabador. La prueba que más dice: la altura de la mesa que ve la cámara de profundidad contra la que da la pose del brazo. Con imágenes atrasadas 0,1 s
   da 9,5 mm; en las demostraciones, 1,9 como máximo.
3. **Mirarlas.** Una lámina con el inicio y otra con el fin de las 288 de cada catálogo se revisan en un minuto, y ven lo que ninguna medida busca.
4. **Dos equipos, un mismo resultado.** El dataset se arma en la PC de escritorio, de procesador inestable: cada demostración lleva una huella calculada en la portátil, y allá tiene que salir idéntica.
5. **Validar sin trampa.** Las dos grabaciones de una misma escena (ir a una herramienta o a la otra) caen del mismo lado de la partición; `split_episodes` de `train.py` las repartiría al azar. Por eso se entrena con
   `--val_episodes_file`.

## 5e. Bitácora del 2026-12-30 al 2027-01-01 (103 commits): qué se hizo y dónde está el detalle

| Día | Qué | Dónde |
|---|---|---|
| 30 | Escaneo de las cinco herramientas con la D435i: captura guiada, unión de pasadas, tallado, hojas finas por mapa de alturas, color corregido | `docs/escaneo_3d/README.md`, `experiments/escaneo_3d/2026-12-30_cinco_herramientas/` |
| 30 | Ambiente al aire libre (cielos, nubes, sombras, viento, polvo, rama) y la mesa real medida con las grabaciones del usuario | `docs/plans/plan_ambiente_exterior_celda.md`, `experiments/celda_xarm5/2026-12-30_mesa_real/` |
| 30 | Expertos: PID actual y campo autónomo; elegido el campo | `docs/research/controladores_expertos.md` |
| 30 | Garra simulada rígida (armadura de 0,005 kg·m²) y choque C31 medido | README de la celda, «Qué se parece a lo real y qué no» |
| 30 | Grabador rápido con la hora de la simulación, reparto entre equipos y geometría 3D desde datos simulados | `experiments/celda_xarm5/2026-12-30_grabador/` |
| 30 | Evaluador de políticas y evaluación prerregistrada | `experiments/celda_xarm5/2026-12-30_evaluador/`, `docs/plans/plan_evaluacion_simulada_5_herramientas.md` |
| 31 | Agarres: formas de choque ajustadas, brazo quieto al cerrar, recolector boca arriba en el punto del usuario, rociador más arriba, tijera naranja con bisagra, dos caras | `experiments/celda_xarm5/2026-12-31_agarres/` |
| 31 | Herramientas rehechas pieza por pieza, con materiales | `experiments/escaneo_3d/2026-12-31_parts_and_materials/` |
| 31 | Umbral de la garra (cierra al 50 %, reabre bajo el 10 %) | `experiments/celda_xarm5/2026-12-31_umbral_garra/` |
| 31 | Receta con porcentajes exactos, hojas y papeles que se apoyan, exposición de la cámara, nombres en inglés | `demo_recipe.yaml`, §4b |
| 1 | La misma semilla da la misma escena en cualquier equipo | §4b, puntos 6 a 8 |
| 1 | Demostraciones a 0,10 m/s y 0,67 rad/s; los retardos de la Jetson, solo en la última evaluación | `experiments/celda_xarm5/2027-01-01_speed/` |
| 1 | El brazo a 15 mm o más de sí mismo, con el acople de la cámara, en el experto, la simulación y el puente real | `experiments/celda_xarm5/2027-01-01_self_collision/`, `tools/xarm5/collision/README.md` |
| 1 | El T7, entrenado solo con datos reales, llega a la tijera en la simulación: 26 de 28 | `experiments/celda_xarm5/2027-01-01_real_model_T7/`, §5b |
| 1 | Cinco catálogos de 400, las cinco herramientas en la mesa, plan único, dos evaluaciones y un modelo con selector | `experiments/celda_xarm5/2027-01-01_catalogs/`, §5c |
| 1 | Dónde puede aparecer cada herramienta, por escrito y dibujado | README de la celda; `experiments/celda_xarm5/catalogs_v1/places.png` |

## 6. Errores propios que conviene no repetir

- Dar por hecho un solo modelo para las cinco herramientas sin consultarlo (2027-01-01): él esperaba cinco.
- Proponer el selector dentro del estado (13 números) contra la regla del repo de que toda entrada nueva va en su propia clave. La idea buena, un vector aparte, fue suya.
- Repetir una estimación de peso de otra época: dije 94 MB por demostración y 190 GB en total; medido, 55,5 MB y 111 GB (2027-01-01). El ensayo ahora dice cuánto pesaría cada una.

- Dar por resuelto el agarre con tres posiciones de frente (después dio 26 de 40).
- Leer al revés hacia dónde va la boca del recolector.
- Proponer mover el punto del usuario antes de buscar cómo respetarlo; se podía.
- Comparar dos muñecas con los topes de velocidad de una sola: el T7 «perdía» la tijera por el tope, no por la garra (2027-01-01). Y dar una causa con un solo lugar probado: en los otros nueve el tope no cambiaba nada.
- Descartar su sospecha sobre el escaneo porque el gancho estaba bien ubicado: el resto de la jaula sí estaba mal.
