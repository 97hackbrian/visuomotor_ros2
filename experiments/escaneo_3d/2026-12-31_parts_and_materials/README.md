# Las cinco herramientas, pieza por pieza y con sus materiales (2026-12-31)

El usuario vio las herramientas en Isaac junto a sus fotos y pidió dos cosas: mejorar la tijera de poda, y revisar si el trazado de rayos y los reflejos funcionan, porque con luz fuerte las
herramientas no brillaban. Las mallas, las texturas y las fotos quedan en `datasets/scans/` (fuera de git); los programas, en `tools/scan/refine/`.

## Los reflejos: funcionaba el simulador, no el material

Se pusieron tres esferas de control al lado de la tijera, con sol fuerte y en la mesa real: la cromada refleja el cielo y las lámparas, la de plástico brillante muestra el punto de sol, y la que
llevaba el material de las herramientas no muestra nada. El trazado de rayos y los reflejos funcionan (`RealTimePathTracing`, 3 rebotes). Lo mate era nuestro: un solo material para toda la
herramienta, con rugosidad 0,6 e índice 1,2, puesto así porque la foto ya traía sus brillos pintados.

Ahora cada parte lleva su material (`materials.py`) en una segunda imagen, `orm.png`: rugosidad y metal por texel. De la foto queda solo el **dibujo** (rayas, óxido, letras, vetas): cada píxel
dividido por el promedio de alrededor, sin salirse de su pieza. Así los brillos de ese día no quedan pintados y los pone el simulador.

- **El índice es 1,4 y no 1,5.** En la mesa simulada la luz llega pareja de todos lados, y con 1,5 el plástico negro salía gris.
- **Un metal brillante muestra cada bulto.** Las chapas niqueladas de la tijera naranja, con las ondas de 0,5 mm de la profundidad, parecían papel de aluminio arrugado. Por eso las piezas tienen
  que ser lisas de verdad, y no solo la textura buena.

## Las piezas

Cada herramienta se rehízo como lo que es, con sus contornos leídos en la foto del teléfono (0,09 mm por píxel; la D435i da 0,2). La pose del teléfono sale de detalles triangulados con el escaneo o
de la silueta. Cada pieza es una distancia con signo en una grilla fina, sale como malla cerrada y se queda suelta, con sus aristas y su material (`assemble_parts.py`).

| Herramienta | Qué se rehízo | Pose de la foto | Física |
|---|---|---|---|
| tijera de poda `refinado_v10` (`pruning_shears_parts.py`) | todo: gancho, contrahoja remachada, hoja con su vaciado y su filo, brazos, tuerca dentada, traba, tornillos, resorte de voluta y mangos | 6 detalles, ≤ 0,4 mm; con la focal libre da la de fábrica (2774 px contra 2773) | nueva |
| recolector `refinado_v5` (`fruit_picker_parts.py`) | la jaula como dos medias cáscaras con las ventanas cortadas por planos, el cuello hueco, orejas, gancho, seguros, tuercas y tornillos | bordes de la jaula, 0,41 mm | nueva |
| tijera de fruta `refinado_v8` (`fruit_shears_parts.py`) | hojas con su lengüeta y su bisel, mangos de chapa doblada, perno, remaches y el borde recto del plástico | 5 detalles, ≤ 0,36 mm; estaba 2,8° más cerrada que en el escaneo | la de v6, idéntica |
| hoz `refinado_v3` (`sickle_parts.py`) | la hoja con sus dientes, la virola y el mango torneado | silueta, 0,5 mm | la de v2, idéntica |
| rociador `refinado_v5` (`sprayer_parts.py`) | el tanque con sus 14 estrías y su tapón, la boquilla con sus agarres y su aro, y el cabezal: cilindro, cuello, cuerpo con chaflán, joroba con su lente y pantalla. Del escaneo queda el mango, alisado | silueta, 0,7 mm | la de v3, idéntica |

«Idéntica» está comprobado dato por dato en los USD: envolventes de choque, masas, centros, bisagra y punto de sujeción.

**Lo que se aprendió de cada una**

- **Tijera de poda.** Las dos caras ya estaban unidas a menos de 0,5 mm en planta, pero torcidas 0,6° (puntas trianguladas por separado en cada cara: 1,0 y 1,4 mm de diferencia de altura; corregido en
  `pruning_shears_parts.C2`). Donde se toma, el mango de v9 tenía 15,5 mm
  entre los dedos; en la foto mide 11,3 de través, y en el modelo nuevo quedan 11,8.
- **Recolector.** Las barras se ven derechas hasta la cúpula porque son cortes planos del molde. Definidas así, las ventanas dejan de ondular y las de adelante, que salían rotas porque el fondo era la
  propia jaula, quedan enteras.
- **Tijera de fruta.** El método de la tijera de poda sirve para una tijera con bisagra si se deja girar una mitad al proyectar la foto.
- **Rociador.** El escaneo muestra 14 estrías por vuelta, pero borrosas (0,4 mm de amplitud). La hondura, 1,8 mm, está leída a ojo en la foto: buscarla con los contornos del escaneo no la distingue.
  En el cabezal negro la profundidad se equivoca más: pone un costado 2,4 mm afuera. Los contornos se leyeron en una foto del escaneo casi vertical, enderezada, y se comprobaron sobre otras tres.
  La etiqueta es una calcomanía aparte, con el color de la foto del teléfono: con el «dibujo» sus letras salían apagadas.

## Mirarlas en varias poses

Desde la foto del teléfono todo calzaba. Puestas en la mesa simulada como las deja la física, en seis poses cada una (`lamina_realismo.py --en-poses 6`), aparecieron cuatro defectos y un error:

- un hueco alrededor de la boquilla del rociador, por donde se veía el interior;
- la correa de la tijera de fruta, hundida hasta 7,7 mm en la mesa cuando la tijera descansa sobre su otra cara. Es blanda: ahora lleva dos formas, una por cara, y el mundo muestra la que toca. El
  usuario notó que igual traspasaba la mesa: quedaban 2,9 mm adentro, porque pasa por debajo del mango y en el modelo no lo sostiene. Desde `refinado_v8` se apoya en la mesa en las dos caras;
- las orejas del recolector, asomadas dentro del cuello;
- papel del tablero pintado en el extremo del mango de la hoz, que además es un corte plano y no redondo;
- **y el recolector boca abajo** en parte de las posiciones, cuando el usuario pidió boca arriba y con la cámara siempre en el mismo ángulo. `assemble_parts.py` no copiaba la marca que lo alinea con su boca. Lo
  delataron 3 agarres de 40 que no sujetaban. Ahora armar el mundo falla si la marca falta, y `tools/sim/celda_xarm5/compare_worlds.py` lista lo que cambia de una versión a otra.

## Contra las fotos del escaneo

Error del contorno (mediana del valor absoluto, mm), con una de cada tres fotos buenas de todas las pasadas. **No son fotos apartadas:** las medidas de v9 y de la hoz y el rociador vienen de ellas; las
piezas nuevas salen sobre todo de la foto del teléfono, que no está aquí.

| | antes | ahora |
|---|---|---|
| tijera de poda | 0,75 | 0,65 (y un 37 % más de bordes que se pueden medir) |
| recolector | 0,61 | 0,65 |
| tijera de fruta | 0,48 | 0,47 |
| hoz | 0,98 | 1,03 |
| rociador | 0,51 | 0,72 |

La mejora grande es de aspecto, no de contorno: las siluetas ya estaban a 1 mm o menos. En el recolector, la tijera de fruta y la hoz el contorno quedó igual. En el rociador empeoró 0,2 mm en esta
medida, que favorece al modelo anterior: se había ajustado a esos mismos contornos, y en lo negro sobre negro no son de fiar.

## Color

Luz del color de cada herramienta respecto del blanco de al lado (`mesa_real`):

| | Teléfono | Cámara del robot (D435i) | Isaac |
|---|---|---|---|
| mango rojo, tijera de poda | 0,12 | 0,08 | 0,13 |
| mango naranja, tijera de fruta | 0,23 | 0,18 | 0,24 |
| recolector | 0,43 | 0,33 | 0,41 |
| tanque verde, rociador | 0,42 | 0,13 | 0,21 |
| mango de madera, hoz | 0,62 | 0,30 | 0,36 |

Todas quedan entre las dos cámaras, salvo el rojo y el naranja, que salen 0,01 más claros que en el teléfono. El naranja salía en 0,31 y se corrigió con esta medida, cuidando también el tono: el
reflejo blanco del plástico lo enfría.

## Rehacerlas

    tools/scan/refine/rebuild_{pruning_shears,fruit_picker,fruit_shears_parts,sickle,sprayer}.sh       # de 1,5 a 3 minutos cada una
    tests/test_tool_parts.py                                                           # en la imagen del escaneo

Las fotos del teléfono van en `datasets/scans/<herramienta>/foto_telefono/` (`foto.png` y `camara.json`). No están en git: sin ellas y sin el escaneo, los modelos no se pueden rehacer.
