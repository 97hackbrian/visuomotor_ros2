# Lo flojo de la tijera de fruta y del rociador (2026-12-31)

El usuario vio las cinco herramientas en Isaac y pidió corregir lo que estaba flojo: en la tijera de fruta, las puntas, los bordes y la correa; en el rociador, las letras
borrosas y los bordes irregulares. Mallas y texturas quedan en `datasets/scans/` (fuera de git); los programas, en `tools/scan/refine/`.

## Rociador (`refinado_v3`): listo

La cámara de profundidad ve hundido el plástico negro: 0,7 mm en general y 2,1 mm arriba de la cabeza.

- **Forma** (`forma_por_fotos.py`): se quitaron 4,8 cm³ de flecos que las fotos muestran como fondo, y la superficie se corrió hasta los contornos de 221 fotos.
- **Textura** (`refine.py`): el color de fondo es el promedio de todas las fotos, y el detalle fino sale de una sola foto por zona, alineada con el promedio. El logo, la etiqueta,
  la marca CE, la pantalla y el botón se leen.
- **Contra 25 fotos que no se usaron:**

  | | antes | después |
  |---|---|---|
  | lo que falta en el borde, mediana | 0,71 mm | 0,06 mm |
  | error absoluto, mediana | 1,03 mm | 0,65 mm |
  | error absoluto, percentil 95 | 3,24 mm | 2,48 mm |

- **Base:** con la forma nueva el rociador se balanceaba solo sobre la mesa (1,7° y hasta 6 mm en el mango, con el brazo quieto), porque su base tenía 0,3 mm de desnivel. En la
  prueba del experto se vio como 1 fallo en 40 y ocho intentos con el rociador corrido de 2 a 8 mm. La garra pasa a más de 1 cm: no lo tocaba. Ahora la forma de choque tiene
  la base plana (`base_plana_mm` en `herramientas.yaml`) y se mueve 0,0 mm en 12 s.

## Tijera de fruta (`refinado_v5`): lista

Se rehace entera con `tools/scan/refine/rehacer_tijera_fruta.sh` (4 minutos). Contra 22 fotos que no se usaron para ajustar los mangos:

| Error absoluto en el borde, mediana (percentil 95), mm | `refinado_v4` | `refinado_v5` |
|---|---|---|
| cara 1, 15 fotos | 0,84 (2,50) | 0,65 (2,17) |
| cara 2, 7 fotos | 1,04 (2,52) | 0,65 (2,39) |

Y se distinguen bien un tercio más de bordes (5 529 contra 4 085): los de antes eran demasiado irregulares para medirlos.

**La causa de los bordes ondulados era la unión de las dos caras.** Se ubicaron cinco puntos en 3D por separado en cada cara, leyendo de 6 a 10 fotos cada uno (mm, marco de v4):

| Punto | Cara 1 | Cara 2 | separación en planta, antes → después |
|---|---|---|---|
| eje | 42,6; 32,9; 14,0 | 41,0; 33,6; 8,9 | 1,7 → 0,0 |
| remache izquierdo | 21,6; 37,6; 13,3 | 19,7; 37,9; 8,7 | 1,9 → 0,2 |
| remache derecho | 31,4; 14,4; 14,4 | 30,5; 15,1; 9,4 | 1,1 → 0,5 |
| punta izquierda | 80,8; 71,9; 6,7 | 78,5; 73,4; 7,3 | 2,7 → 0,4 |
| punta derecha | 97,8; 35,8; 6,6 | 96,0; 36,7; 7,0 | 2,0 → 0,5 |

(El eje y los remaches se ven por lados distintos, así que solo cuentan en planta.) Una sola corrección rígida de 0,77° y 1,8 mm lo explica. Comprobación aparte, con los bordes
de las hojas en 20 fotos de la cara 2: la unión vieja queda a 2,4 mm del mejor ajuste, y la nueva a 0,75.

- **Hojas** (`hojas_tijera.py`): la profundidad casi no ve una chapa de 2 mm, y faltaban 5 mm de punta. Son dos placas curvas con bisel: la planta sale de una foto casi desde
  arriba, y la altura, de otras 50. No son planas: bajan de z = 11 mm junto al eje a 7 mm en la punta. Las puntas quedan a 0,5 mm de donde se triangularon aparte.
- **Correa** (`correa_lazo.py`): una cinta cerrada de 2 × 11,4 mm con su lengüeta y su broche, ajustada a las fotos de una sola pasada (entre pasadas cambió de forma).
- **Mangos** (`mangos_tijera.py`): son canales en U recubiertas de plástico, redondas por fuera y con una ranura por dentro. Se ajustan como una sección suave que recorre una línea
  suave: en cada borde de cada foto el rayo es tangente al mango, y eso da la sección. En 22 fotos que no se usaron, el error absoluto (mediana) baja de 0,85 y 0,95 mm (caras 1 y 2) a
  0,48 y 0,60. **Tallar los mangos vóxel por vóxel con los votos de las fotos** (PC de escritorio) dejó escalones, grietas y un extremo con forma de bola: descartado.
- **Chapas** (`chapas_tijera.py`): la altura sale de la profundidad, y el contorno, de una foto casi desde arriba enderezada a 20 píxeles por mm. Antes el hueco del medio estaba
  tapado 3 o 4 mm.
- **Resorte** (`resorte_tijera.py`): una hélice de alambre con las 24 vueltas leídas en la foto. Su centro está a 11,4 mm de altura, a mitad de los mangos (ocho fotos de costado, que coinciden a
  0,2 mm). Dos búsquedas automáticas dieron 8,3 y 8,5: una se confundió con el paso de las vueltas y la otra tomó la cara de arriba de la profundidad.
- **Unión** (`unir_piezas.py`): todas las piezas en un campo de distancia de 0,3 mm. La forma de choque va aparte, sin la correa (es blanda) ni la ranura (los dedos no entran): 46 envolventes
  en vez de 120.

## El medidor de bordes tenía dos sesgos

`contorno_fotos.py` mide cuánto le falta al modelo en cada borde de cada foto. Contaba solo bordes oscuros contra blanco, así que no medía los mangos naranjas. Al agregarlos
aparecieron dos errores que hasta entonces se cancelaban: el punto medio se tomaba en el valor guardado y no en luz (lo claro se ensancha), y el centro del píxel de borde queda
medio píxel adentro del modelo. Corregido y probado con fotos sintéticas (`tests/test_contorno_fotos.py`): con 1,00 mm de diferencia mide entre 0,91 y 0,94 en las cuatro
combinaciones de color. Los números del rociador no cambian: era justo el caso en que se cancelaban.

**Descartado:** estimar el error de la unión con el movimiento rígido que piden los bordes de cada cara. Mezcla el grosor del modelo con la unión: con la unión ya corregida
seguía pidiendo 1,5 mm.
