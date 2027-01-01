# Agarres de las cinco herramientas: forma de choque, profundidad, recolector rodado y sorteo de las demostraciones (2026-12-31)

Salió de revisar los tres fallos del experto en la evaluación del escritorio (197 de 200, `../2026-12-30_evaluador/`) y de una observación del usuario sobre el recolector.
**No se grabó ninguna demostración.** Todo se comprobó con el evaluador, que no guarda episodios.

**Resultado:** con todo corregido, el experto logra **200 de 200** en `evaluacion_sim_v2` (`../evaluaciones/experto_campo_v2/`): 40 de 40 con cada herramienta, 100 de 100 con la
mesa baja y 100 de 100 con la elevada, siempre con las hojas adelante y sin intentos inválidos. El recolector, con el punto corrido 16 mm (mundo `celda_rec_16.usda`), se mueve
0,8 mm como máximo antes de cerrar. **Lo vigente para el recolector está en §8.**

## 1. La forma de choque estaba inflada

La garra se detenía antes de tocar los mangos, porque la descomposición convexa automática del simulador tapaba las partes cóncavas:

| Herramienta | Ancho del mango | La garra se detenía a | Empujaba al cerrar | Con la forma nueva, empuja |
|---|---|---|---|---|
| tijera_poda | 15 mm | 25 mm | 4,0 mm | 1,9 mm |
| tijera_fruta | 13 mm | 19 mm | 2,8 mm | 0,2 mm |
| recolector | 38 mm | 40 mm | 0,8 mm (sin rodar) | 0,2 mm (alineado y con el punto corrido, §7) |
| rociador | 33 mm | 40 mm | 2,6 mm | 0,1 mm |
| hoz | 27 mm | 38 mm | 1,3 mm | 0,2 mm |

La tijera roja quedaba tomada por una cuña que no existe y se soltaba en 2 de 40. Primero se pensó que era el giro del agarre: los mangos de las
dos tijeras estaban girados unos 6° respecto de la garra (las marcas del usuario, menos de 2°). Se alinearon, y la ventana de marcado ahora alinea sola, pero **no bastó**:
volvió a fallar 2 de 40.

`tools/scan/refine/colision.py` reemplaza esa descomposición por envolventes convexas que siguen la superficie (0,6 mm junto al punto de sujeción, 4 mm en el resto;
de 10 a 120 por herramienta). El ancho entre los dedos coincide con la malla a 0,2 mm en las cinco, y la garra ahora se detiene donde debe: la abertura medida en la
simulación (−0,0087, −0,0084, −0,0062, −0,0066 y −0,0075) es la que da la geometría oficial de la garra para esos anchos (−0,0088, −0,0085, −0,0061, −0,0067 y −0,0073). La malla del recolector viene de siluetas y al simplificarla se perdía
la punta del gancho (hasta 28 mm): para esa, 40 000 caras.

## 2. Los dedos tomaban con la punta

La cara plana de los dedos va de 141 a 179 mm desde la brida, y el experto ponía el punto de sujeción a 175. Ahora va a 162, el centro de esa cara. En las acostadas sigue
mandando la altura mínima de la brida sobre la mesa (0,185 m): las puntas quedan a 5–8 mm de ella.

**Un error de este mismo cambio, corregido:** la altura mínima estaba escrita para la mesa baja. Con la mesa elevada 10,4 cm las puntas quedaban por debajo de la superficie y la
garra no podía cerrar: en la primera evaluación completa fallaron las dos tijeras en las 40 posiciones con mesa elevada (0 de 40; con la mesa baja, 40 de 40), y la hoz cerraba
a medias. El ensayo numérico no lo vio porque no modela el contacto. Ahora el experto recibe la altura de la mesa (`make_goal(…, mesa=…)`, `mesa_m` en el estado del ambiente)
y lo comprueba `tests/test_agarre_y_mesa.py`.

## 3. El rociador cerca de la base

El error 31 del intento 130 no fue un choque. Con el codo plegado las juntas llegaban a 2,6 rad/s, y el desvío del seguimiento pasó el umbral de colisión de la caja virtual.
El experto ahora frena cuando el codo está plegado (`experts.py`, 2,3 rad/s como máximo): ese intento y los seis más cercanos a la base salen bien.

## 4. El recolector: rodado, boca arriba y siempre visto en el mismo ángulo (pedido del usuario)

Es casi un cilindro y se escaneó con soportes: nunca se queda en esa posición. `asentar_herramienta.py` lo suelta desde 24 giros y anota dónde descansa: son 10 posiciones.
El usuario fijó dos reglas más: la garra tiene que tomarlo con la boca hacia la cámara, de modo que **la cámara termine siempre en el mismo ángulo respecto de la herramienta**, y no
puede aparecer en ángulos difíciles o imposibles para el robot.

- **Marco de sujeción fijo a la herramienta** (`poner_sujecion.py --mira`): la garra avanza hacia adentro de la boca, con la jaula del lado de la cámara (`make_goal(…, mira=…)`).
- **El xArm5 solo se inclina en su propio plano.** Si el recolector está rodado, la garra puede alinearse solo cuando el cuello queda atravesado al brazo. El sorteo descarta las
  poses en que faltarían más de 8° (`mira_desvio_max_deg`).
- **Quedan tres posiciones de descanso:** la boca a 7°, 34° y 36° de la vertical (`mira_max_deg: 37`). A 41° un dedo pasaría a 2 mm de la mesa; las otras miran de costado o hacia ella.
- **La brida no baja de 0,205 m** (límite del puente). Rodado 34–36°, el experto se inclina hasta 31° y toma 8 mm menos profundo: queda a menos de 5° de la alineación exacta en el plano
  del brazo. Sin ese ajuste el puente dejaba la garra 14 mm corta y empujaba el recolector 9 mm.

## 5. El sorteo ataba factores

El grabador sorteaba la pose con Halton (bases 2, 3, 5 y 7) según el número de demostración. Con cinco herramientas por turnos, la base 5 dejaba a **cada herramienta en un
quinto de los giros** (la tijera roja, de −108° a −37°). Además el ambiente usa las mismas bases, y el escenario quedaba atado a la mitad de la mesa en x. Un modelo habría
aprendido esos atajos. `sorteo.py` usa bloques de 50 demostraciones por herramienta en los que cada factor recorre todo su rango en un orden al azar, y cada herramienta tiene
sus propias semillas de ambiente. `tests/test_sorteo_demostraciones.py` lo comprueba para las 500 demostraciones: por herramienta, ningún factor de la pose se correlaciona con
el ambiente más de 0,29 (lo esperable por azar con 100 muestras).

## 6. Herramientas que colgaban de la mesa

En 41 de las 200 posiciones de la evaluación v1 (48 de la v1_b) la herramienta no cabía entera en la mesa: la hoz, en 19 de 40. En dos de ellas la hoja quedaba fuera del borde y la
hoz se volcaba más de 60°. El control solo miraba cuánto se corría el punto de sujeción (15 mm), así que una herramienta volcada podía pasar. Ahora el grabador y el evaluador exigen
que la herramienta entera quede a 1 cm o más del borde (`_sobra_en_la_mesa`, con su contorno real en cada posición) y rechazan las inclinadas más de 12° (`_volcada`).

## 7. El gancho del recolector y el punto del usuario

Los dedos miden 29 mm de ancho y el punto marcado está a 5 mm de la jaula. Con la boca hacia la cámara, el gancho queda justo del lado en que baja un dedo, a 40–53 mm del eje del cuello, y
la garra abierta llega a 44,5. A la profundidad de las demás herramientas el dedo lo pisaba y arrastraba el recolector hasta 55 mm antes de cerrar.

- **No es un error del escaneo** (sospecha del usuario): se proyectó la línea central del gancho sobre 213 fotos de las dos pasadas; está a 1,5 mm como mucho de donde lo muestran.
- **Se propuso correr el punto 12 o 16 mm** hacia el extremo del cuello. El usuario vio el video de las tres opciones y prefirió su punto.
- **Con su punto exacto, tomar menos profundo no basta.** Con la brida a 0,174 m del punto (12 mm menos) el dedo pasa por encima del gancho y sujeta en las tres posiciones de frente, pero en
  las 40 de la evaluación solo 26: tan arriba, los dedos cierran sobre el arranque de la jaula, que es más ancho e inclinado, y resbalan.
- **Dos salidas que sujetan** en diez posiciones variadas de `evaluacion_sim_v2`: su punto exacto con la garra a medio abrir (55 mm, el dedo pasa entre el cuello y el gancho), o el punto
  corrido 6 mm con la garra abierta y la brida a 0,174 m. **El usuario eligió su punto exacto con la garra abierta del todo desde el inicio** (2026-12-31).
- **Cómo se cumplen las dos cosas** (`experts.Cierre`): la garra baja abierta hasta que la brida queda a 0,176 m del punto, por encima del gancho; empieza a cerrar y, al 25 % del cierre, cuando
  el dedo ya está del lado de adentro del gancho, termina de bajar a 0,162 m (0,12 m/s, unos 0,15 s). Solo lo hace el recolector (`brida_cerrada_m`); las otras cuatro cierran quietas.

  | Variante (punto exacto, garra abierta) | Sujeta | Empuje máximo | Se mueve al cerrar |
  |---|---|---|---|
  | baja al 45 % del cierre | 8 de 10 | 2,1 mm | 8,0 mm |
  | baja al 35 % | 8 de 10 | 1,5 mm | 7,8 mm |
  | baja al 25 % | 20 de 20 | 2,4 mm | 7,1 mm |
  | ídem, dentro del experto, girando la muñeca al cerrar | 37 de 40 | — | — |
  | **ídem, con la inclinación final desde antes** | **39 de 40** | **2,4 mm** | **1,9 mm** (26 posiciones ladeadas) |

  Con la mesa baja y el recolector a más de 30° no se puede llegar a 0,162 m con toda la inclinación (piso del puente: 0,205 m): la garra se endereza 2–4° y termina a 0,170 m. La primera
  versión hacía ese giro mientras cerraba, y ahí fallaba: un C24 y dos resbalones. La única falla que queda cerró bien, pero al levantarla (comprobación oculta) subió 29,7 mm de los 30
  exigidos.
- **Con el recolector rehecho** (`refinado_v3`, ver `experiments/escaneo_3d/2026-12-31_jaula_recolector/`) la única falla desaparece: **40 de 40**, empuje máximo 0,4 mm y sin resbalar al
  levantarlo (`../evaluaciones/experto_recolector_v4/`). El arranque de la jaula ya no tiene astillas que separen los dedos.
- **Con ROS** (driver oficial y puente real, `check_ros_flow.py`): 7 casos de 7 y 63 comprobaciones de 63, con las cinco herramientas; el recolector y el rociador, con las dos alturas de
  mesa (`prueba_ros.txt`).
- La comparación con la garra siempre vertical (antes de alinearla con la boca) está en `../evaluaciones/recolector_marca_usuario/` y `recolector_cuello_12mm/`.

## 8. El empujón al cerrar, corregido (observación del usuario sobre el video, 2026-12-31)

El usuario vio en el video del recolector que, con la garra ya cerrándose, el brazo «hace como un pequeño empujón o espasmo hacia la herramienta». Era el experto: la solución de §7 bajaba los
últimos 14,0 mm con la garra en movimiento (medido en un video nuevo). **Regla nueva: el brazo llega, se queda quieto y recién entonces cierra.** `experts.Cierre` y `brida_cerrada_m` ya no
existen; hay una sola pose (`experts.meta`).

Para llegar al final con la garra abierta del todo, el dedo tiene que pasar libre junto al gancho. Se midió con la garra oficial (`tools/xarm5/gripper_model.py`) contra `refinado_v3`, girando la
garra alrededor del cuello. En cada celda, los milímetros libres al bajar y mientras cierra:

| Giro de la garra | Brida a 0,166 m | 0,170 m | 0,174 m |
|---|---|---|---|
| 0° (la mirada de §4 a §7) | toca | toca | 2,8 y 0,7 |
| 4° (frente exacto de la boca) | toca | 2,3 y 0,2 | 6,2 y 3,5 |
| 8° | toca | 5,8 y 2,9 | 9,8 y 6,2 |
| **10° (elegido)** | 3,6 y 0,8 | **7,6 y 4,1** | 11,5 y 6,5 |

- **El frente de la boca estaba mal medido por 4°.** Sale del plano de simetría de la jaula (espejo a 0,5 mm). La mirada de antes se apartaba 4° hacia un lado; la nueva, 6° hacia el otro. En la
  imagen de la muñeca casi no se nota, y sigue siendo siempre la misma.
- **Elegido:** 10° y la brida a 0,170 m, siempre. En 60 posiciones sorteadas, con la orientación que el robot alcanza de verdad, el dedo queda a 4,3 mm o más del gancho al bajar y a 1,5 o más al
  cerrar. Las posiciones de descanso posibles son cinco (rodado de −22° a 35°), repartidas a los dos lados.
- **Punto de sujeción y apertura:** no cambian. Es el punto exacto del usuario, con la garra abierta del todo hasta que empieza a cerrar.

Con física, brazo quieto y posiciones propias, distintas de las de la evaluación:

| Caso | Altura exacta | 4 mm más arriba | 4 mm más abajo |
|---|---|---|---|
| **Girada 10°, brida a 0,170 m** | **40 de 40** | **40 de 40** | **40 de 40** |
| Frente exacto (4°), brida a 0,174 m | 20 de 20 | 14 de 20 | sin terminar |

En los 120 cierres de la opción elegida, el brazo se movió 0,07 mm como máximo desde la orden de cerrar, la garra no tocó nada antes y el recolector se corrió 0,8 mm como máximo. De frente
exacto, la garra tiene que quedar más arriba y toma con el borde de los dedos: por eso no perdona un error de altura, que una política sí va a tener.

El evaluador, el grabador y `check_ros_flow.py` miden desde ahora cuánto se mueve el brazo al cerrar (`brazo_al_cerrar_mm`), y el grabador no guarda una demostración en que pase de 1 mm.

**Evaluación completa con el experto y las cinco herramientas: 200 de 200** (`../evaluaciones/experto_cierre_quieto/`, mundo `6b5d98d24ba309b0…`).

| Herramienta | Sujeta | Brazo al cerrar, máximo | Herramienta al cerrar, máximo |
|---|---|---|---|
| tijera_poda | 40 de 40 | 0,25 mm | 2,0 mm |
| tijera_fruta | 40 de 40 | 0,06 mm | 0,4 mm |
| recolector | 40 de 40 | 0,05 mm | 5,4 mm (los otros 38, 0,3 o menos; uno, 1,4) |
| rociador | 40 de 40 | 0,03 mm | 0,2 mm |
| hoz | 40 de 40 | 0,25 mm | 0,7 mm |

En una posición de las 40 el recolector rodó 6,5° al cerrarse la garra: descansaba en su posición menos estable y el dedo rozó el gancho. **Se queda así:** el usuario quiere el entorno más
realista posible, y esas reacciones de la herramienta pasan también con la real (2026-12-31). La forma de choque del gancho sobresale 1,7 mm como máximo por donde pasa el dedo.

**Con ROS** (driver oficial y puente real), el recolector con las dos alturas de mesa: 18 comprobaciones de 18. **Ensayo del grabador, sin guardar nada:** 10 recorridos de 10, dos por
herramienta, con el brazo quieto a 0,34 mm o menos y 2 s o más de señal de término.

## 9. El rociador, tomado más arriba (pedido del usuario, 2026-12-31)

El usuario marcó dos veces sobre una imagen dónde prefería el agarre, y pidió la garra perpendicular al mango. La segunda marca, «un poquito más abajo» que la primera, es la que vale. Se llevó
al modelo proyectando el píxel con la cámara de esa vista sobre el plano medio del mango; cae a 1,6 mm de su centro.

| | Antes | Ahora |
|---|---|---|
| Punto en el marco de la herramienta (mm) | 76,5; 1,8; 151,2 | 64,8; 2,6; 184,3 (35 mm más arriba) |
| Eje del mango en ese lugar | 19,4° de la vertical | 19,5° |
| Ancho entre los dedos | 33 mm | 33,7 mm |
| Junta más rápida en 400 aproximaciones | 2,72 rad/s | 2,27 rad/s |

**Con física, 40 de 40** en las posiciones de la evaluación, con las dos alturas de mesa (`../evaluaciones/rociador_punto_alto/`): el brazo se movió 0,05 mm al cerrar como máximo y el
rociador, 0,2. La garra no toca el cabezal ni la botella: 27 mm libres al llegar abierta y 6 al cerrar. El codo se pliega menos, y la cámara de la muñeca ve el cabezal entero al terminar. La primera marca, 56 mm
más arriba y con la garra a 30,7°, también cabía.

## 10. El rociador con el modelo final, y la hoz y las tijeras por sus dos caras (2026-12-31)

El usuario preguntó si la hoz aparecería por las dos caras. No: salía siempre por la que se escaneó arriba. `asentar_herramienta.py` la soltó desde 24 giros y descansa de dos maneras, una por
cara (54 % y 46 % de las veces); ahora sale mitad y mitad, con `apoyos.json`, igual que el recolector rodado. Las hojas quedan adelante en las dos, y la punta cae a un lado o al otro.

| Experto, brazo quieto (`../evaluaciones/rociador_y_hoz_dos_caras/`) | Resultado | Brazo al cerrar, máx. | Herramienta corrida antes de cerrar, máx. |
|---|---|---|---|
| rociador, modelo `refinado_v3` | 40 de 40 | 0,06 mm | 0,3 mm |
| hoz, cara de siempre arriba | 21 de 21 | 0,33 mm | 0,4 mm |
| hoz, la otra cara arriba | 17 de 17 | 0,33 mm | 0,4 mm |
| tijera de poda, cara de siempre arriba (`../evaluaciones/tijera_poda_dos_caras/`) | 19 de 19 | 0,24 mm | 1,9 mm |
| tijera de poda, la otra cara arriba | 21 de 21 | 0,24 mm | 2,4 mm |

**Las dos tijeras también** (el usuario dijo que sí a la propuesta). La de poda descansa en 24 de 24 caídas sobre una cara o la otra; la de fruta se prueba con su modelo final.

Dos posiciones de la hoz no contaron: se habían sorteado para la cara de siempre, y dada vuelta colgaba 126 y 143 mm fuera de la mesa. El sorteo definitivo ya revisa el borde con la cara que toca.

**El primer intento con el rociador nuevo falló 1 de 40**, y en ocho quedó corrido de 2 a 8 mm antes de cerrar. La garra no lo tocaba (pasa a más de 1 cm): se balanceaba solo, con el brazo
quieto, porque su base tenía 0,3 mm de desnivel (1,7° y hasta 6 mm en el mango). Con la base plana en la forma de choque se mueve 0,0 mm en 12 s.

## 11. La tijera de fruta por los dos mangos, con bisagra (decisión del usuario, 2026-12-31)

Los revisores preguntarán por qué se toma un solo mango. Decisión del usuario: la **roja** (`tijera_poda`), por un solo mango; la **naranja** (`tijera_fruta`), por los dos, y al cerrar la garra
la tijera se cierra. En todas, la garra empieza abierta del todo y termina cerrada.

**El modelo** (`tools/scan/refine/articular_tijera.py`): dos cuerpos rígidos unidos en el eje, y el resorte, que solo se ve y se comprime entre los dos. Cierra 40°: el ángulo que cruza las
hojas, y también el que deja la punta del otro mango dentro de la correa, que en la tijera real abraza los dos mangos cerrados. Sola y abierta, no se mueve (0,00 mm en 3 s).

**El punto lo eligió el usuario sobre una imagen a escala:** 5 mm más abajo que su marca original entre los dos mangos. Pidió bajarlo «un poquito», hacia donde los mangos se curvan. Los dedos tienen
una cara de 29,5 mm de largo y los mangos se abren hacia abajo, así que bajar cuesta espacio (garra real, 85 mm):

| Punto | Libre a cada lado al llegar |
|---|---|
| su marca original | 4,6 mm |
| **5 mm más abajo (elegido)** | **3,4 mm** |
| 8 mm más abajo | 2,5 mm |
| de lleno en la curva, 22 mm más abajo | no entra: faltan 3,4 mm por lado |

Cerrada, en todos los dedos terminan apoyados en las chapas, que son lo más ancho. Correr el punto 10, 15 o 20 mm hacia las hojas tampoco da más tolerancia de altura (0 de 12 a 181–183 mm).
Las dos tablas que siguen se midieron con la marca original; con el punto elegido, a 177,5, 178,5 y 180 mm sujeta 12 de 12, a 179 mm 3 de 4 (se cerró entera y resbaló al subir), y corrida 3 mm
hacia cada lado, 8 de 8.

**Altura.** Muy abiertas, las puntas de los dedos quedan 1 cm más arriba que cerradas. Tienen que pasar por debajo de la mitad del mango (9 mm sobre la mesa) y no tocar la mesa al terminar:

| Brida sobre la mesa | Se cierra | Sujeta |
|---|---|---|
| 185 mm (la de las demás herramientas) | 2–3° | 0 de 4 |
| 182 y 181 mm | 4–11° | 0 de 8 |
| 180 mm | 40° | 38 de 40 (los dos fallos, con la mesa baja) |
| 178 y 179 mm | 40° | 12 de 12 |
| 176 y 177 mm | 22–30°: los dedos tocan la mesa; termina de cerrarse al subir | 8 de 8 |

Queda en 178,5 mm (`despeje_m` en `cell_params.yaml`), con **±1,5 mm de tolerancia en altura**. **A esa altura, 40 de 40** en las posiciones de la evaluación, por las dos caras y con las dos
alturas de mesa (`../evaluaciones/tijera_fruta_dos_mangos/`): la tijera se cierra entre 38 y 41° en todas, el brazo se mueve 0,56 mm como máximo mientras la garra cierra, y la tijera se corre
hasta 12 mm hacia adelante al cerrarse. Cuatro intentos por caso:

| Cambio | Sujeta |
|---|---|
| resorte con la mitad de fuerza | 4 de 4 |
| resorte con el doble de fuerza (27 N por dedo al terminar) | 2 de 4: la garra se queda a 16–22° |
| roce 0,6 en vez de 0,9 | 4 de 4 |
| garra corrida 3 y 5 mm hacia un lado | 8 de 8 |
| garra corrida 4 mm hacia el otro | 3 de 4 |

**Lo que falta comprobar en la tijera real**

- **La fuerza del resorte es una estimación** (2 N por dedo al empezar y 14 al terminar). Basta cerrar la garra real sobre la tijera: si no la cierra, este agarre no sirve.
- **El límite de altura del puente real es 205 mm** (`xarm5_wrist_v2_params.yaml`: 5 mm entre la punta cerrada y la mesa) y haría falta 198. Solo la simulación usa 198
  (`brida_z_min_m` en `grabacion_params.yaml`): cambiar el del robot lo decide el usuario. A 198, la garra cerrada sin nada llega a la mesa.

**Para el artículo: a la altura del agarre las dos tijeras miden lo mismo,** 75 mm entre los bordes de afuera (la garra abre 85). La roja solo es más ancha en la punta de los mangos (140 contra
115 mm). «La roja no entra» no se sostiene con esas medidas; lo que puede distinguirlas es la fuerza de cierre, y hay que medirla con la garra real.

## 12. El mundo final, comprobado de punta a punta (2026-12-31, mundo `05a29239f9eda66e`)

- **Experto: 200 de 200** en `evaluacion_sim_v6` (`../evaluaciones/experto_mundo_final/`), 40 de 40 por herramienta, por todas sus caras y posiciones de descanso.
- **Con ROS** (driver oficial y puente real): 90 comprobaciones de 90, en diez casos: las cinco herramientas con las dos alturas de mesa. Para la tijera de fruta, con el límite de altura en 0,198 m
  en un archivo temporal; el del repositorio sigue en 0,205.
- **Ensayo del grabador, sin guardar nada:** 10 recorridos de 10, dos por herramienta. La garra empieza abierta del todo y termina cerrada, con 2,0 s o más de señal de término, y el brazo se mueve
  0,33 mm como máximo al cerrar.
- **Realismo:** `lamina_realismo.py` pone cada herramienta desde el mismo punto que cinco fotos del usuario sobre el mantel. Luz del color de cada una respecto del blanco de al lado:

  | | Teléfono | Cámara del robot (D435i) | Isaac |
  |---|---|---|---|
  | mango rojo, tijera de poda | 0,12 | 0,08 | 0,13 |
  | mango naranja, tijera de fruta | 0,23 | 0,18 | 0,24 |
  | recolector | 0,43 | 0,33 | 0,36 |
  | tanque verde, rociador | 0,42 | 0,13 | 0,15 |
  | mango de madera, hoz | 0,62 | 0,30 | 0,42 |

  Isaac queda más cerca de la cámara del robot que del teléfono en el recolector, el rociador y la hoz; en las tijeras, igual que el teléfono. De cerca, la más floja es la tijera de poda (hojas
  redondeadas, resorte como una barra); después, los bordes del recolector.

## 13. Las herramientas rehechas por piezas, comprobadas otra vez (2026-12-31, mundo `e8b689c75da355ab`)

Las cinco se rehicieron pieza por pieza (`experiments/escaneo_3d/2026-12-31_parts_and_materials/`). La física de la tijera de fruta, el rociador y la hoz es idéntica; la tijera de poda y el recolector
tienen forma de choque nueva.

- **Experto: 200 de 200** en `evaluacion_sim_v9` (`../evaluaciones/experto_mundo_v9/`), con ambas alturas de mesa, las dos escenas y todas las caras y posiciones de descanso. 40 de 40 con cada una; al cerrar, el brazo se mueve 0,34 mm como máximo.
- **Tijera de poda:** el mango mide 11,8 mm entre los dedos (15,5 en el modelo anterior). 40 de 40 ya con las posiciones de la v6 (`../evaluaciones/poda_por_piezas/`).
- **Recolector:** el cuello es ahora un tubo de 23 mm con dos orejas atornilladas, y los dedos cierran sobre las orejas. Alineada la garra con la boca, cierra siempre a la misma abertura y al cerrar
  lo corre 0,4 mm como máximo.
  - Con la garra derecha y el recolector rodado 31°, los dedos tocan las orejas por las esquinas: queda tomado, pero al levantarlo resbala unos 12 mm. La alineación con la boca, pedida por el usuario para
    que la cámara vea siempre lo mismo, es también la que da un agarre firme.
- **Con ROS** (driver oficial y puente real): 90 de 90 (10 casos, 9/9 en cada uno). **Ensayo del grabador, sin guardar nada:** 12 de 12.
- **En la PC de escritorio, con el mismo mundo (2027-01-01):** 200 de 200 en `evaluacion_sim_v9` (`../evaluaciones/experto_v9_escritorio/`) y **200 de 200 en `evaluacion_sim_v9_b`**
  (`../evaluaciones/experto_v9_b_escritorio/`), que se corría por primera vez: 40 de 40 con cada herramienta en los dos juegos, y el brazo se mueve 0,37 mm como máximo al cerrar.
  - **Los dos equipos dan lo mismo, cifra por cifra:** en los 200 intentos de la v9 coinciden los 46 datos que guarda el evaluador (tiempos, errores, abertura de la garra, cuánto sube la herramienta…).
    Solo cambia el reloj: 47 minutos en la de escritorio y 18 en la portátil, con dos simuladores cada una. Las imágenes, en el §16.
  - **Huella completa del mundo: `02151530ac3e62ed`, la misma en los dos.** La que anotaron estas corridas (`mundo_completo_sha256`) no coincide, porque contaba también archivos sueltos de la carpeta;
    desde `efed268` cuenta solo los 56 que el mundo usa.

## 14. La receta del lote, y cuatro cosas que no se veían (2026-12-31)

**La receta (pedido del usuario).** Cuántas demostraciones tocan de cada cosa se elige en porcentajes, en `tools/sim/celda_xarm5/demo_recipe.yaml`, y se cumplen exactos: con 500, cada ArUco queda 300
veces libre, 150 tapado a medias (30 a 70 %) y 50 del todo. El reparto es parejo por herramienta y por mitad del lote, y la misma receta da siempre el mismo lote (`demo_recipe.py`;
`tests/test_demo_draws.py`). Si lo que tapa no cabe con la herramienta en ese lugar, cambia el lugar y no el porcentaje: pasa en un 5 a 7 % de los casos.

**Las hojas se incrustaban en las herramientas (lo vio el usuario).** Iban a una altura fija y solo evitaban el punto de agarre. Ahora cada hoja cae como una placa rígida sobre un mapa de alturas de la
herramienta, lo que tapa los ArUco y las hojas ya puestas, hasta que la sostienen tres puntos (`leaves.py`). Nada queda donde cierra la garra ni entre los mangos de la tijera con bisagra, y las que están
encima se mueven con la herramienta. `check_leaves.py`, contra las mallas de verdad y en 1.200 escenas (las 400 posiciones de evaluación y 800 ambientes más): nada atraviesa nada, lo tapado a medias
queda entre 28 y 70 %, lo tapado del todo al 100 %, y la herramienta se ve desde arriba en un 73 % o más.

**La correa de la tijera de fruta traspasaba la mesa (lo vio el usuario).** En la tijera real la correa pasa por debajo del mango y lo sostiene un poco; aquí es solo visual, el mango baja hasta la mesa y
la cinta quedaba 2,9 mm adentro. Ahora se apoya en la mesa en las dos caras, aplastada bajo el mango (`articular_tijera.py`, `refinado_v8`). La física es idéntica, dato por dato.

**La exposición automática de la cámara no hacía nada en el grabador ni en el evaluador.** Isaac escribe la suya (0,02 s) en la capa de sesión, que manda sobre la que ponía nuestro nodo en el archivo.
Afuera, al sol, la mesa salía quemada (237 de 255), y con nubes, oscura (70). Corregido, queda entre 163 y 178 con cualquier luz (en las fotos reales, 160 a 175). No había demostraciones grabadas. Ahora
el grabador y el evaluador se niegan a seguir si la imagen no llega al brillo pedido. Las imágenes finales de las evaluaciones anteriores tienen ese defecto; sus resultados no cambian, porque el experto
no mira la imagen.

**La sombra de quien pasa no llegaba a la mesa.** La persona caminaba tan lejos que su sombra rozaba el borde: el 25 % de la receta habría sido solo un número. Ahora camina al lado de la mesa, sin atravesarla
ni atravesar el robot, y su sombra pasa entre 5 y 30 cm más allá del centro, sobre la herramienta; a la persona no la ve ninguna cámara. Se comprobó en seis escenas, con una imagen cada medio segundo. Por lo
mismo, la primera nube de `sun_and_clouds` pasa siempre entre los 2 y los 7 s: una demostración dura unos 12.

## 15. La misma semilla no daba la misma escena en otro equipo (2027-01-01, mundo `8249b3edda45dc19`)

Apareció al comparar la imagen final de los 200 intentos de la v9 entre la portátil y el escritorio. El movimiento era idéntico (§13) y con la mesa real las imágenes también (1,3 niveles de 255 como máximo, lo mismo
que la portátil contra sí misma), pero afuera diferían hasta 11. Repetir en la portátil no lo mostraba: en el mismo orden daba lo mismo, aun con el simulador frenado a propósito. Eran tres errores:

- **Hojas en otro lugar.** Una hoja es simétrica y puede caer hacia cualquiera de sus dos lados; el empate lo resolvía el último decimal, y la biblioteca de álgebra suma en otro orden en cada procesador. Al cambiarla
  (`OPENBLAS_CORETYPE`), 76 de las 100 escenas de afuera salían distintas. Ahora `leaves.py` suma siempre en el mismo orden (`matmul`) y redondea antes de comparar. Las 400 escenas de evaluación salen iguales
  bit a bit aunque se le quiten al procesador todas sus instrucciones rápidas.
- **Cámara torcida.** El temblor del viento solo se deshacía si la escena tenía viento. Una sin viento se quedaba con el último de la anterior: hasta 0,2° y 0,5 mm, unos 2 píxeles.
- **Motas, bruma y ruido de la imagen.** Seguían el tiempo desde que se abrió el simulador. Ahora, el de cada escena.

Con las mismas ocho escenas en dos órdenes distintos coinciden hojas, trapos, sombras y cámara. Queda el grano del dibujado en las sombras que se mueven, que cambia de un cuadro a otro (2 a 4 niveles de 255).

De paso, una hoja pedida «sobre la herramienta» podía quedar apoyada junto al filo de la hoz, a 3–6 mm (1 escena de 1.200): lo que va encima se mide ahora sin el margen del mapa.

Cada demostración y cada intento guardan `scene_sha`, un resumen de qué quedó puesto y dónde. **Nada de lo anterior cambia los resultados del experto,** que no mira la imagen, y no había demostraciones grabadas.

**Comprobado otra vez con el mundo nuevo** (huella completa `69d0ad73fb4d9a96`):

- **El sorteo da las mismas 400 posiciones,** y todo lo que tapa y lo que se posa sigue cabiendo: `evaluacion_sim_v9` y `v9_b` no cambian. `check_leaves.py`, 1.200 escenas contra las mallas: ningún problema.
- **Experto en la portátil: 200 de 200** en la v9 (`../evaluaciones/expert_v9_laptop/`), con los mismos números que en el mundo anterior. Los 200 `scene_sha` son los que se calculan sin abrir el simulador.
- **Con ROS:** 90 de 90 (10 casos, 9/9 en cada uno). **Ensayo del grabador, sin guardar nada:** 12 de 12, con el brazo quieto a 0,2 mm y 2,01 s o más de señal de término.
- En el escritorio, §16.

## 16. La edad de la imagen, y por qué el lote se puede repartir (2027-01-01)

Con el mundo `8249b3edda45dc19`, el escritorio dio también **200 de 200** en la v9, a 0,15 m/s (`../evaluaciones/expert_v9_desktop/`) y a 0,10 (`../evaluaciones/expert_v9_0.10_desktop/`), con los mismos números que la portátil y los mismos 200
`scene_sha` (`1360b0319145f2a0`): los dos equipos ven las mismas escenas. Aun así, las imágenes finales con viento diferían hasta 6 niveles de 255. Era otra cosa:

- **La última imagen no tiene la misma edad en los dos.** El render la entrega dos cuadros después en la portátil (100 ms) y uno en el escritorio (50 ms), siempre igual. Con viento, un cuadro ya corre la cámara 1–2
  píxeles.
- **Las demostraciones no se ven afectadas.** El grabador empareja la pose con la marca de tiempo de cada imagen, y la marca es correcta: a igual marca, las imágenes de los dos equipos difieren en 0,9–1,1 niveles
  (el grano del dibujado), y con un cuadro de corrimiento, en 1,6–1,8. **El lote se puede repartir entre los dos.**
- **La evaluación de un modelo sí:** le habría llegado la escena atrasada respecto del brazo, y distinto en cada equipo. Ahora el mundo espera: el evaluador vuelve a dibujar sin que pase el tiempo hasta tener la
  imagen de ese instante (`esperar_imagen`, en `celda_sesion.py`). El movimiento no cambia en nada (ocho intentos del experto, iguales en todos los datos) y cada intento tarda un 50 % más de reloj.

## 17. El robot atravesaba la rama y la hoja que vuela (2027-01-01, mundo `1a32900be225b683`)

Se vio al preparar los videos para el usuario: la cámara de la muñeca no lo muestra, la vista de afuera sí. La rama colgaba a un lado fijo (13–20 cm del centro), y el brazo gira hacia la herramienta: **donde había rama, el
robot la atravesaba en unas 4 de cada 10** (el 42 % de 750 casos calculados con el camino completo del experto). La hoja que pasa volando cruzaba por el centro de la mesa, y podía pasar por la columna del robot o por la garra.

Ahora (`_plan_air`, en `environment_node.py`) la rama cuelga del otro lado del robot respecto de la herramienta, entre 20 y 32 cm sobre la mesa y a 23 cm o más del punto de agarre, y la hoja vuela más allá de la herramienta. Si la
rama no cabe, se vuelve a sortear el lugar de la herramienta, como con todo lo demás. `check_clearance.py` recorre el camino entero del experto, con el brazo, la garra abierta y la cámara como cápsulas:

- **2.000 escenas con rama (las 400 posiciones de evaluación, cinco semillas): ninguna se toca.** Lo más cerca, 0,5 cm la rama y 3,3 cm la hoja; las medianas, 17 cm.
- La cámara de la muñeca ve la rama en algún momento en el 92 % de los casos (antes, 97 %).

Lo que se ve desde afuera lo arma `showcase.sh`: los videos y las láminas de todas las escenas, herramientas y demostraciones.
