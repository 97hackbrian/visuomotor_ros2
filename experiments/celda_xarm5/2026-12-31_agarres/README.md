# Agarres de las cinco herramientas: forma de choque, profundidad, recolector rodado y sorteo de las demostraciones (2026-12-31)

Salió de revisar los tres fallos del experto en la evaluación del escritorio (197 de 200, `../2026-12-30_evaluador/`) y de una observación del usuario sobre el recolector.
**No se grabó ninguna demostración.** Todo se comprobó con el evaluador, que no guarda episodios.

**Resultado:** con todo corregido, el experto logra **200 de 200** en `evaluacion_sim_v2` (`../evaluaciones/experto_campo_v2/`): 40 de 40 con cada herramienta, 100 de 100 con la
mesa baja y 100 de 100 con la elevada, siempre con las hojas adelante y sin intentos inválidos. El recolector, con el punto corrido 16 mm (mundo `celda_rec_16.usda`), se mueve
0,8 mm como máximo antes de cerrar. El punto definitivo está por decidir (§7).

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
- **Dos salidas que sí funcionan.** Diez posiciones variadas de `evaluacion_sim_v2`, con la mesa baja y elevada:

  | Punto | Brida al punto | La garra baja abierta a | Sujeta | Empuje mediano / máximo |
  |---|---|---|---|---|
  | **el del usuario** | 0,162 m | **55 mm** (pasa entre el cuello y el gancho) | 10 de 10 | 0 / 0 mm |
  | **corrido 6 mm** | **0,174 m** | 89 mm | 10 de 10 | 0 / 1,5 mm |
  | corrido 6 mm | 0,170 m | 89 mm | 10 de 10 | 1,9 / 36 mm |
  | corrido 8 mm | 0,170 m | 89 mm | 10 de 10 | 0,5 / 36 mm |
  | corrido 10 mm | 0,170 m | 89 mm | 10 de 10 | 0 / 0,2 mm |
  | corrido 16 mm | 0,162 m | 89 mm | 10 de 10 (40 de 40 en la evaluación) | 0 / 0 mm |

  La primera respeta el punto exacto, pero obliga a que la garra viaje a medio abrir con todas las herramientas: en el robot real perdona menos error (9 mm a cada lado del cuello en vez de
  26). La segunda queda dentro de lo que cubren los dedos (29 mm). Elige el usuario.
- La comparación con la garra siempre vertical (antes de alinearla con la boca) está en `../evaluaciones/recolector_marca_usuario/` y `recolector_cuello_12mm/`.
