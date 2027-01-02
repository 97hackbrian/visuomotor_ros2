# Primer modelo de las cinco herramientas: T7 con selector (2027-01-02)

**Orden del usuario (2027-01-02, 00:55):** entrenar con el dataset ya hecho, solo en la PC de escritorio, supervisado por la portátil, e iterar hasta tener un modelo funcional. El plan de las imágenes en gris va después
(`docs/plans/plan_grayscale_augmentation.md`).

## Qué se entrena

`train_sim_v1_T7_selector_vision`: el T7 (imagen y estado completo del robot, con la ayuda 3D tipo LEAP solo al entrenar) más un **selector**: cinco números, `observation.selector`, que dicen a qué herramienta ir.

- **Dónde entra:** en los 8 bloques de la visión (FiLM, sin sesgo y desde cero: vacío no cambia nada) y al final de la condición de la red de acciones. `--selector actions` lo deja solo en la red de acciones.
- **Vacío en el 10 % de las muestras,** para que también funcione sin pedir ninguna. Esas muestras no cuentan para la ayuda 3D.
- **Apagado, todo queda como estaba:** el modelo desplegado da exactamente los mismos números (`tests/test_state_conditioning_aux.py`).
- **Ayuda 3D solo de la herramienta pedida:** `tools/sim/celda_xarm5/tool_places.sh` dice dónde está cada una en cada demostración, y `build_geometry_targets.py --tool-places` deja fuera los puntos de las demás. 2000 demostraciones
  en 16 minutos (12 procesos en la RTX 4090); con el programa anterior eran unas 11 horas.

## Lo que se supo antes de entrenar

- **Dentro de la visión aprende a elegir; solo en las acciones, no** (red pequeña, mundo inventado con dos cuadros de color, escenas nuevas; `tests/test_tool_selector.py`): 100 % de aciertos en 600 pasos contra 55 %, que es
  azar, en 1000.
- **En movimiento, el brazo delata su destino.** Una red pequeña entrenada con demostraciones completas acertaba siempre a dónde iba la demostración sin mirar el selector: le bastaban los dos últimos estados. Solo con el brazo
  quieto al inicio hace falta que le digan cuál. Por eso la obediencia se mide aparte en los dos momentos (`evaluation.evaluate_choice`): `choice_own` y `choice_other` con el brazo quieto, `choice_change` en camino.
  Remedio preparado y apagado: `--decision_weight`, que repite más esos momentos.

## Cómo corre

PC de escritorio (RTX 4090, i9-13900K inestable), un solo entrenamiento, con `tools/train_with_monitor.sh` y `tools/train_watchdog.sh`, 1 hilo de OpenMP.

| Prueba de velocidad (pasos 300 a 700, 8 procesos de carga) | Pasos por segundo | GPU |
|---|---|---|
| A: solo los núcleos eficientes (`taskset -c 16-31`) | 13,3 | 3,8 GB, 97 % |
| B: todos los núcleos | 19,0 | 3,7 GB, 95 % |

Se eligió A, más lenta y más segura para ese procesador: 40 épocas, 284 880 pasos (7122 por época; 1802 demostraciones para entrenar y 198 para validar).

- **01:38, primer intento fallido:** «Too many open files», nueve veces, antes de guardar nada. Los procesos de carga comparten los lotes por archivos abiertos, y la sesión de tmux los limitaba a 1024. El límite sube ahora en
  `train_with_monitor.sh`. Lo que quedó de ese intento está aparte, en `visuomotor_core/outputs/_failed_train_sim_v1_T7_selector_vision_nofile_2027-01-02/`.
- **01:50, en marcha:** unos 12 pasos por segundo; fin estimado entre las 09:00 y las 09:30.
- El dataset oficial no se tocó: ningún archivo escrito después de las 21:35 del 2027-01-01 y todo de solo lectura. Las formas 3D van en su propia carpeta (`…_geom.zarr`, 18 GB).

## Evaluaciones durante el entrenamiento

Sobre 6000 ventanas de las 198 demostraciones de validación. «Obedece»: con el brazo quieto y las cinco en la mesa, cuántas veces va a la herramienta pedida, y cuántas a la otra si se le pide la otra con la misma imagen.

| Época | ADE / FDE, mm | done F1 | Obedece: la pedida | Obedece: la otra | Sin pedir nada | Gira en camino |
|---|---|---|---|---|---|---|
| Referencia: quedarse quieto | 21,0 / – | | | | | |
| Referencia: seguir a velocidad constante | 3,1 / 7,7 | | | | | |
| 1 | 4,7 / 8,0 | 0,776 | 80 % | 85 % | 49 % | 34 % |
| 2 | 3,5 / 5,9 | 0,950 | 89 % | 88 % | 50 % | 38 % |
| 4 | 2,5 / 4,2 | 0,982 | 92 % | 95 % | 50 % | 40 % |
| 6 | 2,1 / 3,5 | 0,990 | 94 % | 94 % | 54 % | |
| 8 | 1,8 / 3,1 | 0,990 | 94 % | 95 % | 53 % | |
| 10 | 1,7 / 2,9 | 0,989 | 95 % | 95 % | 52 % | 41 % |

## Prueba temprana en la celda, época 6 (03:00 a 03:20)

40 intentos con las cinco herramientas en la mesa (`evaluation_v11/quick_ids.txt`, 2 por celda), con el entrenamiento en pausa. Es una revisión de la cadena completa, no sirve para elegir la época.
Datos: `../evaluaciones/T7sel_e6_quick/`.

| | Éxitos | Fue a la pedida | La sujetó | Paró solo |
|---|---|---|---|---|
| `sprayer` | 8 de 8 | 8 | 8 | 8 |
| `fruit_picker` | 6 de 8 | 8 | 6 | 8 |
| `sickle` | 6 de 8 | 8 | 6 | 7 |
| `fruit_shears` | 4 de 8 | 8 | 4 | 5 |
| `pruning_shears` | 4 de 8 | 8 | 4 | 8 |
| **Total** | **28 de 40** | **40 de 40** | 28 | 36 |

- **Las fallas son de precisión, no de elección.** Cuando la toma, cierra a 8,4 mm del punto (mediana, en el plano) y con 4,2 mm de error de altura; cuando falla, a 20,6 y 10,3 mm.
- **No hay un sesgo que corregir:** el error medio de altura es de +0,9 mm con la mesa baja y de −0,8 con la elevada; lo que sobra es dispersión (7 a 9 mm). Es lo que debería bajar entrenando.
- Tres choques (C31), los tres con la tijera naranja y la mesa elevada: es la que menos altura perdona (1,5 mm).
- **Desde aquí, el cribado de cada época se hace al llegar a ella** (10, 20, 30 y 40), con el entrenamiento en pausa, para ver pronto si la precisión mejora. Son los mismos 80 intentos por época ya fijados en el plan.

## Cribado de la época 10 (04:12 a 05:00)

**58 de 80** con las cinco en la mesa; 79 de 80 fueron a la herramienta pedida, 70 pararon solas. Por herramienta, de 16: rociador 16, recolector 13, hoz 11, tijera naranja 10, tijera roja 8.
Datos: `../evaluaciones/T7sel_e10_screening/`.

- **En las mismas 40 escenas de la época 6: de 28 a 30.** Ninguna se perdió. Las métricas fuera de línea mejoraron mucho más (ADE de 2,1 a 1,7 mm) que los aciertos.
- **Con la mesa baja, 34 de 40; elevada, 24 de 40.** Al cerrar, la garra queda a 7,0 mm del punto en el plano y a 4,3 de altura (medianas).
- Tres tijeras rojas se tomaron por el otro mango (giro de 39 a 55 grados).

## Por qué falla: no sabe volver al camino

**Prueba** (`tools/sim/celda_xarm5/offset_probe.py`): 99 demostraciones que no usa para entrenar, vistas como si la cámara y el brazo estuvieran corridos 10 mm, moviendo cada píxel según su profundidad. Se mide qué parte del desvío
corrige en los 0,75 s siguientes (1 = todo).

| Desvío, época 10 | Faltan 60 mm | 30 | 15 | 5 | Por cerrar |
|---|---|---|---|---|---|
| A un costado | 0,22 | 0,13 | 0,06 | 0,02 | **0,01** |
| A lo largo de la herramienta | 0,28 | 0,33 | 0,37 | 0,17 | **0,05** |
| Más alto o más bajo | 0,26 | 0,31 | 0,37 | 0,37 | **0,08** |

- **De la época 6 a la 10 casi no cambió:** más épocas iguales no lo arreglan. Con 5 y 20 mm da lo mismo, y con la mesa baja o elevada también.
- **La causa está en los datos:** el experto nunca se sale del camino, así que ninguna demostración muestra cómo volver. Es la debilidad conocida de aprender solo de demostraciones perfectas.

## Remedio: la misma demostración, empezando corrida (`--recovery_p`)

Con el mismo dataset, sin grabar nada (`visuomotor_core/geometry/view_shift.py`, `tests/test_recovery.py`):

- En la mitad de las muestras de antes de cerrar, el brazo empieza corrido: hasta 15 mm a los lados, 10 a 15 en altura y 8 grados de giro junto a la herramienta; algo más lejos de ella.
- La imagen es la que vería la cámara desde ahí; la garra, que viaja con ella, no se mueve. Los puntos de la ayuda 3D se mueven igual.
- La respuesta correcta es volver al camino sin tirones, a 6 cm/s, y **cerrar recién cuando haya vuelto y esté quieto**.
- En parte de las demás muestras, la imagen se mueve y se devuelve: así las marcas de haberla movido no delatan que hay algo que corregir.
- Es la idea de SPARTN (CVPR 2023) para cámaras en la muñeca, con la profundidad en vez de un NeRF. Sigue siendo de extremo a extremo: en el robot no se agrega nada.

`train_sim_v1_T7_selector_vision_recovery` parte de los pesos de la época 12 de la primera corrida, que queda en pausa y completa como base de comparación.

### Resultado en la época 4 de esa corrida (06:54): 40 de 40

Las mismas 40 escenas, con las cinco herramientas en la mesa. Datos: `../evaluaciones/T7rec_e4_quick/`.

| Modelo | Aciertos | Plano, al cerrar | Altura | Giro |
|---|---|---|---|---|
| Base, época 6 | 28 | | | |
| Base, época 10 | 30 | 7,0 mm | 4,3 mm | 2,2° |
| **Con vuelta al camino, época 4** | **40** | **2,3 mm** | **1,6 mm** | **0,4°** |

(Medianas. 8 de 8 con cada herramienta; 20 de 20 con la mesa baja y 20 de 20 elevada; todas a la pedida y todas pararon solas.)

| Parte del desvío de 10 mm que corrige al cerrar | Base, época 10 | Época 2 | Época 4 |
|---|---|---|---|
| A un costado | 0,01 | 0,82 | 0,90 |
| A lo largo de la herramienta | 0,05 | 0,78 | 0,91 |
| Demasiado alto / demasiado bajo | 0,08 (juntos) | 0,23 (juntos) | 0,50 / 0,06 |

- **Lo que cuesta:** el error sobre el camino sube (ADE de 1,6 a 4,0 mm en la época 1) y vuelve a bajar: 3,2 en la 2 y 2,5 en la 4.
- **La altura es lo que menos corrige**, y demasiado bajo casi nada. En la celda no se nota: queda a 1,6 mm.

### Lo que ese 40 de 40 esconde: el recolector, mal inclinado

- **En 5 de 8 recolectores la garra llega de 6 a 23 grados más inclinada que el experto.** Los dedos toman el cuello donde marcó el usuario y queda sujeto, pero la cámara no mira dentro de la boca, que es la regla del usuario.
- **Se descubrió por la distancia de la brida** (16 a 63 mm del lugar del experto): es justo la que da girar 162 mm de dedos ese ángulo. Las imágenes finales, al lado de las del experto, lo confirman.
- **Pasa igual en las épocas 6 y 10 de la base.** El criterio de éxito (sujeta y para sola) no lo mide: `error_inclinacion_deg_al_cerrar` se informa aparte desde ahora.
- **Causa:** la inclinación correcta depende de cómo quedó rodado el recolector, que hay que verlo, y los ejemplos corridos no incluían inclinación.

**Siguiente corrida, `train_sim_v1_T7_selector_vision_recovery_tilt`:** parte de la época 6 de la anterior, 12 épocas, y agrega a la mitad de los ejemplos corridos hasta 10 grados de inclinación de más o de menos
(`--recovery_set tilt_deg=10 nearer_m=0.015`), en el plano vertical del brazo y con el punto entre los dedos en su lugar. Para esas imágenes, los píxeles se mueven con más cuidado (`shift_view_careful`): con el método simple, las
barras del recolector se rompían.

### Lo que pasó con la inclinación (07:36 a 09:40)

| Parte de la inclinación de más que corrige en 0,75 s | 60 mm | 30 | 15 | 5 | Por cerrar |
|---|---|---|---|---|---|
| Con vuelta al camino, época 6 (sin inclinación en los ejemplos) | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 |
| `…_tilt`, época 4: tijeras y hoz | 0,93 | 0,92 | 0,88 | 0,81 | 0,59 |
| `…_tilt`, época 4: **recolector** | 0,11 | 0,03 | 0,02 | 0,01 | 0,00 |
| `…_seen`, época 2: recolector | 0,53 | 0,31 | 0,17 | 0,12 | 0,05 |
| `…_seen`, época 4: recolector | 0,58 | 0,38 | 0,40 | 0,27 | 0,12 |

- **Con cuatro herramientas se aprende enseguida y con el recolector no**, porque en esas la inclinación correcta es siempre la misma (0 o 70,6 grados) y basta con los estados. En el recolector va de −29 a +29 según cómo quedó
  rodado: hay que verlo.
- **La visión ya lo veía** (`what_the_vision_knows.py`): un regresor pequeño sobre sus 64 números acierta la inclinación que falta con 1,3 a 2,8 grados de error en demostraciones que no usó; con los estados solos, 3,6 a 4,1.
  No faltaba ver: faltaban ejemplos para que la red de acciones lo usara. Eran el 4 % del total.
- **`…_seen`** (desde la época 4 de `…_tilt`) da muchos más ejemplos inclinados a las herramientas cuya inclinación cambia entre demostraciones; las encuentra sola (`seen_p`, `seen_tilt_p`, `seen_tilt_deg`).
- **En la celda, época 4: 16 de 16 recolectores** (`../evaluaciones/T7seen_e4_picker/`). Error de inclinación, mediana: 1,8 grados (6,8 en la época 10 de la base). Con 8 o menos: 13 de 16 (antes, 9).

**Lo que queda:** el 126 llega con 54 grados de error y el 4 con 20. En las demostraciones, los recolectores muy rodados piden casi siempre +26 (90 de 103) y rara vez −26 (13): el modelo apuesta por lo común.

**Siguiente, `…_recovery_balanced`** (desde la época 6 de `…_seen`, 10 épocas):

1. `--balance_arrivals`: dentro de cada herramienta, cada inclinación de llegada cuenta lo mismo, tenga las demostraciones que tenga. En las otras cuatro no cambia nada.
2. `seen_tilt_far_deg=30`: lejos de la herramienta, hasta 30 grados de error, para poder volver de la inclinación equivocada.
3. `before_m=0.003 before_deg=1.5`: en los ejemplos corridos, la imagen y el estado anteriores vienen de otro lugar. En una demostración la velocidad dice exactamente cuánto falta, y es más fácil de leer que la imagen; así deja de
   servir de atajo.

### Resultado de `…_recovery_balanced` en su época 4 (11:10): 16 de 16, y todos bien inclinados

Los mismos 16 recolectores, mismas escenas. Datos: `../evaluaciones/T7bal_e4_picker/`.

| | Base, época 10 | `…_seen`, época 4 | `…_balanced`, época 4 |
|---|---|---|---|
| Sujetos y con parada propia | 13 | 16 | **16** |
| Error de inclinación: mediana / percentil 90 | 6,8° / 19,9° | 1,8° / 19,8° | **1,6° / 7,0°** |
| Con 8 grados o menos | 9 | 13 | **15** (el otro, 8,6) |
| El peor | 50,5° | 53,6° | **8,6°** |

- El 126, que pedía inclinarse al lado contrario, pasó de 53,6 a 6,3 grados; el 4, de 19,8 a 8,6. Vistas una por una, en las 16 imágenes la cámara queda como en el experto.
- Parte de la inclinación de más que corrige con el recolector: 0,78 a 30 mm y 0,37 al cerrar (0,38 y 0,12 en `…_seen`).
- **La altura no cambia en ninguna corrida** (0,35 a 0,55 lejos y 0,09 si está demasiado baja al cerrar). En parte es natural: estar más bajo en plena bajada es ir adelantado, no estar mal. En la celda queda a 1,4 mm (mediana).

