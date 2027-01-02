# Evaluación simulada de las políticas en la celda con las cinco herramientas (diseño fijado antes de ver resultados)

> **Estado (2026-12-30):** escrito antes de grabar demostraciones y de entrenar. Ningún modelo de la tarea nueva existe todavía. El evaluador
> (`tools/sim/celda_xarm5/evaluar_politica.py`) está comprobado con el experto y con una política quieta (resultado en
> `experiments/celda_xarm5/2026-12-30_evaluador/README.md`).
>
> **Pre-registro:** los criterios de éxito, las posiciones, las comparaciones y las reglas de exclusión no cambian después de ver un resultado
> sin anotar el cambio y su motivo en el §9. Se reusa lo que ya se fijó para el robot real (`plan_evaluacion_robot_real.md`): pares por
> colocación, Wilson, McNemar exacto con Holm.

## 1. Preguntas

| Pregunta | Comparación | Qué mide |
|---|---|---|
| S1. ¿La política aprendió la tarea? | tasa de éxito de cada modelo, con su IC | aproximarse, cerrar en el punto de sujeción y terminar sola |
| S2. ¿Qué época se despliega? | épocas candidatas de una misma corrida, pareadas | la época se elige con este evaluador, no con la pérdida (plan restante, C) |
| S3. ¿Depende de la herramienta, del ambiente o de la altura de la mesa? | tasas por celda del diseño (§2) | dónde falla |
| S5. Con las cinco herramientas en la mesa, ¿va a la que se le pide? (usuario, 2027-01-01) | fracción que va a la pedida, con su IC, y la misma escena pidiendo la otra | si obedece al selector |
| S6. ¿Cuánto estorban las otras cuatro? | las mismas 200 escenas con las cinco y con solo la pedida, por pares | si la tarea se complica, aparte de elegir |
| S7. ¿Conviene el selector también dentro de la visión? | selector en la visión y en las acciones, contra solo en las acciones | la arquitectura del artículo |
| S4. ¿Ayuda el experto de campo frente al PID clásico (estudio secundario)? | modelo entrenado con cada experto, mismas posiciones | eje 1 del paper |

## 2. Posiciones (fijadas antes de tener modelos)

- **Celdas del diseño:** 5 herramientas × 2 escenas (`real_table`, `outdoor`) × 2 alturas de la mesa (baja y elevada +0,104 m) = 20 celdas.
- **Dos evaluaciones, 10 posiciones por celda: 200 intentos cada una por modelo** (usuario, 2027-01-01). `all_tools.json`: las cinco herramientas en la mesa, y el robot tiene que ir a la que se le pide.
  `one_tool.json`: las mismas escenas con solo la pedida. Están en `experiments/celda_xarm5/evaluation_v11/` (sha256 `8cece0f0d9e0da59…` y `f9cda77b81c65816…`). Se sortean una vez, con
  `plan_catalogs.sh evaluation`, y todas las evaluaciones usan esos archivos (los anteriores quedan como registro: §9).
- **Con las cinco en la mesa son 100 escenas, y cada una se usa dos veces:** hay dos herramientas al alcance, y se pide una en el intento 2k y la otra en el 2k+1. Ir a la más cercana acertaría el 42 %.
- **El recolector, rodado y boca arriba:** aparece por partes iguales en las cuatro posiciones naturales de descanso que el robot puede tomar con la cámara alineada a la boca, como
  en las demostraciones (pedido del usuario, 2026-12-31).
- **Distintas de las de entrenamiento:** las demostraciones usan las semillas de ambiente 10000 a 15349, y la evaluación, 730000 en adelante (`tests/test_catalog_plan.py` comprueba que ninguna se repita). Misma zona de la mesa (`grabacion_params.yaml`, `zona`) y mismas
  restricciones por herramienta (`x_min_m`, `giro_robot_deg` del rociador): se evalúa dentro de la distribución de entrenamiento, con escenas que la política nunca vio.
- Solo entran posiciones alcanzables para el puente (`Bridge.reachable`) sin que el brazo quede a menos de 15 mm de sí mismo, y con la herramienta entera sobre la mesa, a 1 cm o más del borde. Igual que en el grabador.
  Por eso **no hay herramientas con las hojas hacia el robot**: la muñeca no puede girar hasta ahí con el acople puesto (§9, 2027-01-01).
- **Inicio:** HOME3 exacto (en el robot real cada intento parte de HOME3). Las demostraciones parten de HOME3 con ruido de 8 mm y 0,02 rad.
- **Ruido de la difusión:** semilla 0 + id del intento, la misma para todos los modelos.

## 3. Ejecución (igual que en la Jetson)

- Imagen 256 × 256 (`cv2.INTER_AREA` desde 640 × 480) y estado de 8 D con las convenciones de `build_sim_dataset.py`.
- `deploy/jetson/config/jetson_policy_params.yaml`: 5 pasos DDIM, `n_action_steps` 3, ensemble temporal con k = 0 y auto-stop 0,60 × 5.
  El auto-stop congela el brazo y el gripper.
- Puente: los límites de `xarm5_bridge` (`simulated_bridge.py`), 0,10 m/s y 0,67 rad/s como las demostraciones (usuario, 2027-01-01; antes 0,15 y 1,0); binarizador del gripper con el
  umbral y la histéresis de `xarm5_real_params.yaml`.
- Máximo 45 s simulados por intento (el experto tarda unos 13 s en total).
- **Sin retardos:** el mundo espera a la política, y también a la imagen del instante exacto (el render la entrega 50 o 100 ms después, según el equipo). La última evaluación antes del robot real va aparte, con `--jetson-delays` (usuario, 2027-01-01; plan restante, C2), y no entra en las comparaciones entre
  modelos.

## 4. Éxito (criterio único)

Un intento es un **éxito** si cumple las tres condiciones:

1. **Sujeta:** después de terminar, el brazo sube 4 cm con el gripper como lo dejó la política, y la herramienta sube al menos 3 cm con él (la
   misma prueba con la que el grabador acepta una demostración).
2. **Paró sola:** el done llegó a 0,60 en 5 inferencias seguidas antes de los 30 s.
3. **Sin error de la caja de control:** ni choque (C31), ni cerca cartesiana (C35), ni límites de las juntas (C23, C24).

No hace falta medir con una regla dónde cerró: si la herramienta sube con la garra, la tomó. El error de cierre se informa como métrica
secundaria.

## 5. Métricas secundarias (en `intentos.csv`)

- Al primer cierre: error de la brida frente a la pose de cierre del experto en xy y z (mm), en inclinación y en giro (grados; el giro, módulo
  180°, porque la garra es simétrica).
- Con las cinco en la mesa: a cuál fue (`went_to`: la que quedó entre los dedos, o la más cercana a menos de 8 cm), si era la pedida (`right_tool`) y cuánto movió las otras (`others_moved_mm`). Para el éxito no
  cambia nada: si toma otra, la pedida no sube con la garra.
- Hojas adelante al cerrar (arriba en la imagen de la muñeca, como en las demostraciones: regla del usuario). Se informa aparte del éxito: tomarla al revés también la sujeta.
- Tiempo al cierre y al término; done máximo; cuánto empujó la herramienta antes de cerrar (mm); apertura final; altura que subió.
- Motivo del fallo, en este orden: error de la caja, no cerró, no quedó sujeta, no paró sola.
- Imagen final de la muñeca, en `imagenes/<id>.jpg`.

## 6. Intentos inválidos

Un intento es **inválido** si, antes de que la política actúe, la herramienta quedó a más de 15 mm de donde se pidió o inclinada más de 12° (se cayó, rodó o se volcó; los
mismos límites que en el grabador). No se repite, porque la posición es fija. Se informa cuántos hubo y en qué celdas. Como no depende de la política, es
el mismo para todos los modelos y se excluye de todos los pares.

## 7. Análisis

- **Por modelo:** k/n con IC de Wilson al 95 %. Con n = 200, la semiamplitud es ±0,07 para un éxito del 50 % y ±0,03 para uno del 95 %. Por
  herramienta (n = 40) es ±0,15 y ±0,08. Por celda (n = 10) solo se informa, sin comparar: ±0,26.
- **Comparaciones entre modelos o épocas:** McNemar exacto sobre los 200 pares (misma posición y semilla). Con varias comparaciones, corrección de
  Holm. Detecta diferencias de unos 10–12 puntos. Las menores se informan con su IC, sin ordenar los modelos por ellas.
- **Elección de época (S2):** se evalúan las épocas candidatas con las 200 posiciones y se elige la de más éxitos. Si dos difieren en menos de
  lo que detecta McNemar (p ≥ 0,05), se queda la más temprana. Al informar el éxito de la época elegida, se aclara que fue elegida con estas
  posiciones. Para un número sin sesgo, la época elegida se evalúa además con un segundo juego de 200 posiciones (`evaluation_v11_b`,
  semilla 740000), preparado ahora y sin mirar hasta entonces.
- **Sensibilidad:** logística con efectos de herramienta, ambiente y altura, y sus interacciones con el modelo si hay dos modelos.

## 8. Comprobación del evaluador (antes de usarlo con un modelo)

- **Experto como «política perfecta»:** se espera ~100 %. Un fallo del experto marca un problema del evaluador o de la posición, no de la
  política.
- **Política quieta:** 0 %. Comprueba el canal del servidor y que no se cuente un éxito sin hacer nada.

## 9. Cambios después del registro

- **2026-12-30, tras la comprobación con el experto (antes de evaluar ningún modelo):** el experto logró 197/200. Los tres fallos son
  de la física o de la posición, no del evaluador:
  - ids 25 y 28 (`tijera_poda|exterior|baja`): cerró en el punto (0,01 mm) y la tijera resbaló en la prueba de subida (0 mm);
  - id 130 (`rociador|mesa_real|elevada`): error 31 de la caja (colisión) a los 4,1 s, durante la aproximación.

  Decisión: las 200 posiciones quedan como están (no se quita ninguna), y cada informe de un modelo da también el techo del experto,
  197/200, y el resultado sobre las 197 posiciones que el experto resuelve.

- **2026-12-31, antes de grabar y de evaluar ningún modelo** (`experiments/celda_xarm5/2026-12-31_agarres/`). Los tres fallos tenían causa, y se corrigió:
  - la forma de choque de las herramientas estaba inflada (la garra se detenía 2 a 11 mm antes de tocar los mangos), y por eso resbalaba la tijera roja;
  - el experto toma con el centro de los dedos y no con la punta, y frena con el codo plegado (el error 31 del id 130 era eso, no un choque);
  - el recolector aparece rodado al azar, boca arriba, y la cámara termina siempre en el mismo ángulo respecto de él (pedido del usuario);
  - se agregó la medida «hojas adelante al cerrar» (§5).

  - la herramienta tiene que caber entera en la mesa: en 41 de las 200 posiciones de la v1 colgaba del borde, y la hoz podía volcarse sin que se notara.

  Por eso las posiciones pasan a `evaluacion_sim_v2` y `evaluacion_sim_v2_b`: misma semilla y mismos ambientes, pero cambian de lugar 62 y 67 de 200, y se suma la posición de
  descanso del recolector. Todo lo demás del diseño queda igual. En ellas el experto logra 200 de 200 (`evaluaciones/experto_campo_v2/`): ese es el techo de cada informe.

- **2026-12-31, 05:00, también antes de grabar y de evaluar ningún modelo.** Cambió el recolector: el usuario eligió tomarlo en su punto exacto con la garra abierta del todo desde el inicio, y
  su modelo se rehízo (`refinado_v3`), con cinco posiciones de descanso boca arriba en vez de tres. Las posiciones vigentes son `evaluacion_sim_v4` y `evaluacion_sim_v4_b`: misma semilla y mismos
  ambientes; solo cambian 38 y 36 de las 40 del recolector. **Techo del experto: 200 de 200** (`experto_campo_v3`: 160 de 160 con las otras cuatro herramientas, cuyas posiciones y modelos no
  cambiaron; `experto_recolector_v4`: 40 de 40). La v3 usó el modelo viejo del recolector (39 de 40).
  **El escritorio repitió las 200 de `evaluacion_sim_v4` con el mismo mundo: 200 de 200.** Los ids 25, 28 y 130, que fallaban en la v1, ya no fallan.

- **2026-12-31, 11:50, también antes de grabar y de evaluar ningún modelo.** Cambia cómo se toma el recolector: el brazo llega, se queda quieto y recién entonces cierra (pedido del usuario al ver
  el video; antes bajaba los últimos 14 mm mientras cerraba). La garra lo toma girada 6° del frente de la boca, con el mismo punto
  (`experiments/celda_xarm5/2026-12-31_agarres/README.md`, §8). Cambian las posiciones de descanso posibles, así que **las v4 y v4_b dejan de valer** antes de haberse usado con un modelo.
  Además el escritorio está rehaciendo las partes flojas de la tijera de fruta y del rociador. Las definitivas, `evaluacion_sim_v5` y `evaluacion_sim_v5_b` (mismas semillas), se sortean una
  sola vez, con esos dos modelos adentro.
  - Medida nueva por intento: cuánto se mueve el brazo desde que ordena cerrar (`brazo_al_cerrar_mm`).
  - Comprobación intermedia con el experto: 200 de 200 (`evaluaciones/experto_cierre_quieto/`), brazo quieto a 0,25 mm o menos. Se repite con las definitivas.

- **2026-12-31, 13:35, también antes de grabar, de evaluar ningún modelo y de sortear la v5.** La hoz y las dos tijeras aparecen por sus dos caras, mitad y mitad (usuario): en la evaluación, 20 de
  las 40 posiciones de cada una por cara, anotada en `posiciones.json` como `apoyo`. El experto toma igual de bien por las dos: hoz, 21 de 21 y 17 de 17; tijera de poda, 19 de 19 y 21 de 21
  (`experiments/celda_xarm5/2026-12-31_agarres/README.md`, §10).

- **2026-12-31, 15:15, también antes de grabar, de evaluar ningún modelo y de sortear la v5.** La tijera de fruta se toma por los dos mangos y se cierra con su bisagra al cerrar la garra (decisión del
  usuario); la de poda sigue por un solo mango. Medida nueva por intento: cuántos grados se cerró (`bisagra_deg`). La sujeción se juzga igual que en las demás.
- **2026-12-31, 15:45: posiciones definitivas sorteadas,** `evaluacion_sim_v5` y `evaluacion_sim_v5_b` (el segundo juego, sin mirar), con el mundo `a449cfac7c7ef328`. Por herramienta, 40: 20 por cara en la
  hoz y las dos tijeras, y 8 por posición de descanso en el recolector. Desde hoy el evaluador se niega a seguir una carpeta que empezó con otro mundo u otras posiciones: un «200 de 200» salió de
  una corrida vieja con el mismo nombre, y se descartó.
- **2026-12-31, 15:30: las definitivas pasan a ser `evaluacion_sim_v6` y `evaluacion_sim_v6_b`** (mismas semillas), con el mundo `05a29239f9eda66e`. El usuario eligió tomar la tijera de fruta 5 mm más
  abajo, y dos posiciones de la v5 (ids 51 y 57) quedaban en el borde del alcance del brazo. La v6_b es igual a la v5_b. Ningún modelo se evaluó con la v5.
  **Techo del experto en la v6: 200 de 200** (`evaluaciones/experto_mundo_final/`): 40 de 40 con cada herramienta, por todas sus caras y posiciones de descanso; el brazo se mueve 0,32 mm como máximo al
  cerrar.
- **2026-12-31, 18:40: las definitivas pasan a ser `evaluacion_sim_v8` y `evaluacion_sim_v8_b`** (mismas semillas), con la forma definitiva de las herramientas. A pedido del usuario se rehicieron las herramientas
  pieza por pieza, con materiales que brillan (`experiments/escaneo_3d/2026-12-31_parts_and_materials/`). Cambió la forma de choque de la tijera de poda y del recolector; la física de las otras tres es
  idéntica. El recolector, siempre boca arriba, descansa ahora en 4 giros (−23°, −12°, 8° y 31°) y no en 5: de 9 a 12 posiciones de evaluación en cada uno. Las de las otras herramientas son las mismas de la v7. Ningún modelo se evaluó con la v6.
  - **La v7 se descartó el mismo día, sin usarse:** el recolector rehecho había perdido la marca que lo alinea con su boca, y salía en sus diez posiciones de descanso, también boca abajo. Lo mostró el
    experto: tomaba bien, pero en un giro de 31° la garra llegaba derecha y no alineada, y 3 de 40 no quedaban sujetas. Ahora armar el mundo falla si esa marca falta, y `compare_worlds.py` muestra
    qué cambió de una versión a otra.
- **2026-12-31, 21:25: las definitivas pasan a ser `evaluacion_sim_v9` y `evaluacion_sim_v9_b`**, con el mundo `e8b689c75da355ab`. **La v8 se descartó sin usarse con ningún modelo y no está en git.** El usuario pidió
  que todo lo que varía se elija en porcentajes exactos (`tools/sim/celda_xarm5/demo_recipe.yaml`), y la evaluación usa la misma receta que las demostraciones, con un cambio: la mitad con la mesa elevada,
  para que cada celda del diseño tenga sus 10 intentos.
  - Cada juego de 200 tiene por ArUco 120 libres, 60 tapados a medias y 20 del todo, y en las 100 de afuera 30 a pleno sol, 15 con nubes que pasan, 25 con sombra de hojas, 15 con sol bajo y 15 nublados.
    Cada intento lo lleva anotado (`plan`), así que el resultado se puede abrir por condición. **Esos cortes son exploratorios:** el criterio único y el análisis registrado (§3 a §6) no cambian.
  - Semillas: lugares, 20261230 y 20261231; ambientes, desde 700000 y desde 800000. Las demostraciones usan de 10000 a 14999.
  - Los nombres quedan en inglés (pedido del usuario): `pruning_shears`, `fruit_shears`, `fruit_picker`, `sprayer`, `sickle`; `real_table` y `outdoor`; `low` y `raised`.
  - Las hojas y los papeles del ambiente ya no atraviesan las herramientas, la correa de la tijera de fruta ya no traspasa la mesa, y la exposición automática de la cámara ahora sí actúa en el evaluador
    (`experiments/celda_xarm5/2026-12-31_agarres/README.md`, §14). Nada de eso cambia las posiciones: el sorteo repetido con el mundo final da las mismas 400.
  - El evaluador anota además la huella del mundo con sus herramientas y texturas (`mundo_completo_sha256`): el archivo del mundo solo las nombra.
  - **Techo del experto en la v9: 200 de 200** (`evaluaciones/experto_mundo_v9/`).
- **2027-01-01, 00:10: techo del experto en los dos juegos definitivos, 200 de 200 en cada uno**, 40 de 40 por herramienta. La PC de escritorio repitió la v9 (`evaluaciones/experto_v9_escritorio/`) y corrió la v9_b
  por primera vez (`evaluaciones/experto_v9_b_escritorio/`). La v9_b se usó solo con el experto: ningún modelo la ha visto, y sigue reservada para la época elegida (§7).
  - La v9 sale igual en los dos equipos, en los 46 datos de los 200 intentos. Vale para el movimiento, porque el experto no mira la imagen. Una política sí la mira, y la imagen puede cambiar con la GPU: mientras
    no se comparen, los modelos que se comparan entre sí se evalúan en el mismo equipo.
  - `mundo_completo_sha256` de estas corridas contaba toda la carpeta y difiere entre equipos. La corregida cuenta solo lo que el mundo usa, y es `02151530ac3e62ed` en los dos.
- **2027-01-01, 01:15: mundo `8249b3edda45dc19`, con las mismas posiciones.** La misma semilla no daba la misma escena en otro equipo: hojas en otro lugar, la cámara con el temblor de la escena anterior y motas
  atadas al reloj del simulador (`experiments/celda_xarm5/2026-12-31_agarres/README.md`, §15). El sorteo repetido con el mundo nuevo da las mismas 400 posiciones, así que **la v9 y la v9_b siguen siendo las
  definitivas.** Techo del experto en la v9: 200 de 200 (`evaluaciones/expert_v9_laptop/`), con los mismos números que antes. Ningún modelo se había evaluado.
  - Cada intento anota `scene_sha`. Antes de comparar dos modelos evaluados en equipos distintos, los 200 códigos tienen que coincidir. En la v9 coinciden: portátil y escritorio, `1360b0319145f2a0`.
- **2027-01-01, 01:30, también antes de grabar y de evaluar ningún modelo: las demostraciones van a 0,10 m/s y 0,67 rad/s** (antes 0,15 y 1,0), por decisión del usuario: una velocidad prudente para la Jetson
  (`experiments/celda_xarm5/2027-01-01_speed/`). El puente de la evaluación lleva los mismos límites, y el tiempo máximo por intento pasa de 30 a 45 s. Las posiciones no cambian.
- **2027-01-01, 03:00: mundo definitivo `1a32900be225b683`** (huella completa `9982e7c9967f27eb`), con las mismas 400 posiciones. El robot atravesaba la rama y la hoja que vuela, que solo se ven
  (`experiments/celda_xarm5/2026-12-31_agarres/README.md`, §17). Techo del experto en la v9, a 0,10 m/s: 200 de 200 (`evaluaciones/expert_v9_final_laptop/`). Ningún modelo se había evaluado.
- **2027-01-01, 05:00, antes de grabar y de evaluar ningún modelo: las definitivas pasan a ser `evaluacion_sim_v10` y `evaluacion_sim_v10_b`** (sha256 `5da36ae64625add1…` y `5d039990ab970fbe…`), por pedido del
  usuario: el brazo no puede quedar a menos de 15 mm de sí mismo, contando el acople de la cámara (`experiments/celda_xarm5/2027-01-01_self_collision/`). Mismas semillas, receta y celdas: 305 de las 400 posiciones
  son idénticas a las de la v9 y la v9_b; las otras 95 pedían un giro de la muñeca que ya no se permite y se sortearon otra vez (solo cambian el lugar y el giro). Las de la v9 quedan como registro.
  - Techo del experto, con el mundo `f6d6004e6f6f71ee`: 200 de 200 en la v10 (portátil, `evaluaciones/expert_v10_laptop/`) y 200 de 200 en la v10_b (escritorio, `evaluaciones/expert_v10_b_desktop/`). Lo más cerca del brazo consigo
    mismo: 17,5 y 19,4 mm. El resumen de los 200 `scene_sha` de la v10_b salió en el escritorio como se había calculado en la portátil, `1b8a2213bb31bc3b` (el de la v10, `2a832fe4e11ffe24`).
- **2027-01-01, 17:00, antes de grabar y de evaluar ningún modelo: las definitivas pasan a ser `evaluation_v11` y `evaluation_v11_b`**, por pedido del usuario: habrá un solo modelo con selector, y el artículo lleva dos evaluaciones, con las
  cinco herramientas en la mesa (`all_tools.json`) y con solo la pedida (`one_tool.json`), de 200 intentos cada una y con las mismas escenas. Cambia la receta, igual que en las demostraciones: la mesa real va limpia, sin papeles ni
  trapos. Celdas, criterio de éxito y reglas de exclusión, los mismos; se suman las preguntas S5 a S7 y las medidas `went_to`, `right_tool` y `others_moved_mm`. Ningún modelo nuevo se había evaluado con la v10 (solo el T7, como
  prueba de realismo, en otras posiciones).
  - Semillas de ambiente: 730000 a 730099 y 740000 a 740099, sin usar antes.
  - **Techo del experto en la v11: 200 de 200 con las cinco** (portátil, `evaluaciones/expert_v11_all_tools_laptop/`), siempre a la pedida y sin mover las otras, **y 200 de 200 con una sola** (escritorio). Mundo
    `ba55d4d12d53119e`, huella completa `6932f1be2e719dc4`: admite varias herramientas en la mesa, y las escenas de una sola salen idénticas a las de antes.
- **2027-01-02, 02:15, con el primer modelo entrenándose y antes de evaluar ninguno en la celda: cómo se elige su época.** Evaluar cada época con las 200 posiciones tardaría demasiado en la PC de escritorio (35 s por intento y
  simulador). Se agrega un cribado, fijado antes de ver resultados:
  1. **Cribado:** épocas 10, 20, 30 y 40, con 80 de las 200 posiciones de `all_tools.json` (`evaluation_v11/screening_ids.txt`): una escena de cada pareja de herramientas en cada ambiente y altura, pedida para las dos. Son 4 por celda.
     Una época con fallas claras en las métricas de validación (ADE, `done` u obediencia al selector) se cambia por la evaluada más cercana, y se anota.
  2. **Elección:** la de más éxitos. Si otra más temprana no difiere de ella (McNemar exacto sobre los 80 pares, p ≥ 0,05), se queda la más temprana, como en §7.
  3. **Número del modelo:** la época elegida completa las 200 de `all_tools.json` y las 200 de `one_tool.json`. Se informa que 80 de ellas sirvieron para elegirla.
  4. **Número sin sesgo, para el artículo:** el segundo juego, `evaluation_v11_b`, una sola vez y solo con la época elegida.
- **2027-01-02, 08:10, antes de ver más resultados: el modelo se está corrigiendo con lo que enseñan estas pruebas, y queda escrito qué se ha mirado.** Registro: `experiments/celda_xarm5/2027-01-02_training/README.md`.
  - El cribado de la época 10 (58 de 80) mostró que la política no sabe volver al camino. Las corridas siguientes (`…_recovery`, `…_recovery_tilt`, `…_recovery_seen`) parten una de otra y se decidieron mirando las 80 escenas del
    cribado, sobre todo las 40 de `quick_ids.txt`. **Para esos modelos, esas 80 escenas son de desarrollo:** su resultado ahí se informa como tal.
  - Las otras 120 escenas de `all_tools.json`, las 200 de `one_tool.json` y las 400 de `evaluation_v11_b` no se han mirado con ningún modelo.
  - **Elección:** el último modelo de la cadena, en su última época, pasa por las 80. Se cambia por otro anterior solo si aquel es mejor (McNemar exacto, p < 0,05). El elegido completa las 200 y las 200; el resultado de las 120 nuevas
    se informa también por separado.
  - **Número del artículo:** `evaluation_v11_b`, una sola vez, con el elegido. Base de comparación, por pares y en las mismas escenas: la primera corrida, sin vuelta al camino (`train_sim_v1_T7_selector_vision`).
  - **Medida secundaria nueva:** la inclinación de la garra al cerrar (`error_inclinacion_deg_al_cerrar`), por herramienta. El criterio de éxito no la ve, y el usuario pide que la cámara quede siempre en el mismo ángulo con el recolector.
    Se informa la parte de intentos con 8 grados de error o menos, que es lo que el experto mismo se permite. El criterio de éxito no cambia.
