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
