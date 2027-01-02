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
