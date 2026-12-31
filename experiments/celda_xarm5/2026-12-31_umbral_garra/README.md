# ¿Con cuánta orden tiene que cerrar la garra? (2026-12-31)

**Decisión:** cierra cuando la orden llega al 50 % (`gripper_close_threshold: -0.005`) y reabre solo cuando baja del 10 % (`gripper_hysteresis: 0.004`). El usuario aprobó subir el
umbral del 10 % al 50 % con la condición de medir si era mejor. Lo es, pero no solo: con la histéresis de siempre la garra se reabría más.

## Cómo se midió

Todavía no hay un modelo de la tarea nueva. Se usaron las órdenes crudas de la única Diffusion Policy del proyecto que aprendió a cerrar la garra (`train_500_dataV7_fixed`, escala idéntica:
0 abierto, −0,01 cerrado) en 20 corridas en lazo cerrado de la simulación anterior, 7 con agarre logrado. Pasan por el binarizador del puente (`comparar_umbral.py`, `resultado.csv`).

| Cierra con | Reabre por debajo de | Cierres (logradas / todas) | Pasos cerrada con menos del 50 % | Pasos cerrada sin que hubiera una orden firme | Demora máxima al cerrar (logradas / todas) |
|---|---|---|---|---|---|
| **10 % (antes)** | 5 % | 20 / 33 | 3433 | 1513 | — |
| 30 % | 20 % | 32 / 44 | 276 | 1 | 1 / 8 pasos |
| 50 % | 30 % | 36 / 48 | 87 | 0 | 1 / 8 |
| **50 % (ahora)** | **10 %** | **19 / 30** | 618 | **0** | 1 / 8 |
| 50 % | 5 % | 19 / 30 | 1917 | 0 | 1 / 8 |
| 70 % | 50 % | 38 / 50 | 0 | 0 | 1 / 16 |

- Con el 10 %, la garra pasaba 1513 pasos (de 35 814) cerrada por una orden que nunca fue firme. En una corrida se cerró sola a 18 mm del objeto y así quedó.
- Subir solo el umbral la hacía reabrirse a mitad del agarre (36 cierres en las 7 logradas, contra 20). Reabriendo por debajo del 10 % son 19.
- En las corridas logradas cierra, como mucho, un paso después.

## Lo que hay que saber

- **`policy_node` satura la orden antes que el puente** (`gripper_binary_threshold`): los dos valores tienen que ser iguales. Se cambiaron en `xarm5_real_params.yaml` y en
  `deploy/jetson/config/jetson_policy_params.yaml`; lo comprueba `tests/test_cierre_garra_sintetico.py`. Falta llevarlos a la Jetson. La simulación anterior (`policy_params.yaml`) no cambió.
- Los modelos reales anteriores (v7, v8 y familia T) nunca cierran la garra: no les afecta.
- Es una política de otra tarea y otro robot. Con el primer modelo de la tarea nueva se repite la comparación en el evaluador (`--umbral-garra`).
