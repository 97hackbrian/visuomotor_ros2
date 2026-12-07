# Ensayos de la política en el xArm5 real

Modelos en la sesión: `T1_e35`, `T3_e35`. 5 pasos DDIM + CUDA Graph, puente a 5 cm/s.
Referencia de la vista final: últimos frames de 76 demos de `demonstrations_real_v7_xarm5_v2.zarr`.

**Aviso:** la referencia de la vista final sale de ese mismo dataset para todos los modelos; no es un criterio estricto para los modelos entrenados con otros datos.

* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), todos los modelos: 7/8 = 88 %** (IC Wilson 95 %: 53–98 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), todos los modelos: 3/8 = 38 %** (IC 95 %: 14–69 %).
* **Juicio manual (criterio de referencia; revisa `final.png`), todos los modelos: 8/8 = 100 %** (IC 95 %: 68–100 %).
* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), modelo T1_e35: 3/4 = 75 %** (IC Wilson 95 %: 30–95 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), modelo T1_e35: 2/4 = 50 %** (IC 95 %: 15–85 %).
* **Juicio manual (criterio de referencia; revisa `final.png`), modelo T1_e35: 4/4 = 100 %** (IC 95 %: 51–100 %).
* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), modelo T3_e35: 4/4 = 100 %** (IC Wilson 95 %: 51–100 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), modelo T3_e35: 1/4 = 25 %** (IC 95 %: 5–70 %).
* **Juicio manual (criterio de referencia; revisa `final.png`), modelo T3_e35: 4/4 = 100 %** (IC 95 %: 51–100 %).
* La altura frente a las demos del mismo lugar es solo informativa: en las demos la altura de parada sobre un mismo lugar varía ±7 cm.
* «Sobre la herramienta» puede dar falsos negativos (si una franja oscura del borde de la vista final es la mayor componente oscura) y «como en las demos» es más estricta que el criterio de éxito; cuando hay juicio manual, ese es el resultado.
* Parada automática: 8/8; tiempo hasta la parada: mediana 16.5 s (demos: 15.3 s de grabación).

| Intento | Modelo | Posición | Sobre la herramienta | Como en las demos | Usuario | Parada (s) | Altura final / rango de las demos vecinas (m) | Vista final (z u, z v; escala) | Final TCP (m) |
|---|---|---|---|---|---|---|---|---|---|
| trial_001 | T3_e35 | mesa c5 0 (centro) | sí | sí | sí | 15.7 | 0.4256 / [0.188, 0.29] | [2.11, -0.16]; 0.96 | [0.5067, -0.0558, 0.4256] |
| trial_002 | T3_e35 | en la mano, en alto | sí | no | sí | 23.2 | 0.5615 / [0.21, 0.442] | [5.49, 1.04]; 2.18 | [0.465, -0.0485, 0.5615] |
| trial_003 | T3_e35 | en la mano, arriba a la izquierda | sí | no | sí | 13.3 | 0.6815 / [0.158, 0.49] | [-7.42, -0.18]; 1.41 | [0.3301, -0.0305, 0.6815] |
| trial_004 | T3_e35 | en la mano, llevada hasta la cámara | sí | no | sí | 4.1 | 0.6925 / [0.158, 0.404] | [4.82, 1.63]; 2.82 | [0.2293, -0.0196, 0.6925] |
| trial_005 | T1_e35 | mesa, izquierda lejos | no | sí | sí | 25.5 | 0.463 / [0.24, 0.345] | [-1.15, 1.36]; 0.82 | [0.5566, 0.2216, 0.463] |
| trial_006 | T1_e35 | en la mano, lejos y en alto | sí | no | sí | 17.3 | 0.5691 / [0.188, 0.286] | [3.51, -4.34]; 3.76 | [0.5104, -0.0348, 0.5691] |
| trial_007 | T1_e35 | sin herramienta al inicio, presentada por la izquierda | sí | no | sí | 11.4 | 0.6149 / [0.24, 0.404] | [-4.42, -3.55]; 4.05 | [0.303, 0.1449, 0.6149] |
| trial_008 | T1_e35 | mesa, borde izquierdo (casi fuera de la imagen) | sí | sí | sí | 20.9 | 0.4415 / [0.24, 0.345] | [-0.42, -0.74]; 0.97 | [0.4887, 0.1829, 0.4415] |
