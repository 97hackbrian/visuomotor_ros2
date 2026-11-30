# Ensayos de la política en el xArm5 real

Modelo: época 200 de `train_real_v7x5v2_relative_ee_e300` (`deploy/jetson/model`), 5 pasos DDIM + CUDA Graph, puente a 5 cm/s. Referencia: últimos frames de 76 demos.

* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras): 10/13 = 77 %** (IC Wilson 95 %: 50–92 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia): 11/13 = 85 %** (IC 95 %: 58–96 %).
* La altura frente a las demos del mismo lugar es solo informativa: en las demos la altura de parada sobre un mismo lugar varía ±7 cm.
* Sin confirmación del usuario todavía.
* Parada automática: 12/13; tiempo hasta la parada: mediana 28.2 s (demos: 15.3 s de grabación).

| Intento | Posición | Sobre la herramienta | Como en las demos | Usuario | Parada (s) | Altura final / rango de las demos vecinas (m) | Vista final (z u, z v; escala) | Final TCP (m) |
|---|---|---|---|---|---|---|---|---|
| trial_001 | v7 centro (como el intento 1 del 23) | sí | sí | — | 21.4 | 0.355 / [0.188, 0.31] | [-1.63, 0.23]; 0.79 | [0.5225, -0.0278, 0.355] |
| trial_002 | v7 derecha rectas (como los intentos 5-6 del 23) | sí | sí | — | 21.4 | 0.3493 / [0.171, 0.303] | [0.43, 0.03]; 0.87 | [0.4831, -0.3, 0.3493] |
| trial_003 | v8 normal c5 0 | sí | sí | — | 32.3 | 0.3196 / [0.188, 0.31] | [0.89, 1.02]; 0.99 | [0.5345, -0.0006, 0.3196] |
| trial_004 | v8 normal c8 +90 | sí | sí | — | 32.9 | 0.3399 / [0.228, 0.335] | [0.8, 1.58]; 0.86 | [0.654, 0.077, 0.3399] |
| trial_005 | v8 normal c2 -90 | sí | sí | — | 32.2 | 0.3239 / [0.188, 0.442] | [-0.67, 1.07]; 1.02 | [0.4952, -0.0386, 0.3239] |
| trial_006 | v8 fast c5 0 | sí | sí | — | 32.3 | 0.3296 / [0.188, 0.335] | [-0.28, 0.97]; 0.91 | [0.5442, -0.0325, 0.3296] |
| trial_007 | v8 fast c8 +90 | sí | sí | — | 29.8 | 0.3482 / [0.228, 0.335] | [0.96, 1.5]; 0.81 | [0.6598, 0.0799, 0.3482] |
| trial_008 | v8 fast c2 +90 | no | sí | — | 26.6 | 0.3555 / [0.24, 0.474] | [1.92, 1.55]; 0.83 | [0.4674, 0.0768, 0.3555] |
| trial_009 | v7 fast c9 0 | no | sí | — | 23.7 | 0.3338 / [0.171, 0.321] | [0.94, -0.49]; 1.23 | [0.5935, -0.327, 0.3338] |
| trial_010 | v7 fast c7 0 | no | no | — | None | 0.1747 / [0.198, 0.321] | None; None | [0.656, -0.2078, 0.1747] |
| trial_011 | v7 fast c4 0 | sí | no | — | 32.0 | 0.3143 / [0.24, 0.345] | [-3.5, 0.95]; 1.19 | [0.4784, 0.2056, 0.3143] |
| trial_012 | v7 fast c6 0 | sí | sí | — | 25.0 | 0.3259 / [0.171, 0.321] | [-1.18, 2.23]; 1.05 | [0.5178, -0.3203, 0.3259] |
| trial_013 | v7 fast c8 0 | sí | sí | — | 23.5 | 0.3482 / [0.16, 0.335] | [-1.46, 0.15]; 0.77 | [0.6222, -0.0422, 0.3482] |
