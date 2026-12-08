# Ensayos de la política en el xArm5 real

Modelos en la sesión: `T1_e35`, `T3_e35`. Configuración variable por intento (algunos sin run_config.json).
Referencia de la vista final: últimos frames de 76 demos de `demonstrations_real_v7_xarm5_v2.zarr`.

**Aviso:** la referencia de la vista final sale de ese mismo dataset para todos los modelos; no es un criterio estricto para los modelos entrenados con otros datos.

Las tasas de parada automática se calculan solo sobre los 11 intentos con auto-stop (modo normal); los 31 de modo libre van aparte.

* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), todos los modelos: 10/11 = 91 %** (IC Wilson 95 %: 62–98 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), todos los modelos: 4/11 = 36 %** (IC 95 %: 15–65 %).
* **Juicio manual (criterio de referencia; revisa `final.png`), todos los modelos: 8/8 = 100 %** (IC 95 %: 68–100 %).
* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), modelo T1_e35: 3/4 = 75 %** (IC Wilson 95 %: 30–95 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), modelo T1_e35: 2/4 = 50 %** (IC 95 %: 15–85 %).
* **Juicio manual (criterio de referencia; revisa `final.png`), modelo T1_e35: 4/4 = 100 %** (IC 95 %: 51–100 %).
* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), modelo T3_e35: 7/7 = 100 %** (IC Wilson 95 %: 65–100 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), modelo T3_e35: 2/7 = 29 %** (IC 95 %: 8–64 %).
* **Juicio manual (criterio de referencia; revisa `final.png`), modelo T3_e35: 4/4 = 100 %** (IC 95 %: 51–100 %).
* **Modo libre (el done no detiene; termina el usuario): el done superó umbral × paciencia en 19/31** (IC Wilson 95 %: 44–76 %); tiempo hasta ese cruce: mediana 23.4 s.
* La altura frente a las demos del mismo lugar es solo informativa: en las demos la altura de parada sobre un mismo lugar varía ±7 cm.
* «Sobre la herramienta» puede dar falsos negativos (si una franja oscura del borde de la vista final es la mayor componente oscura) y «como en las demos» es más estricta que el criterio de éxito; cuando hay juicio manual, ese es el resultado.
* Parada automática: 11/11; tiempo hasta la parada: mediana 20.9 s (demos: 15.3 s de grabación).

| Intento | Modelo | Posición | Sobre la herramienta | Como en las demos | Usuario | Parada (s) | Altura final / rango de las demos vecinas (m) | Vista final (z u, z v; escala) | Final TCP (m) | v_lin (m/s) | te_k | n_act | auto_stop | smoother | done_cross (s) | done_reached |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trial_001 | T3_e35 | mesa c5 0 (centro) | sí | sí | sí | 15.7 | 0.4256 / [0.188, 0.29] | [2.11, -0.16]; 0.96 | [0.5067, -0.0558, 0.4256] | None | None | None | None | None | None | None |
| trial_002 | T3_e35 | en la mano, en alto | sí | no | sí | 23.2 | 0.5615 / [0.21, 0.442] | [5.49, 1.04]; 2.18 | [0.465, -0.0485, 0.5615] | None | None | None | None | None | None | None |
| trial_003 | T3_e35 | en la mano, arriba a la izquierda | sí | no | sí | 13.3 | 0.6815 / [0.158, 0.49] | [-7.42, -0.18]; 1.41 | [0.3301, -0.0305, 0.6815] | None | None | None | None | None | None | None |
| trial_004 | T3_e35 | en la mano, llevada hasta la cámara | sí | no | sí | 4.1 | 0.6925 / [0.158, 0.404] | [4.82, 1.63]; 2.82 | [0.2293, -0.0196, 0.6925] | None | None | None | None | None | None | None |
| trial_005 | T1_e35 | mesa, izquierda lejos | no | sí | sí | 25.5 | 0.463 / [0.24, 0.345] | [-1.15, 1.36]; 0.82 | [0.5566, 0.2216, 0.463] | None | None | None | None | None | None | None |
| trial_006 | T1_e35 | en la mano, lejos y en alto | sí | no | sí | 17.3 | 0.5691 / [0.188, 0.286] | [3.51, -4.34]; 3.76 | [0.5104, -0.0348, 0.5691] | None | None | None | None | None | None | None |
| trial_007 | T1_e35 | sin herramienta al inicio, presentada por la izquierda | sí | no | sí | 11.4 | 0.6149 / [0.24, 0.404] | [-4.42, -3.55]; 4.05 | [0.303, 0.1449, 0.6149] | None | None | None | None | None | None | None |
| trial_008 | T1_e35 | mesa, borde izquierdo (casi fuera de la imagen) | sí | sí | sí | 20.9 | 0.4415 / [0.24, 0.345] | [-0.42, -0.74]; 0.97 | [0.4887, 0.1829, 0.4415] | None | None | None | None | None | None | None |
| trial_009 | T3_e35 | P1 T3e35 v5 k0.1 n2 libre | sí | sí | — | 40.5 | 0.4337 / [0.277, 0.474] | [1.18, -0.52]; 1.06 | [0.4379, 0.0246, 0.4337] | 0.05 | 0.1 | 2 | on | 1.5/0.007 | 40.46 | True |
| trial_010 | T3_e35 | P2 T3e35 v8 k0.1 n2 libre | sí | no | — | 34.8 | 0.4425 / [0.277, 0.474] | [-1.61, 3.69]; 0.87 | [0.4838, 0.0668, 0.4425] | 0.08 | 0.1 | 2 | on | 1.5/0.007 | 34.29 | True |
| trial_011 | T3_e35 | P2b T3e35 v8 k0 n3 libre | sí | no | — | 28.1 | 0.3937 / [0.24, 0.404] | [-0.07, 3.96]; 1.2 | [0.453, 0.1052, 0.3937] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | 27.9 | True |
| trial_012 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.3347 / [0.188, 0.296] | [4.47, 5.71]; 1.73 | [0.524, -0.0953, 0.3347] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 6.9 | True |
| trial_013 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.3439 / [0.188, 0.296] | [1.59, 3.92]; 1.56 | [0.509, -0.0615, 0.3439] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 24.91 | True |
| trial_014 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.2246 / [0.188, 0.296] | [0.84, 3.62]; 2.0 | [0.514, -0.0628, 0.2246] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 31.82 | True |
| trial_015 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.6445 / [0.248, 0.49] | [-0.64, -2.76]; 0.51 | [0.4129, 0.0017, 0.6445] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 15.3 | True |
| trial_016 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.2421 / [0.16, 0.335] | [4.76, 8.32]; 1.33 | [0.6258, 0.0022, 0.2421] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 26.78 | True |
| trial_017 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.2306 / [0.16, 0.335] | [-0.06, 0.95]; 2.21 | [0.6139, -0.0307, 0.2306] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 23.38 | True |
| trial_018 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.2951 / [0.171, 0.321] | [-1.76, -6.46]; 1.22 | [0.6241, -0.3132, 0.2951] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 19.78 | True |
| trial_019 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.2549 / [0.16, 0.335] | [1.35, -5.53]; 1.22 | [0.6973, 0.0144, 0.2549] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_020 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.282 / [0.277, 0.49] | [-0.06, 4.09]; 0.89 | [0.4419, -0.0093, 0.282] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 23.74 | True |
| trial_021 | T3_e35 | P4 T3e35 v8 k0 n3 modo libre | — | — | — | None | 0.2704 / [0.16, 0.296] | [3.76, -0.16]; 1.05 | [0.5732, -0.1164, 0.2704] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 37.2 | True |
| trial_022 | T3_e35 | libre mesa centro T3e35 v8 | — | — | — | None | 0.2076 / [0.211, 0.301] | None; None | [0.5812, -0.1564, 0.2076] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 15.15 | True |
| trial_023 | T3_e35 | libre mesa otra posicion T3e35 v8 | — | — | — | None | 0.271 / [0.179, 0.301] | [2.73, 11.77]; 1.43 | [0.533, -0.1769, 0.271] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 7.34 | True |
| trial_024 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.303 / [0.16, 0.296] | [2.11, -2.15]; 1.07 | [0.5544, -0.0952, 0.303] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 15.28 | True |
| trial_025 | T1_e35 | libre mano/movida T1e35 v8 | — | — | — | None | 0.2625 / [0.16, 0.301] | [-11.84, 12.87]; 0.2 | [0.6297, -0.1291, 0.2625] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 19.8 | True |
| trial_026 | T1_e35 | libre mano/movida T1e35 v8 | — | — | — | None | 0.2284 / [0.16, 0.335] | None; None | [0.6998, -0.0156, 0.2284] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_027 | T1_e35 | libre mano/movida T1e35 v8 | — | — | — | None | 0.3696 / [0.24, 0.322] | None; None | [0.5931, 0.1918, 0.3696] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_028 | T1_e35 | libre mesa T1e35 v8 | — | — | — | None | 0.2121 / [0.16, 0.335] | [5.18, 9.22]; 1.63 | [0.6561, -0.0369, 0.2121] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_029 | T1_e35 | libre mesa T1e35 v8 | — | — | — | None | 0.2557 / [0.158, 0.49] | None; None | [0.4203, -0.0545, 0.2557] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_030 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.1617 / [0.158, 0.49] | [-0.12, 4.55]; 1.94 | [0.3221, -0.0412, 0.1617] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 29.28 | True |
| trial_031 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.286 / [0.164, 0.337] | [4.51, -3.54]; 3.23 | [0.4675, -0.2181, 0.286] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 20.26 | True |
| trial_032 | T3_e35 | libre mano/movida T3e35 v8 | — | — | — | None | 0.2889 / [0.16, 0.335] | [-2.6, 2.21]; 6.82 | [0.5983, 0.0141, 0.2889] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 30.31 | True |
| trial_033 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.2729 / [0.16, 0.335] | [4.95, -2.23]; 2.05 | [0.6963, 0.0243, 0.2729] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_034 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.3428 / [0.16, 0.335] | [0.15, 0.03]; 4.91 | [0.6918, -0.0618, 0.3428] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 27.01 | True |
| trial_035 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.6345 / [0.188, 0.442] | [-1.26, -1.78]; 1.78 | [0.4868, -0.0405, 0.6345] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_036 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.4358 / [0.188, 0.335] | [0.14, -1.23]; 0.46 | [0.5552, 0.005, 0.4358] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_037 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.2488 / [0.228, 0.322] | [0.97, 0.97]; 1.28 | [0.5928, 0.0737, 0.2488] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_038 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.2686 / [0.16, 0.335] | [2.75, 0.53]; 1.15 | [0.5839, -0.0899, 0.2686] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_039 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.269 / [0.16, 0.301] | [-1.32, -3.87]; 1.02 | [0.675, -0.1792, 0.269] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_040 | T3_e35 | libre mesa T3e35 v8 | — | — | — | None | 0.2404 / [0.228, 0.31] | [3.16, 1.18]; 1.5 | [0.5061, 0.0631, 0.2404] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 21.89 | True |
| trial_041 | T3_e35 | libre T3e35 v8 | — | — | — | None | 0.2532 / [0.159, 0.261] | [0.02, 3.05]; 1.17 | [0.4528, -0.1492, 0.2532] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 33.13 | True |
| trial_042 | T3_e35 | libre mano/movida T3e35 v8 | — | — | — | None | 0.3454 / [0.198, 0.321] | [1.91, -7.17]; 0.72 | [0.6677, -0.2103, 0.3454] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
