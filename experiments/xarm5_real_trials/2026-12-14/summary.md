# Ensayos de la política en el xArm5 real

Modelos en la sesión: `T1_e35`, `T3_e35`, `T4_e40`, `T5_e40`, `T6_e40`, `T7_e30`. Configuración variable por intento (ver columnas de la tabla).
Referencia de la vista final: últimos frames de 76 demos de `demonstrations_real_v7_xarm5_v2.zarr`.

**Aviso:** la referencia de la vista final sale de ese mismo dataset para todos los modelos; no es un criterio estricto para los modelos entrenados con otros datos.

Las tasas de parada automática se calculan solo sobre los 9 intentos con auto-stop (modo normal); los 31 de modo libre van aparte.

* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), todos los modelos: 7/9 = 78 %** (IC Wilson 95 %: 45–94 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), todos los modelos: 2/9 = 22 %** (IC 95 %: 6–55 %).
* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), modelo T1_e35: 2/2 = 100 %** (IC Wilson 95 %: 34–100 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), modelo T1_e35: 0/2 = 0 %** (IC 95 %: 0–66 %).
* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), modelo T3_e35: 2/2 = 100 %** (IC Wilson 95 %: 34–100 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), modelo T3_e35: 1/2 = 50 %** (IC 95 %: 9–91 %).
* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), modelo T4_e40: 1/1 = 100 %** (IC Wilson 95 %: 21–100 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), modelo T4_e40: 0/1 = 0 %** (IC 95 %: 0–79 %).
* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), modelo T6_e40: 0/1 = 0 %** (IC Wilson 95 %: 0–79 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), modelo T6_e40: 0/1 = 0 %** (IC 95 %: 0–79 %).
* **Llegó y se detuvo sobre la herramienta (parada automática + cámara sobre las tijeras), modelo T7_e30: 2/3 = 67 %** (IC Wilson 95 %: 21–94 %).
* **Terminó como en las demos (criterio estricto de vista final: encuadre y distancia), modelo T7_e30: 1/3 = 33 %** (IC 95 %: 6–79 %).
* **Modo libre (el done no detiene; termina el usuario): el done superó umbral × paciencia en 16/31** (IC Wilson 95 %: 35–68 %); tiempo hasta ese cruce: mediana 24.4 s.
* La altura frente a las demos del mismo lugar es solo informativa: en las demos la altura de parada sobre un mismo lugar varía ±7 cm.
* Sin juicio manual todavía (`--set-user TRIAL true|false`).
* Parada automática: 8/9; tiempo hasta la parada: mediana 24.6 s (demos: 15.3 s de grabación).

| Intento | Modelo | Posición | Sobre la herramienta | Como en las demos | Usuario | Parada (s) | Altura final / rango de las demos vecinas (m) | Vista final (z u, z v; escala) | Final TCP (m) | v_lin (m/s) | te_k | n_act | auto_stop | smoother | done_cross (s) | done_reached |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trial_001 | T3_e35 | H0 c5 0 | sí | no | — | 22.4 | 0.3196 / [0.188, 0.31] | [2.62, -1.77]; 0.99 | [0.4973, -0.0095, 0.3196] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | 22.33 | True |
| trial_002 | T1_e35 | H0 c5 0 | sí | no | — | 20.3 | 0.3223 / [0.277, 0.474] | [4.02, 2.25]; 1.08 | [0.4707, 0.0068, 0.3223] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | 20.08 | True |
| trial_003 | T7_e30 | H0 c5 0 | sí | no | — | 26.3 | 0.3199 / [0.188, 0.31] | [2.86, -1.52]; 1.04 | [0.4877, -0.0073, 0.3199] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | 25.94 | True |
| trial_004 | T4_e40 | H0 c5 0 | sí | no | — | 25.6 | 0.2898 / [0.188, 0.474] | [3.59, 0.1]; 1.31 | [0.4744, -0.0083, 0.2898] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | 25.35 | True |
| trial_005 | T1_e35 | H0 c8 0 | sí | no | — | 32.2 | 0.3702 / [0.188, 0.335] | [-0.9, -0.18]; 0.67 | [0.5417, -0.024, 0.3702] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | 32.0 | True |
| trial_006 | T3_e35 | H0 c8 0 | sí | sí | — | 25.7 | 0.3673 / [0.188, 0.335] | [0.36, -0.66]; 0.67 | [0.5404, -0.0102, 0.3673] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | 25.7 | True |
| trial_007 | T7_e30 | H0 c8 0 | sí | sí | — | 22.4 | 0.3517 / [0.16, 0.335] | [0.21, 0.34]; 0.8 | [0.576, -0.0155, 0.3517] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | 22.35 | True |
| trial_008 | T7_e30 | t[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[B[Bmano en el aire | no | no | — | None | 0.1497 / [0.16, 0.335] | None; None | [0.6425, -0.1156, 0.1497] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | None | False |
| trial_009 | T6_e40 | tmovimiento libre xyz | no | no | — | 23.6 | 0.3607 / [0.159, 0.459] | [7.68, -1.16]; 0.82 | [0.4337, -0.0896, 0.3607] | 0.08 | 0.0 | 3 | on | 1.5/0.007 | 23.41 | True |
| trial_010 | T6_e40 | tttmovimiento libre xyz done-free | — | — | — | None | 0.2032 / [0.16, 0.301] | [-4.23, 8.22]; 1.88 | [0.6276, -0.1672, 0.2032] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 18.16 | True |
| trial_011 | T5_e40 | tmovimiento libre xyz done-free | — | — | — | None | 0.1984 / [0.228, 0.31] | [-3.7, 3.2]; 1.66 | [0.5139, 0.0687, 0.1984] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_012 | T5_e40 | tdos herramientas similares done-free | — | — | — | None | 0.2821 / [0.206, 0.303] | [3.14, 1.3]; 1.36 | [0.4644, -0.3055, 0.2821] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 24.9 | True |
| trial_013 | T5_e40 | tdos herramientas similares done-free | — | — | — | None | 0.2249 / [0.16, 0.335] | [2.62, 1.83]; 1.78 | [0.6691, 0.0042, 0.2249] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_014 | T6_e40 | tdos herramientas similares done-free | — | — | — | None | 0.3114 / [0.188, 0.302] | [0.59, 2.82]; 1.04 | [0.4912, -0.018, 0.3114] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 25.43 | True |
| trial_015 | T6_e40 | tdos herramientas similares done-free | — | — | — | None | 0.1489 / [0.211, 0.301] | [1.23, 6.41]; 3.57 | [0.6057, -0.1756, 0.1489] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | 18.61 | True |
| trial_016 | T7_e30 | tdos herramientas similares done-free | — | — | — | None | 0.2406 / [0.24, 0.302] | [-3.11, 2.25]; 1.3 | [0.4991, 0.091, 0.2406] | 0.08 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_018 | T7_e30 | tmovimiento libre xyz profesor done-free | — | — | — | None | None / None | [10.15, 14.24]; 0.17 | None | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_019 | T7_e30 | tlibre xyz profesor done-free | — | — | — | None | None / None | [10.15, 14.24]; 0.17 | None | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_020 | T7_e30 | ttlibre xyz profesor done-free | — | — | — | None | 0.2697 / [0.16, 0.335] | [1.01, -0.5]; 1.47 | [0.5634, -0.0539, 0.2697] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 15.94 | True |
| trial_021 | T7_e30 | tlibre profesor xyz done-free | — | — | — | None | 0.2703 / [0.158, 0.49] | [0.63, 4.04]; 1.21 | [0.3917, -0.0332, 0.2703] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 19.93 | True |
| trial_022 | T7_e30 | tlibre xyz profesor done-free | — | — | — | None | 0.2362 / [0.158, 0.49] | [-0.28, 1.69]; 0.8 | [0.2909, -0.0183, 0.2362] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 41.41 | True |
| trial_023 | T7_e30 | tlibre profesor xyz done-free | — | — | — | None | 0.2235 / [0.16, 0.335] | None; None | [0.645, -0.0991, 0.2235] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 24.0 | True |
| trial_024 | T7_e30 | tlibre z done-free | — | — | — | None | 0.5827 / [0.188, 0.29] | [7.35, 2.71]; 0.73 | [0.5215, -0.0479, 0.5827] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 8.99 | True |
| trial_025 | T7_e30 | tlibre altura done-free | — | — | — | None | 0.2592 / [0.188, 0.442] | [0.81, -0.55]; 1.65 | [0.4756, -0.0353, 0.2592] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 14.54 | True |
| trial_026 | T7_e30 | tdoble herramienta similar done-free | — | — | — | None | 0.2999 / [0.228, 0.335] | [3.24, 10.0]; 1.15 | [0.6806, 0.0966, 0.2999] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_027 | T7_e30 | tobjetos rojos 3. done-free | — | — | — | None | 0.2945 / [0.228, 0.322] | [-2.56, 2.1]; 1.26 | [0.5517, 0.0641, 0.2945] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 25.21 | True |
| trial_028 | T7_e30 | tmultiple objetos rojos y la herramienta mas oclusion done-free | — | — | — | None | 0.1852 / [0.24, 0.302] | [0.34, 1.35]; 2.7 | [0.5124, 0.0938, 0.1852] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_029 | T7_e30 | tvarios objetos rojos. done-free | — | — | — | None | 0.183 / [0.16, 0.335] | [0.31, 2.69]; 2.52 | [0.6452, -0.0052, 0.183] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_030 | T7_e30 | tvarios objetos rojos done-free | — | — | — | None | 0.2058 / [0.158, 0.49] | [3.05, 2.19]; 1.78 | [0.4102, -0.0131, 0.2058] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_031 | T7_e30 | tmas objetos rojos done-free | — | — | — | None | 0.1906 / [0.16, 0.335] | [2.18, 1.97]; 2.35 | [0.5967, -0.0073, 0.1906] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_032 | T7_e30 | ttmas objetos rojos dispersos done-free | — | — | — | None | 0.3119 / [0.24, 0.322] | [-1.17, 2.59]; 1.1 | [0.5205, 0.1213, 0.3119] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 24.9 | True |
| trial_033 | T7_e30 | ttdos herramientas dispersas done-free | — | — | — | None | 0.2744 / [0.16, 0.301] | [3.17, -1.13]; 1.34 | [0.6789, -0.1615, 0.2744] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 25.19 | True |
| trial_034 | T7_e30 | therramientas rojas dispersas done-free | — | — | — | None | 0.2276 / [0.16, 0.335] | [0.93, 2.7]; 1.64 | [0.6354, 0.0004, 0.2276] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_035 | T7_e30 | therramienta y objeto rojo done-free | — | — | — | None | 0.3149 / [0.179, 0.4] | [-2.63, -5.15]; 2.12 | [0.4613, -0.1699, 0.3149] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 21.14 | True |
| trial_036 | T7_e30 | tsin arucos, herramientas sobrelapadas done-free | — | — | — | None | 0.2351 / [0.16, 0.335] | [1.97, 1.2]; 1.55 | [0.6423, 0.0047, 0.2351] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 41.86 | True |
| trial_037 | T7_e30 | ttsin aruco una sola herramienta original done-free | — | — | — | None | 0.2996 / [0.16, 0.335] | [-5.67, -3.27]; 5.29 | [0.6233, -0.0089, 0.2996] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_038 | T7_e30 | ttherramienta roja erronea sin arucos done-free | — | — | — | None | 0.1498 / [0.16, 0.335] | [2.75, 2.27]; 1.55 | [0.7, -0.0027, 0.1498] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_039 | T7_e30 | ttcon aruco herramienta roja erronea done-free | — | — | — | None | 0.21 / [0.16, 0.335] | [0.72, 3.21]; 1.92 | [0.6803, -0.0082, 0.21] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_040 | T7_e30 | ttherramienta erronea sin aruco done-free | — | — | — | None | 0.16 / [0.16, 0.335] | [7.35, 10.8]; 1.68 | [0.6891, -0.1231, 0.16] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | None | False |
| trial_041 | T7_e30 | ttherramienta erronea con charucos en la mesa done-free | — | — | — | None | 0.1498 / [0.16, 0.335] | [0.55, 4.09]; 2.15 | [0.6839, -0.038, 0.1498] | 0.05 | 0.0 | 3 | off | 1.5/0.007 | 35.12 | True |
