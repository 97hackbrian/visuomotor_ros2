# Celda real medida desde las demos (2026-12-29)

`celda_real_vista_cenital.png`: vista desde arriba en `link_base`, hecha con el color y la profundidad (× 0,986) de las 24 demos
de Free-Drive con la mesa baja (pose de los encoders). `ortho.py` la arma y `edges.py` mide los bordes.

- Mesa: x de 0,402 a 1,092 m; y de −0,401 a +0,383 m. Incluye el mantel y lo que se movió entre demos (nominal 0,70 × 0,74).
- Frente amarillo de la base: x hasta 0,380 m; y de −0,255 a +0,227 m.
- Suelo: z entre −0,39 y −0,38 m según la cámara. La mesa también sale ~1,5 cm más alta que con los ArUco, así que se usan la
  medida del usuario (−0,425 m) y los ArUco (z = 0,020 m).
- Los valores que usa el mundo están en `tools/sim/celda_xarm5/cell_params.yaml`.

## Primera versión del mundo (sin robot)

`home3_real_vs_simulada.png`: foto real (`episode_434`, Free-Drive, pose de los encoders) y la simulación con la misma pose y los
mismos intrínsecos. `mundo_vista_externa.png`: vista de afuera. Medido con `compare_home3.py`:

- **Cámara:** los ArUco simulados caen a 0,9 píxeles o menos de su proyección (imagen de 640 × 480).
- **Frente a la foto:** 5 y 7 píxeles, unos 8 mm. La posición de los ArUco es la del 24-11 y la foto es del 05-12.
- **Color (RGB, real y simulado):** mantel 163/167/164 y 158/159/166; amarillo 87/59/10 y 83/57/4; caja negra 10/10/8 y 4/4/5.
- **Falta:** arrugas más marcadas del mantel, piezas de la mesa que asoman por delante y ajuste fino de la luz.
