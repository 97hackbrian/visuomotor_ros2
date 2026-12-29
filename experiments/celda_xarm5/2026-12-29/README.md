# Celda real medida desde las demos (2026-12-29)

`celda_real_vista_cenital.png`: vista desde arriba en `link_base`, hecha con el color y la profundidad (× 0,986) de las 24 demos
de Free-Drive con la mesa baja (pose de los encoders). `ortho.py` la arma y `edges.py` mide los bordes.

- Mesa: x de 0,402 a 1,092 m; y de −0,401 a +0,383 m. Incluye el mantel y lo que se movió entre demos (nominal 0,70 × 0,74).
- Frente amarillo de la base: x hasta 0,380 m; y de −0,255 a +0,227 m.
- Suelo: z entre −0,39 y −0,38 m según la cámara. La mesa también sale ~1,5 cm más alta que con los ArUco, así que se usan la
  medida del usuario (−0,425 m) y los ArUco (z = 0,020 m).
- Los valores que usa el mundo están en `tools/sim/celda_xarm5/cell_params.yaml`.
