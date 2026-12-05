# Geometry targets QC: demonstrations_real_v8_xarm5_2026-11-27

Comando:

```
tools/xarm5/build_geometry_targets.py --dataset datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr --out datasets/demonstrations_real_v8_xarm5_2026-11-27_geom.zarr --workers 6
```

Resultado: verificación física FALLÓ solo en la altura; **aceptado por el usuario el 2026-12-05** (ver abajo). Detalle: `qc_report.json`. Figuras: `qc_overlay`, `qc_base_views`, `qc_histograms` (PNG 300 DPI y PDF).

- Episodios: 230, cuadros: 95429
- Puntos válidos (nube completa) p5/p50/p95: 1024/1024/1024
- Primer plano p5/p50/p95: 382/512/512; utilizable 1.000
- Plano de la mesa: altura mediana 22.8 mm, normal mediana 1.51 deg

## Decisión (2026-12-05): sesgo de altura de +22 mm aceptado

- **Qué falla:** la mesa aparece **+22,8 mm** sobre `table_z` (p10–p90 de 15,3 a 30,6 mm), contra una tolerancia de ±15 mm.
- **Qué pasa:** la normal (1,5°; p90 2,8°, umbral 5°) y la exactitud de la cadena: la pose reconstruida con las funciones del conversor
  reproduce el `state` con un error de 3e-5 mm.
- **Causa medida (`qc_height_bias`, `qc_depth_vs_pnp`):**
  - el sesgo es CONSTANTE dentro de cada demo (inicio +24, mitad +23, final +21 mm), no depende de la distancia, y los ArUco
    medidos con la profundidad salen +20 mm;
  - viene del anclaje de la pose de inicio de v8 (PnP con los ArUco de la mesa + IMU), que DROID arrastra toda la demo;
  - el lado de los ArUco medido con pie de metro (usuario, 2026-12-05) es **49,9 mm**, frente a 51,21 (id 12) y 50,6 (id 14)
    triangulados en `table_markers.yaml`: PnP sobreestima la distancia ~1,4–2,6 %, es decir 10–18 mm a 0,7 m;
  - queda ~1–2 % de diferencia entre la profundidad y PnP sin explicar.
- **Impacto:**
  - en los objetivos de 5a, ninguno: están en el marco de la cámara, y el recorte de la caja conserva la mesa, que queda ~4 cm
    sobre `z_min`;
  - en v8, la z absoluta del estado estaría ~2 cm alta respecto de la mesa real. No afecta a las acciones relativas ni a R1. El
    modelo e125 funcionó con ella. Es relevante al mezclar v8 con Free-Drive (encoders) en R0 y R2.
- **Qué no se cambió:** `table_markers.yaml`, para no cambiar el armado de v8, que es la base del modelo que funciona.
  Corregir los lados cambiaría las poses de inicio de v8 si se rehace.
- **Registro:** la decisión está en el atributo `verification.physical_check_decision` del sidecar. En datos con pose de
  encoders (Free-Drive), la tolerancia de ±15 mm sigue siendo obligatoria.
