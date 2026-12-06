# Geometry targets QC: demonstrations_real_v8v9fd_xarm5

Comando:

```
tools/xarm5/build_geometry_targets.py --from-dataset --dataset datasets/_work_demonstrations_real_v8v9fd_xarm5/demonstrations_real_v8v9fd_xarm5.zarr --out datasets/_work_demonstrations_real_v8v9fd_xarm5/demonstrations_real_v8v9fd_xarm5_geom.zarr --source-name datasets/demonstrations_real_v8v9fd_xarm5.zarr --qc-dir datasets/_work_demonstrations_real_v8v9fd_xarm5/eval/geometry_targets --episodes all --workers 6 --device cuda
```

Resultado: PASA (ver `qc_report.json`). Figuras: `qc_overlay`, `qc_base_views`, `qc_histograms` (PNG 300 DPI y PDF).

- Episodios: 469, cuadros: 165978
- Puntos válidos (nube completa) p5/p50/p95: 1024/1024/1024
- Primer plano p5/p50/p95: 301/512/512; utilizable 0.992
- Plano de la mesa: altura mediana 28.4 mm, normal mediana 1.08 deg
