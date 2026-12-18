# Videos de episodios de la base (portátil, 2026-12-18)

Política base `train_500_dataV7_fixed` (`base_clipxy1.8`), con la misma configuración que la validación de la base
(`experiments/rl_sim_v2/equivalence/2026-12-17/`): `--seed 0`, `--n-action-steps 8`, recorte x,y 1,8, `RENDER_PROFILE=gui`,
`CAMERA_RESOLUTION=native`, una instancia, escena `new_world_3.usda`. Código: commit `f931be0` más los cambios sin
versionar de ese momento (vista externa); el grabador quedó en `aec173b`.

Comandos:

```bash
VIEW_CAMERA=1 VIEW_CAM_POS=-0.42,-1.40,0.85 VIEW_CAM_TARGET=-0.42,-0.80,0.50 RENDER_PROFILE=gui CAMERA_RESOLUTION=native \
  tools/sim/run_headless_system.sh sim-only
tools/sim/record_policy_videos.sh --out-dir experiments/rl_sim_v2/videos/2026-12-18 \
  --poses id_val_007,id_val_004,id_val_021,id_val_019,id_val_012
```

| Pose | Resultado | Tiempo sim | Distancia mín. TCP–objeto | Elevación máx. | Validación previa | Video |
|---|---|---|---|---|---|---|
| `id_val_007` | éxito | 11,15 s | 1,3 mm | 24,0 cm | éxito | roto (1 cuadro) |
| `id_val_004` | éxito | 30,35 s | 8,9 mm | 30,1 cm | fracaso | `id_val_004_success.mp4` (+ GIF) |
| `id_val_021` | éxito | 23,7 s | 2,1 mm | 23,4 cm | éxito | roto (1 cuadro) |
| `id_val_019` | cortada por la pausa (65 s sim) | | | | fracaso | roto (1 cuadro) |
| `id_val_012` | no corrida | | | | fracaso | |

- Izquierda: vista externa nueva (`rgb_view`); derecha: cámara de la muñeca. HUD: tiempo sim, distancia TCP–objeto,
  elevación del objeto y pinza. `*_mindist.png` = cuadro de menor distancia; `*_telemetry.csv` = telemetría por cuadro.
  El video incluye ~5 s previos al episodio (regreso a HOME y asentamiento del objeto).
- Los videos de 1 cuadro se debían a que OpenCV descarta en silencio los cuadros de otro tamaño (el primero salió sin la
  vista externa). Arreglado en `aec173b` (lienzo fijo y espera a la primera imagen externa); falta regrabar.
- `id_val_004` falló en la validación del 2026-12-17 y tuvo éxito aquí: la simulación no repite un episodio exactamente.
- Pendiente: grabar fracasos (`id_val_019`, `id_val_012`) con el grabador corregido. Los MP4 y GIF no van en git
  (`.gitignore`).
