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

| Pose | Resultado | Tiempo sim | Distancia mín. TCP–objeto | Elevación máx. | Validación previa | Video (10:20–10:47) |
|---|---|---|---|---|---|---|
| `id_val_007` | éxito | 11,0 s | 1,9 mm | 24,0 cm | éxito | `id_val_007_success.mp4` (561 cuadros) |
| `id_val_004` | éxito | 30,35 s | 8,9 mm | 30,1 cm | fracaso | `id_val_004_success.mp4` (876 cuadros, 06:23) |
| `id_val_019` | fracaso por tiempo | 120,1 s | 10,2 mm | 0 | fracaso | `id_val_019_time_limit.mp4` (2676 cuadros) |
| `id_val_012` | fracaso por tiempo | 120,0 s | 38,1 mm | 0 | fracaso | `id_val_012_time_limit.mp4` (2573 cuadros) |
| `id_val_021` | éxito | 23,7 s | 2,1 mm | 23,4 cm | éxito | roto (1 cuadro); no se regrabó |

- **Los dos fracasos se ven igual:** la pinza llega sobre la tijera con la garra abierta (10 y 38 mm al punto de agarre,
  a los ~28–36 s del video), no la cierra nunca (pinza 0,0 en todo el episodio), sube y se aleja, y queda a ~0,3 m con la tijera
  fuera de la vista de la muñeca hasta el límite de 120 s. Coincide con el diagnóstico de los fallos ID de la base:
  se acerca y no agarra.
- Izquierda: vista externa nueva (`rgb_view`); derecha: cámara de la muñeca. HUD: tiempo sim, distancia TCP–objeto,
  elevación del objeto y pinza. `*_mindist.png` = cuadro de menor distancia; `*_telemetry.csv` = telemetría por cuadro.
  El video incluye unos segundos previos al episodio (fin del anterior, respawn y asentamiento del objeto).
  `id_val_019_mindist_preepisodio.png` es el que eligió el grabador, que cayó en esos segundos previos (la tijera aún en
  la pinza del episodio anterior); `id_val_019_mindist.png` es el de menor distancia dentro del episodio (cuadro 711).
- Videos de 1 cuadro (`*_interrumpido.mp4`, `*_sim_timeout.mp4`, `id_val_021_success.mp4`): dos errores, corregidos el
  2026-12-18. (1) OpenCV descarta los cuadros de otro tamaño (`aec173b`: lienzo fijo); (2) la comparación de tamaño
  usaba `w, h` sin asignar desde el segundo cuadro y el grabador se caía. Además, la evaluación reanudaba desde el CSV de
  una grabación anterior y no corría nada; ahora `record_policy_videos.sh` lo aparta como `*_prev_<hora>.*`.
- `id_val_004` falló en la validación del 2026-12-17 y tuvo éxito aquí: la simulación no repite un episodio exactamente.
- Los MP4, GIF y PNG no van en git (`.gitignore`); están en el portátil.
