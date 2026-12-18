# Videos de la base en la escena reconstruida con la disposición de v7 (portátil, 2026-12-18)

Política base `train_500_dataV7_fixed` (`base_clipxy1.8`), con la misma configuración que los videos de la escena actual
(`../2026-12-18/`) y que la evaluación de la base en esta escena
(`experiments/rl_sim_v2/diagnostics/2026-12-18_scene_v7layout/`, 25/30): `--seed 0`, `--n-action-steps 8`, recorte x,y
1,8, `RENDER_PROFILE=gui`, `CAMERA_RESOLUTION=native`, una instancia, escena `new_world_3_v7layout.usda`. Código de `cf04453` (los commits hasta `134e6f2` solo agregan resultados,
documentos y otro lanzador; el CSV no registra el commit).
Lo lanzó `run_videos_then_2x2.sh` (tmux `x2_runner`) al terminar esa evaluación; después siguió `run_2x2.sh`.

```bash
VIEW_CAMERA=1 VIEW_CAM_POS=-0.42,-1.40,0.85 VIEW_CAM_TARGET=-0.42,-0.80,0.50 RENDER_PROFILE=gui CAMERA_RESOLUTION=native \
  SIM_TOPIC_WAIT_S=600 tools/sim/run_headless_system.sh sim-only --instances 1 --stage new_world_3_v7layout.usda
tools/sim/record_policy_videos.sh --out-dir experiments/rl_sim_v2/videos/2026-12-18_v7layout \
  --poses id_val_007,id_val_004,id_val_019,id_val_012,id_val_000,id_val_005
```

| Pose | Resultado | Tiempo sim | Distancia mín. TCP–objeto | Elevación máx. | Escena actual (videos / evaluación 12-17) | Video (17:27–17:37) |
|---|---|---|---|---|---|---|
| `id_val_007` | éxito | 11,6 s | 1,4 mm | 24,3 cm | éxito / éxito | `id_val_007_success.mp4` (395 cuadros) |
| `id_val_004` | éxito | 19,55 s | 11,4 mm | 30,5 cm | éxito / fracaso | `id_val_004_success.mp4` (664 cuadros) |
| `id_val_019` | éxito | 16,35 s | 1,0 mm | 30,5 cm | fracaso / fracaso | `id_val_019_success.mp4` (604 cuadros) |
| `id_val_012` | éxito | 35,27 s | 3,7 mm | 31,0 cm | fracaso / fracaso | `id_val_012_success.mp4` (843 cuadros) |
| `id_val_000` | éxito | 13,4 s | 6,7 mm | 26,2 cm | — / fracaso | `id_val_000_success.mp4` (411 cuadros) |
| `id_val_005` | éxito | 14,02 s | 4,2 mm | 30,6 cm | — / fracaso | `id_val_005_success.mp4` (421 cuadros) |

- Los 6 episodios terminan con éxito, como en la evaluación de esta escena (tiempos dentro de ±3 s de ella).
  `id_val_000` y `id_val_005` son poses discordantes: éxito solo en la escena reconstruida.
- `id_val_019` e `id_val_012` fallaron en la escena actual (la pinza llega sobre la tijera y no la cierra); aquí la toman
  y la levantan. Comparar con `../2026-12-18/id_val_019_time_limit.mp4` e `id_val_012_time_limit.mp4`.
- Izquierda: vista externa (`rgb_view`); derecha: cámara de la muñeca. HUD: tiempo sim (incluye los segundos previos
  al episodio), distancia TCP–objeto, elevación del objeto y pinza. `*_mindist.png` = cuadro de menor distancia;
  `*_telemetry.csv` = telemetría por cuadro.
- Los MP4, GIF y PNG no van en git (`.gitignore`); están en el portátil.
