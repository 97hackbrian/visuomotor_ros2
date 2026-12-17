# Matriz de render de new_world_3 (practicas-Disc, RTX 4090, Docker rootless, 2026-12-17)

Medido con `tools/sim/measure_sim_rtf.py` (ventana de 60 s, todos los dominios a la vez; RTF = s de `/clock` por s
de pared) sobre `run_headless_system.sh sim-only`, sin la política corriendo.

| N | perfil | resolución | RTF por dominio | N×RTF | VRAM total | Hz de pared de `/rgb` |
|---|---|---|---|---|---|---|
| 2 | gui | native (1280x720) | 0,257 / 0,258 | 0,515 | 10,6 GB | 10,7 / 10,8 |
| 2 | fast | 640x360 | 0,272 / 0,276 | 0,548 | 10,0 GB | 12,3 / 12,4 |
| 3 | fast | 640x360 | 0,265 / 0,265 / 0,271 | 0,801 | 14,9 GB | 11,9 / 12,0 / 12,2 |

Latencia de la política base (`train_500_dataV7_fixed`, 10 pasos DDIM, lote 1, ruta de `eval_policies_sim.py`,
`tools/sim/measure_policy_latency.py`) con la GPU libre: p50 28,3 ms, p90 28,5 ms, pico asignado 305 MB.

Conclusión: el perfil y la resolución mueven el RTF ~6 %; el render no es el cuello de botella. Se elige gui + native.

**Incidente:** el host se reinició sin apagado limpio a las 20:48 (-03), ~1 min después de relanzar la matriz
(arranque de Isaac con N=2). Causa sin determinar al escribir esto; no se midieron N=3/4/5 con la política.

Cuadros (20 de `/rgb`, dominio 42, juntas ≈ 0, sin mover nada): `*/frames_d42.npz` (`images` uint8 NxHxWx3,
`sim_stamp`, `wall_time`, `meta`), de `tools/sim/capture_sim_frames.py`. No van en git (18 MB); están en
practicas-Disc en esta carpeta y se verifican con `SHA256SUMS`.
