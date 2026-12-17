# Diagnóstico del entorno headless frente al lazo de v7 (2026-12-17)

Resumen y conclusiones: `.agents/knowledge/25_rl_sim_v2_env_fidelity.md`.

| Carpeta | Qué es |
|---|---|
| `old_45hz/`, `p50_a8/`, `p50_a3/`, `native_a8/`, `native_a3/` | Base en 4 poses (`diag_poses.json`) con cada arreglo parcial: 0 éxitos |
| `sysid_replay/` | Acciones grabadas de v7 reproducidas en la sim (episodios 2, 3, 9) con distintas configuraciones del controlador (`scripts/replay_sysid.py`). Elegida: `sysid_es0.25_g105` (10/5, error_scale 0,25) |
| `sysid_oct10/` | Base en las 10 poses de octubre (`oct_poses.json`) con arreglos 1–5: 3/10 |
| `sysid_oct10_unwind/` | Igual, desenrollando las juntas antes de cada episodio: 4/10 |
| `env_v2_oct10_a8/` | Evaluador real con el entorno completo (arreglos 1–7): 4/10 |
| `grasp_replay/` | 8 episodios de v7 completos (pinza incluida) con el objeto donde agarró el experto: 8/8 éxitos |
| `render_gui_home/` | Vista de la política en HOME con `RENDER_PROFILE=gui` (brillo igual que `fast`) |
| `env_live_check.json` | Prueba en vivo del entorno: parámetros del controlador aplicados, desenrollado y reset en tiempo sim |
| `scripts/` | Scripts de diagnóstico usados (corren en el contenedor; leen copias de v7 en `/tmp`) |

Los cuadros por paso (`img_*.png`) no se versionan.
