# Sonda de velocidad de Isaac Sim (portátil, RTX 4060, 2026-12-18)

Todas: `sim-only`, 1 instancia, `RENDER_PROFILE=gui CAMERA_RESOLUTION=native`, sin política, `SPEED_PHASE_S=90`
(fase `warm` = calentamiento; en cada fase `measure_phases.sh` mide 40 s con `measure_sim_rtf.py --sim-rates`, top y nvidia-smi).
Lanzamiento (el lanzador bloquea con tail: va en segundo plano; luego `measure_phases.sh <etiqueta> <n_fases>`):
- R1: `RENDER_PROFILE=gui CAMERA_RESOLUTION=native SPEED_PROBE=1 SPEED_PHASES=warm,base,viewport_off,dlssg_off,eco_off,fixed_off SPEED_PHASE_S=90 ./tools/sim/run_headless_system.sh sim-only`
- R2: igual con `ISAAC_LAUNCHER=nowindow FORCE_RTX_FLAGS=0 SPEED_PHASES=warm,base,viewport_off,fixed_off`
- R3/R3b (GUI): `ISAAC_LAUNCHER=gui FORCE_RTX_FLAGS=0 SPEED_PHASES=warm,base,fixed_off` / `warm,base,dlssg_on,fixed_off`
- Parar: `./tools/sim/run_headless_system.sh stop`
Archivos: `<run>_phase<i>_<fase>.{rtf,top,gpu,threads}` y `<run>_launcher.log`. `.rtf` = JSON de measure_sim_rtf.

## Resultados (RTF de `/clock`, ventanas de 40 s)

| Corrida | base | viewport_off | dlssg_off | eco_off | dlssg_on | fixed_off |
|---|---|---|---|---|---|---|
| R1 streaming + flags (actual) | 0,301 | 0,319 | 0,321 | 0,327 | | 0,329 |
| R2 `isaac-sim.sh --no-window`, sin flags | 0,333 | 0,359 | | | | 0,360 |
| R3 GUI (ventana), sin flags | 0,324 | | | | | 0,325 |
| R3b GUI, relanzada | 0,332 | | | | 0,326 | 0,321 |

- Un paso de física de 1/60 s por actualización de Kit en todas las fases (`phys_per_update` = 1,000); RTF =
  actualizaciones/s ÷ 60 (~18–22 actualizaciones/s).
- Hilo "1 Render Async" de Kit al 99,6–99,8 % de un núcleo (`*.threads`); hilo principal ~63 %; GPU 55–76 %; VRAM ~2,8 GB.
- Por segundo simulado: `/clock` 60,0 (Δt 1/60 constante), `/rgb` 44–45; `/isaac/joint_states` 18–22, sigue al RTF
  (su publicador en `lite6.usda` no tiene conectada la entrada `timeStamp`).
- La GUI no es más rápida que el headless con esta escena y la cámara nativa; DLSS-FG no cambia el RTF (sus cuadros
  interpolados no avanzan la simulación).
- `headless_autorun_2026-12-18.py`: copia del script de arranque usado (no versionado en `robo_imitate`, que lo ignora),
  con la sonda `[SPEED]` y la vista externa (`VIEW_CAMERA`), ambas apagadas por defecto.
- Conclusiones y camino a ≥ 1×: `.agents/knowledge/25_rl_sim_v2_env_fidelity.md` §7. Decisión del usuario: la cadena del
  informe sigue con la configuración actual.
