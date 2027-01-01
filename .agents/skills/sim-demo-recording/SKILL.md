---
name: sim-demo-recording
description: Planificar, ensayar y grabar los catálogos de demostraciones del experto en la celda simulada del xArm5 (Isaac Sim), repartidos entre la portátil y la PC de escritorio, y armar con ellos el dataset de entrenamiento. Usar cuando el usuario quiera cambiar los porcentajes, hacer otro plan, ensayar, grabar, seguir una grabación cortada, pasar las demostraciones entre equipos o armar y verificar el dataset. Grabar y entrenar, solo con su orden.
---

# Skill: grabar demostraciones en la celda simulada (v1.0, 2027-01-01)

Detalle de cada pieza: `tools/sim/celda_xarm5/README.md` («Los catálogos», «Dónde puede aparecer cada herramienta», «Grabar demostraciones»). Lo aprendido: conocimiento 27.

## Antes

1. **¿Lo autorizó el usuario?** Grabar y entrenar son dos permisos distintos. Un «continúa» no alcanza.
2. `.agents/STATE.md`: ¿hay una grabación a medias?
3. Mundo: el mismo en los dos equipos (huella completa de `world_fingerprint.py`). Si cambió el mundo, el experto o una herramienta:
   - `check_leaves.py` y `check_clearance.py` sobre el plan;
   - el experto en `evaluation_v11` (`all_tools.json` y `one_tool.json`): se espera 200 de 200 en cada una;
   - `check_ros_trials.sh`: 10 de 10.
4. Cambió la receta (`demo_recipe.yaml`): otro plan en otra carpeta (`plan_catalogs.sh demos …/catalogs_v2`) y su PDF (`demo_catalog.sh`), para que el usuario lo apruebe. `tests/test_catalog_plan.py` tiene que pasar.
5. Disco: ~56 MB por demostración. Como mucho dos simuladores en cada equipo.
6. Ensayo corto, que no guarda nada: `PART=0:10 REHEARSAL=1 tools/sim/celda_xarm5/record_catalogs.sh <plan>`.

## Grabar

```bash
COMPUTER=laptop  tools/sim/celda_xarm5/record_catalogs.sh experiments/celda_xarm5/catalogs_v1      # en tmux
COMPUTER=desktop tools/sim/celda_xarm5/record_catalogs.sh experiments/celda_xarm5/catalogs_v1      # lo lanza la sesión de la PC de escritorio
python3 tools/sim/celda_xarm5/episode_video.py <carpeta fuera de git> datasets/raw_sim/catalogs_v1_sickle/episode_00000.json
```

- Si se corta, el mismo comando sigue: un episodio completo no se repite. `attempts.jsonl` dice por qué falló cada intento.
- Ritmo medido: 477 por hora en la portátil y 195 en la PC de escritorio (power-saver a propósito: no cambiarlo).
- Reparto: 72 y 28 % de cada catálogo (`computers`, en `grabacion_params.yaml`), para que ninguna herramienta quede asociada a un equipo.
- Los equipos están en redes distintas y la PC de escritorio solo tiene wifi: croc por relay, 4–8 MB/s. Se manda una copia liviana (sin las fotos de 640 × 480, que la red no usa), de a 48 demostraciones y mientras se graba: `share_catalogs.sh send` aquí y
  `receive` allá, con la misma `CROC_SECRET`.
- **Revisar mientras se graba:** `check_catalogs.py <carpeta> datasets/raw_sim/catalogs_v1_* --sheets`. Cero mal; y mirar las láminas de inicio y de fin de cada catálogo.

## Después

1. `recipe_report.txt` de cada catálogo: lo grabado contra lo pedido, sin «different». `check_catalogs.py` sobre los cinco: 2000 revisadas, 0 mal.
2. Juntar en la PC de escritorio las partes de los dos equipos (los números no se pisan).
3. `build_sim_dataset.py datasets/demonstrations_sim_v1_xarm5.zarr datasets/raw_sim/catalogs_v1_* --forward`, y `verify_training_dataset.py --expected home gripper --reference <dataset real> --forward` (las dos
   diferencias a propósito: HOME3 de la muñeca nueva y que la garra se cierra). Deja la lista de validación (`…_val_episodes.json`): las dos grabaciones de una
   escena quedan del mismo lado.
4. Copia congelada (`tools/xarm5/freeze_training_set.sh demonstrations_sim_v1_xarm5`) y, sobre ella, `check_dataset.py … --digests … --per-tool 400`: tiene que terminar en «READY TO TRAIN». Las huellas se calculan en el otro
   equipo con `build_sim_dataset.py … --digests`.
5. `STATE.md` y registro en `experiments/celda_xarm5/`.

## Errores vistos

- **`git commit` encadenado a pruebas que no cortan la cadena:** un plan con una zona casi vacía llegó a `main` (2027-01-01). Comprobar el resultado antes de confirmar.
- **Un ensayo largo con otros programas pesados corriendo** va a la mitad y los tiempos engañan.
- **Comparar resúmenes de escenas hechos de distinta manera** (con comas o sin ellas) parece una diferencia real: comparar código por código.
