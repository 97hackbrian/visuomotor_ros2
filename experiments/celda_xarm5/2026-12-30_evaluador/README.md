# Celda de las cinco herramientas: mundo nuevo, evaluador de políticas y preparación del entrenamiento (2026-12-30, noche)

Parte A de `docs/plans/plan_restante_celda_5_herramientas.md`, hecha en el escritorio (`practicas-Disc`, RTX 4090). **No se grabó
ninguna demostración ni se entrenó nada** (orden del usuario: «aún no grabes las demostraciones»). `record_demos.py`, el puente, sus
YAML y los archivos de la celda no se tocaron.

## 1. Mundo nuevo instalado y verificado

- Paquete `croc_inbox/2026-12-30_noche/mundo/celda_xarm5_2026-12-30.tar.gz`: 51/51 SHA OK. `celda_xarm5.usda` nuevo:
  `6d1a0200162f01450a7955a0c17deca877f1b1d4eed6dad10c2cc08bff0233fd`.
- Respaldo de los 38 archivos reemplazados (101 MB): `robo_imitate/xarm_bringup/isaac/respaldo_celda_2026-12-30_antes_mundo_5herr/`
  (el `celda_xarm5.usda` anterior: `e19699a4e1b5e5d9ff76673c1379815dd2a0591b9e372ca62b2ebd39218c86b2`).
- `ensayo_numerico`: 200/200 en las alturas planas 0,0285, 0,0622 y 0,1373 m y en el rociador (0,171 y 0,275 m, inclinado 19,4°).
- `check_ros_flow.py` (semilla 12) 8/8 con cada herramienta, por el driver oficial y el puente:

  | Herramienta | Posición | Error al llegar | Apertura medida |
  |---|---|---|---|
  | tijera_poda | xy 0,60 0,05, giro 180 | 0,34 mm | −0,0075 |
  | tijera_fruta | — | 0,31 mm | −0,0082 |
  | recolector | 0,60 0,0, giro 0 | 0,22 mm | −0,0059 |
  | rociador | 0,60 0,0, giro 180 | 0,12 mm | −0,0059 |
  | hoz | 0,60 0,0, giro 0 | 0,22 mm | −0,0061 |

  La celda corrió a ~0,47 veces el tiempo real.

## 2. Evaluador de políticas en la celda

Archivos nuevos en `tools/sim/celda_xarm5/`:

- `evaluar.sh`: punto de entrada (copia los archivos a `/tmp/celda`, se niega si ya corre una celda, un grabador o un evaluador, lanza el
  servidor de la política en `visuomotor_ros2` y copia los resultados a `experiments/celda_xarm5/evaluaciones/<nombre>/`).
- `evaluar_politica.py`: corre dentro de Isaac. Modos `preparar` (posiciones fijas) y `evaluar` (reanudable: salta los ids ya hechos).
- `celda_sesion.py`: la misma puesta en marcha que `record_demos.py` (app, escenario, articulación, puente, callbacks), en un módulo.
  `record_demos.py` **no** lo usa todavía: migrarlo exige comparar antes y después grabando, y grabar no está autorizado.
- `politica_servidor.py`: carga el checkpoint con `load_policy` de `tools/xarm5/replay_policy_offline.py` (ruta de la Jetson) o una
  política quieta, y responde por un socket local.
- `evaluacion_params.yaml`: escenarios, elevaciones, semillas y tiempos.

Ejecución como en la Jetson: 5 pasos DDIM, 3 acciones por inferencia, imagen 256 con `INTER_AREA`, estado 8D como en el dataset,
cuaternión normalizado, binarizador de la garra del puente (umbral −0,001; `--umbral-garra` para sensibilidad) y auto-stop 0,60 × 5. No
guarda episodios: solo `intentos.csv`, `intentos.jsonl`, `resumen.json`, `evaluacion.json` (sha del mundo y de las posiciones, política,
parámetros) y una imagen final por intento en `imagenes/` (**ignorada en git**: muestra la tijera escaneada, sin licencia confirmada).

Uso:

```bash
tools/sim/celda_xarm5/evaluar.sh preparar <posiciones.json> [--semilla N --semilla-ambiente M]
tools/sim/celda_xarm5/evaluar.sh experto <posiciones.json> <nombre>
tools/sim/celda_xarm5/evaluar.sh quieta  <posiciones.json> <nombre> [--solo 0,10,20]
tools/sim/celda_xarm5/evaluar.sh modelo  <posiciones.json> <nombre> <checkpoint>
```

### Comprobación

- **Experto como política perfecta, 200 posiciones** (`evaluaciones/experto_campo_v1/`, `intentos.csv` sha
  `5bdd2976…2fc2`): **197/200 (98,5 %)**, 200 válidos. Por herramienta: hoz 40/40, recolector 40/40, tijera_fruta 40/40, rociador 39/40,
  tijera_poda 38/40. En los éxitos, mediana del cierre 6,8 s, término 8,5 s, error xy al cerrar 0,03 mm (máx. 0,58), subida 39,8 mm
  (mín. 31,1). ~24 s de reloj por intento (12,6 s simulados): 79 min en total.
  - Fallos (física o posición, no del evaluador): ids 25 y 28 (`tijera_poda|exterior|baja`), cerró en el punto y la tijera resbaló al
    subir (0 mm); id 130 (`rociador|mesa_real|elevada`), error 31 de la caja (colisión) a los 4,1 s de la aproximación. Se dejan en el
    juego; cada informe dará el techo del experto (diseño, §9).
  - La prueba corta (`evaluaciones/prueba_experto_3/`, 3/3) repetida da resultados idénticos: la evaluación es determinista.
- **Política quieta, 20 intentos (ids 0, 10, …, 190)** (`evaluaciones/quieta_v1/`): ver §2.1.

### 2.1 Política quieta

**0/20 (0 %)**, 20 válidos, 0/4 por herramienta. Los 20 terminan por el tiempo máximo (30 s simulados, ~63 s de reloj) con «no cerró»:
done máximo 0,0, subida 0 mm. El canal del servidor funciona y no se cuenta un éxito sin hacer nada.

## 3. Diseño de la evaluación simulada (fijado antes de ver resultados)

`docs/plans/plan_evaluacion_simulada_5_herramientas.md`: 5 herramientas × 2 ambientes × 2 alturas = 20 celdas × 10 = 200 intentos
pareados por modelo; éxito = la herramienta sube con la garra (≥ 30 mm) ∧ la política paró sola ∧ sin error de la caja; Wilson,
McNemar exacto con Holm, selección de época con un segundo juego.

- `evaluacion_sim_v1/posiciones.json` (semilla 20261230, ambientes 700000–700199): `200f87ab73ac80e7ada8a6d8a1aa6be273ac905c9ea21d679cc56b96e2fd2a4b`.
- `evaluacion_sim_v1_b/posiciones.json` (semilla 20261231, ambientes 710000–710199; sin mirar hasta elegir la época):
  `60fe30184d6b2fcff5c1a81c7b19560976f5e3b5db6fd8b05d0c285845487864`.

## 4. ¿El entrenamiento aprende acercar → cerrar → terminar?

`tests/test_cierre_garra_sintetico.py`, 8/8 (zarr sintético de 4 episodios, sin entrenar): `relative_ee` no toca las dims 7:9, el orden
acercar → cerrar → terminar se conserva, el done empieza ≥ 10 cuadros después del cierre, el copy-padding final queda cerrado y con done,
min_max lleva las dims a ±1 y vuelve, `actions_to_absolute` deja 7:9 intactas, el umbral del binarizador coincide con el del puente y un
paso de entrenamiento con 9D da pérdida finita.

```bash
docker exec -w /ros visuomotor_ros2 python3 -m pytest tests/test_cierre_garra_sintetico.py -q
```

**Hallazgo (para decidir el usuario):** la garra se cierra cuando la acción baja de −0,001, el 10 % de su recorrido (0 … −0,01). Con la
normalización min_max, ±0,2 de ruido normalizado son ±0,001 crudos: un modelo ruidoso puede cerrar antes de llegar. No se cambió
(`xarm5_real_params.yaml` está prohibido); el evaluador mide la sensibilidad con `--umbral-garra -0.005`.

**Comando de entrenamiento propuesto** (cuando existan las demos):

```bash
tools/xarm5/freeze_training_set.sh demonstrations_sim_v1_xarm5
TRAIN_TMUX_SESSION=train_sim tools/train_with_monitor.sh train_sim_v1_relative_ee_e150 -- \
  --root /ros/datasets/demonstrations_sim_v1_xarm5_<fecha>.zarr --epoch 150 --batch_size 64 --num_workers 6 \
  --prefetch_factor 2 --max_rss_gb 12 --save_every 5 --eval_every 5 --plot_freq 0 --val_ratio 0.1 \
  --action_representation relative_ee --color_jitter
```

Duración estimada en la 4090: ~500 demos × ~220 cuadros ≈ 110 mil ventanas ≈ 1550 pasos por época a ~19 pasos/s (medido en el
escritorio con R0_5a) → 80–140 s por época → **150 épocas en ~3,5–6 h**. `evaluation.py` mide el F1 del done pero no el momento del
cierre; eso lo cubre el evaluador en la celda.

## 5. Recolector por simetría (opcional)

Pendiente. Las dos pasadas (`2026-12-30_200718_01_cara1`, `2026-12-30_203407_03_cara3`) y `union.json` están en
`datasets/scans/recolector/` (SHA OK), pero `casco.py` no tiene opción de simetría: es trabajo de diseño nuevo, no una corrida.

## 6. Paquetes recibidos (`croc_inbox/2026-12-30_noche/`)

| Carpeta | Contenido | SHA | Estado |
|---|---|---|---|
| `mundo/` | `celda_xarm5_2026-12-30.tar.gz`, `modelos_escaneados_2026-12-30.tar` | 2/2 | el mundo, instalado; los modelos, sin extraer (chocarían con `tijera_poda/union.json`) |
| `recolector/` | `recolector_crudo.tar` | 1/1 | extraído en `datasets/scans/recolector/` |
| `crudos/` | `crudo_{hoz,rociador,tijera_poda,tijera_fruta}.tar` | 4/4 | sin extraer (6,5 GB) |

Nada se borró (ni `send_rest_2026-12-22`, ni `inventory_2026-12-22`, ni los respaldos).
