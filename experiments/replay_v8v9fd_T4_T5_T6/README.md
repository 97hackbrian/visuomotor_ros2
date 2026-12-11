# Reproducción offline de T4, T6 y T5 en las 48 demos de prueba (ruta de la Jetson)

Dataset: `datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr` (v9 corregida). Demos: la lista común de validación (`_2026-12-06_val_episodes.json`): 23 v8, 20 v9 y 5 Free-Drive. Parámetros: `deploy/jetson/config/jetson_policy_params.yaml` (auto-stop 0,60 × 5). Mismo criterio pre-registrado que en `experiments/replay_v8v9fd_T1_T3/README.md`: menos fallas (`sin parar + prematuras > 1 s`), luego menor error de parada mediano, y desempate (`< 1 mm`) por menor p90 y menor error de comando medio.

**Alcance (solo offline):** T4, T5 y T6 (y sus épocas 40) **NO se han probado en el robot**. El xArm5 y la Jetson estuvieron apagados durante todo este proceso (entrenamientos, reproducciones offline y archivado); todo resultado aquí es offline (*teacher forcing* en las 48 demos de prueba, 3 semillas). Para probarlos en el robot hay que extraer los checkpoints `epoch_40` desde los `.tar` de `/mnt/wdc/backup_bc/train_dec_v1/runs/` (las salidas locales se borraron).

## Resultados (48 demos, semilla 0; error de parada: mediana [IC 95 % bootstrap] y mediana donde para)

| Modelo y época | Fallas | Tardías (> 1 s) | Error de parada todas (mm) | Error si para (mm) | p90 (mm) | Error de comando (mm) | Validación: ADE / FDE / F1 |
|---|---|---|---|---|---|---|---|
| T4 e30 | 10 (2 sin parar, 8 prematuras) | 8 | 18.3 [10.4-20.0] | 18.3 | 32.3 | 9.3 | 9.52 / 16.42 / 0.798 |
| **T4 e40 (ganadora)** | **10 (2 sin parar, 8 prematuras)** | **8** | **17.1 [10.7-19.9]** | **17.7** | **31.3** | **9.3** | **9.35 / 16.17 / 0.806** |
| T4 e50 | 13 (4 sin parar, 9 prematuras) | 6 | 14.7 [8.7-19.9] | 17.7 | 31.4 | 9.4 | 9.30 / 16.08 / 0.801 |
| T4 e60 | 12 (3 sin parar, 9 prematuras) | 7 | 13.6 [8.8-18.8] | 16.1 | 31.6 | 9.5 | 9.28 / 16.05 / 0.801 |
| T4 e70 | 12 (3 sin parar, 9 prematuras) | 8 | 14.0 [9.2-19.9] | 14.9 | 32.5 | 9.5 | 9.23 / 15.99 / 0.806 |
| T4 e80 | 13 (4 sin parar, 9 prematuras) | 6 | 14.1 [9.4-19.9] | 17.6 | 30.0 | 9.5 | 9.14 / 15.86 / 0.804 |
| T4 e120 | 13 (5 sin parar, 8 prematuras) | 4 | 14.3 [9.8-18.9] | 16.2 | 30.0 | 9.6 | 9.16 / 15.94 / 0.803 |
| T6 e30 | 11 (3 sin parar, 8 prematuras) | 6 | 16.9 [11.0-20.8] | 18.5 | 34.7 | 9.3 | 9.52 / 16.42 / 0.793 |
| **T6 e40 (ganadora)** | **11 (4 sin parar, 7 prematuras)** | **7** | **14.6 [10.8-19.5]** | **16.0** | **30.4** | **9.3** | **9.45 / 16.31 / 0.805** |
| T6 e50 | 12 (5 sin parar, 7 prematuras) | 5 | 12.3 [10.3-19.6] | 15.2 | 31.1 | 9.4 | 9.37 / 16.20 / 0.809 |
| T6 e60 | 12 (5 sin parar, 7 prematuras) | 4 | 12.4 [9.8-19.5] | 16.3 | 29.7 | 9.5 | 9.36 / 16.18 / 0.816 |
| T6 e70 | 12 (5 sin parar, 7 prematuras) | 4 | 12.9 [9.8-21.2] | 18.1 | 30.6 | 9.5 | 9.33 / 16.14 / 0.818 |
| T6 e80 | 12 (5 sin parar, 7 prematuras) | 4 | 12.6 [9.7-19.6] | 17.9 | 31.2 | 9.5 | 9.26 / 16.02 / 0.817 |
| T6 e100 | 13 (6 sin parar, 7 prematuras) | 4 | 13.0 [10.4-19.6] | 18.0 | 31.5 | 9.6 | 9.22 / 16.00 / 0.814 |
| T6 e130 | 13 (6 sin parar, 7 prematuras) | 3 | 12.9 [10.0-19.3] | 16.2 | 30.4 | 9.6 | 9.19 / 15.93 / 0.817 |
| T6 e150 | 13 (6 sin parar, 7 prematuras) | 3 | 12.8 [10.0-19.3] | 15.4 | 28.8 | 9.7 | 9.20 / 15.92 / 0.818 |
| T5 e30 | 12 (3 sin parar, 9 prematuras) | 7 | 16.9 [9.8-20.2] | 18.7 | 34.8 | 9.5 | 9.60 / 16.54 / 0.789 |
| **T5 e40 (ganadora)** | **12 (3 sin parar, 9 prematuras)** | **7** | **16.5 [11.2-19.0]** | **16.9** | **34.8** | **9.5** | **9.51 / 16.39 / 0.791** |
| T5 e50 | 12 (4 sin parar, 8 prematuras) | 8 | 16.7 [9.3-21.2] | 18.2 | 33.2 | 9.6 | 9.42 / 16.27 / 0.791 |
| T5 e60 | 12 (4 sin parar, 8 prematuras) | 8 | 16.6 [9.8-19.3] | 17.9 | 33.4 | 9.6 | 9.33 / 16.12 / 0.791 |
| T5 e100 | 13 (4 sin parar, 9 prematuras) | 8 | 16.5 [9.6-18.9] | 17.5 | 34.3 | 9.6 | 9.21 / 15.93 / 0.779 |
| *T1 e35 (ref.)* | *9 (2 sin parar, 7 prematuras)* | *8* | *17.8 [13.8-19.5]* | *17.9* | *32.8* | *9.5* | *9.52 / 16.47 / 0.802* |
| *T3 e35 (ref.)* | *10 (3 sin parar, 7 prematuras)* | *6* | *14.1 [9.1-19.4]* | *16.7* | *28.0* | *9.4* | *9.50 / 16.42 / 0.804* |
| *e125 (v8, ref.)* | *18 (10 sin parar, 8 prematuras)* | *4* | *17.0 [11.1-20.3]* | *-* | *34.2* | *10.7* | *-* |

## Por fuente (épocas ganadoras vs. T1/T3 e35): fallas / tardías / error de parada donde para (mm)

| Grupo (n) | T4 e40 | T6 e40 | T5 e40 | T1 e35 *(todas)* | T3 e35 *(todas)* |
|---|---|---|---|---|---|
| fd (5) | 3 / 1 / 16.6 | 2 / 0 / 14.4 | 3 / 0 / 16.5 | 3 / 0 / 19.2 | 3 / 1 / 19.3 |
| v8 (23) | 4 / 6 / 17.3 | 5 / 6 / 17.0 | 5 / 6 / 18.2 | 4 / 5 / 16.4 | 4 / 5 / 9.9 |
| v9 (20) | 3 / 1 / 18.2 | 4 / 1 / 16.4 | 4 / 1 / 16.9 | 2 / 3 / 17.9 | 3 / 0 / 15.9 |

## Por clase de altura (épocas ganadoras): fallas / tardías / error de parada donde para (mm)

| Grupo (n) | T4 e40 | T6 e40 | T5 e40 |
|---|---|---|---|
| alta (>20) (15) | 3 / 1 / 18.8 | 4 / 1 / 16.6 | 4 / 0 / 18.7 |
| media (12-20) (5) | 2 / 0 / 19.9 | 1 / 0 / 15.5 | 2 / 1 / 19.8 |
| baja (4-12) (4) | 0 / 0 / 14.8 | 0 / 0 / 10.1 | 0 / 0 / 10.0 |
| mesa (<4 cm) (24) | 5 / 6 / 16.7 | 6 / 6 / 19.2 | 6 / 6 / 17.4 |

## Época ganadora con 3 semillas del ruido de la difusión

| Modelo, época y semilla | Fallas | Sin parar (v9) | Prematuras | Tardías | Error de parada si para: mediana / p90 (mm) |
|---|---|---|---|---|---|
| T4 e40 s0 | 10 | 2 (1) | 8 | 8 | 17.7 / 31.4 |
| T4 e40 s1 | 11 | 3 (1) | 8 | 8 | 16.4 / 35.6 |
| T4 e40 s2 | 11 | 2 (1) | 9 | 8 | 16.1 / 32.4 |
| T6 e40 s0 | 11 | 4 (1) | 7 | 7 | 16.0 / 30.4 |
| T6 e40 s1 | 12 | 4 (1) | 8 | 5 | 15.0 / 34.4 |
| T6 e40 s2 | 13 | 6 (1) | 7 | 3 | 18.2 / 30.8 |
| T5 e40 s0 | 12 | 3 (1) | 9 | 7 | 16.9 / 34.8 |
| T5 e40 s1 | 11 | 2 (0) | 9 | 8 | 13.4 / 39.7 |
| T5 e40 s2 | 15 | 5 (1) | 10 | 6 | 19.0 / 37.8 |

## Lectura

- **Época 40 gana en T4, T6 y T5** (la más cercana a la 35 con `--save_every 10`). Aunque en T6 el `done F1` por ventana aislada sube hasta `0.818–0.819` entre las épocas 70 y 150, esa ganancia viene de mayor precisión (`0.81 → 0.86`) con menor recall (`0.80 → 0.78`), lo que en la racha exigida por la Jetson (`0.60 × 5` pasos consecutivos) aumenta las demos sin parar de 4 a 5–6.
- **T4 e40 (R0, estado completo)** empata en la práctica con **T3 e35 (R2, dropout de z)**: 10–11 fallas en 3 semillas y 19 de 20 paradas en v9.
- **T6 e40 (R2 + 5b, nube egocéntrica)** para también en 19 de 20 demos v9 y reduce fallas/error en Free-Drive (`2` fallas, `14.4 mm`) y en alturas baja/media (`10.1` y `15.5 mm`), pero no reduce el total de fallas en *teacher forcing* (11–13 frente a 9–12 de T1/T3/T4).
- **T5 e40 (R1 + 5b, sin estado + nube)** presenta más fallas y mayor varianza entre semillas (11–15 fallas) que T1 e35 (9–11 fallas).
