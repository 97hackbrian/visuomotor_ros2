# Archivo al disco WD (2026-12-06)

Pedido del usuario: llevar al disco externo WD lo que no es importante ni se usa ahora (datasets y modelos antiguos),
sin perder información y cuidando el espacio. Destino: `/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-06/`
(NTFS, `/dev/sda1`). Registro completo: `archive.log` de esta carpeta. El original se borró SOLO si su copia coincidía.

## Método y verificación
- **Carpetas con pocos archivos o pocos miles** (modelos y datasets de prueba): `rsync -rt` + `sha256sum -c` de cada
  archivo contra un manifiesto hecho del original, más la cantidad de archivos.
- **Zarr con cientos de miles de archivos:** UN `.tar` sin comprimir. NTFS va a ~40 archivos/s con archivos chicos, y
  el tar escribe en secuencia. Se relee el tar DESDE EL DISCO y se compara el sha256 de cada miembro con el manifiesto
  del original (`<item>.SHA256SUMS`, junto al tar).
- **`demonstrations_v7_done_fixed.zarr`:** su respaldo completo ya existía en `/mnt/wdc/backup_bc/respaldo/`, verificado
  archivo por archivo el 2026-11-22. El local no cambió desde entonces. El 2026-12-06 se comprobó:
  - cantidad de archivos del respaldo = manifiesto (1 252 394);
  - sha256 de todos los metadatos + 20 000 archivos al azar (22 669), en el disco y en el local;
  - la lista quedó en `respaldo/demonstrations_v7_done_fixed.zarr.sample_2026-12-06.SHA256SUMS`.

  Después se borró la copia local.

## Qué se movió y por qué

| Qué | Tamaño | Forma | Motivo |
|---|---|---|---|
| `datasets/demonstrations_test_headless_v1/v2`, `_test_speed02_4eps`, `_test_frameskip_v1`, `accel_speedup_test`, `test_verify_rt2`, `demonstrations_headless_10ep`, `headless_test_5ep`, `test_headless_5eps`, `headless_test_1ep`, `headless_clock_test_1ep` | 2,5 GB | carpetas | pruebas de la simulación headless (nov. 2026) |
| `datasets/demonstrations_real_v2/v5/v6.zarr` y `visualizations_real_v2/` | 2,1 GB | carpetas | pruebas tempranas de la recolección a mano; ningún modelo las usó |
| `datasets/demonstrations_real_v7_xarm5.zarr` | 3,9 GB | carpeta | conversor v1, SUPERADO («no entrenar con», AGENTS §6.21) |
| `datasets/demonstrations_v8.zarr` (simulación, 1000 episodios) | 45 GB | tar | entrenó `train_v8_*`; la simulación no se usa ahora |
| `datasets/demonstrations_real_v8_xarm5_2026-11-27_geom.zarr` | 5,2 GB | tar | lote de nubes que solo usaron las pruebas `smoke_f0` |
| `datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06_geom.zarr` | 8,9 GB | tar | lote de nubes del armado anterior; ningún entrenamiento lo usó (T1 no usa 5a) |
| `datasets/demonstrations_v7_done_fixed.zarr` (simulación) | 59 GB | ya estaba en `respaldo/` | entrenó `train_500_dataV7_fixed`; la simulación no se usa ahora |
| `visuomotor_core/outputs/`: `train_20/50/100/500`, `train_300_dataV3`, `train_400_dataV4`, `train_500_dataV7`, `train_502_dataV5`, `train_500_dataV7_fixed`, `dppo_v7_rl_finetuned`, `train_v8_300data`, `train_v8_continuous_convergence`, `train_v8_convergence_study`, `pilot_comparison`, `benchmark_comparison`, `pilot_real_v7x5v2_absolute_e40`, `pilot_real_v7x5v2_relative_ee_e40` | 15 GB | carpetas | modelos de simulación y pilotos de v7 |

**Fuera del repo:** `/home/hackbrian/Documents/ACC_Development` → `/mnt/wdc/backup_bc/ACC_Development.tar`.
- Tamaño: 16,7 GB.
- Verificado: 64 914 archivos, 1 064 symlinks y 16 145 carpetas.
- Queda una nota con el comando para restaurar en `Documents/ACC_Development_MOVIDO_AL_DISCO_WD.txt`.

**Se quedan en el PC:**
- los crudos: v7, v8, v9, `raw_bags/` y `raw_freedrive/`;
- las copias congeladas que entrenaron modelos;
- `v7_xarm5_v2`, que además es la referencia de los armados;
- los derivados vigentes y `v7_xarm5_v3`;
- `vio_frames/` (caché de DROID y profundidad para rearmar) y `vio_bags/` (paper);
- los modelos `train_real_v8x5_relative_ee_e400` (época 125 desplegada), `train_real_v7x5v2_relative_ee_e300` (v7 desplegado), T1, T3 y las pruebas `smoke_*`.

## Agregado el 2026-12-10: datasets de simulación que estaban en la raíz de `backup_bc`

Pedido del usuario: completar y ordenar este archivo. Siete datasets de simulación estaban sueltos en
`/mnt/wdc/backup_bc/` desde el 2026-11-02, sin registro en el repo. Se movieron a `datasets/` de este archivo.

| Dataset | Episodios | Entradas en la carpeta |
|---|---|---|
| `demonstrations.zarr` | 500 | 501 |
| `demonstrations_v2.zarr` | 207 | 208 |
| `demonstrations_v3.zarr` | 300 | 301 |
| `demonstrations_v4.zarr` | 350 | 351 |
| `demonstrations_v5.zarr` | 502 | 503 |
| `demonstrations_v6.zarr` | 304 | 305 |
| `demonstrations_v7.zarr` | 667 | 668 |

- **Método:** renombrado dentro del mismo disco (`os.rename`), sin copiar ni reescribir datos. Cada carpeta tenía la
  misma cantidad de entradas antes y después, y el origen quedó vacío. Registro en `archive.log`.
- **Copia única:** ninguno está en el PC. AGENTS §2.3 nombra `demonstrations_v7.zarr` como ejemplo de crudo, y hoy
  solo existe aquí.
- **Sin manifiesto sha256,** a diferencia del resto del archivo: hacerlo exige leer millones de archivos chicos desde
  NTFS. Restaurar con `rsync -rt $A/datasets/<dataset>.zarr datasets/`.

## Restaurar
```bash
A=/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-06
rsync -rt $A/datasets/<carpeta> datasets/                  # luego: (cd datasets && sha256sum -c --quiet $A/datasets/<carpeta>.SHA256SUMS)
tar -xf $A/datasets/<dataset>.zarr.tar -C datasets/        # los tar conservan permisos
rsync -rt $A/outputs/<corrida> visuomotor_core/outputs/
rsync -rt /mnt/wdc/backup_bc/respaldo/demonstrations_v7_done_fixed.zarr datasets/
```

## Consecuencias
- `visuomotor_ros2/config/policy_params.yaml` (inferencia en simulación: `train_v8_continuous_convergence`) y
  `rl_training_params.yaml` (`train_500_dataV7_fixed` → `dppo_v7_rl_finetuned`) apuntan a corridas archivadas.
  Restaurarlas antes de usar la simulación.
- La ruta por defecto de `tools/verify_dataset_frequency.py` (`demonstrations_headless_10ep.zarr`) y los comandos de
  simulación de AGENTS §7 (3, 7, 8, 11 y 12) nombran datos archivados.
- Espacio: el PC pasó de 25 GB libres (98 %) a 211 GB; el disco WD quedó con 193 GB libres.
