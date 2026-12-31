# Limpieza de `/home` (2026-12-31)

Pedido del usuario: los respaldos de Isaac Sim, al disco WD; borrar con precaución lo que ya no sirve; pasar al WD los datos de odometría y **dejar intactos aquí todos los modelos T y los
datasets con que se entrenaron**.

## Se quedan en este equipo (no tocar)

- `visuomotor_core/outputs/train_real_v8v9fd_*` (familia T) y los demás modelos entrenados.
- `datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06.zarr` (T1) y `…_2026-12-06b.zarr` (las demás T; según el `training_meta.json` de cada corrida), con sus `_episodes.csv` y
  `_val_episodes.json`.
- `datasets/demonstrations_real_v8v9fd_xarm5_geom.zarr`: el lote de nubes de ese dataset (469 episodios, uno a uno con la 06b). Las T con supervisión geométrica lo usaron en el
  escritorio, congelado con el nombre `…_06b_geom.zarr`. Otra copia: `/mnt/wdc/backup_bc/train_dec_v1/2_geom_v8v9fd.tar`.

## Al disco WD (`/mnt/wdc/backup_bc/`)

| Qué | Dónde | Comprobación |
|---|---|---|
| `~/Documents/isaac_respaldos` (mundo del Lite 6 y primer paquete de la celda), 1,7 GB | `isaac_respaldos/` | sha256 de los 216 archivos, leídos del disco |
| Paquetes de la celda que se pasaron al escritorio, 0,45 GB | `isaac_respaldos/paquetes_celda/` | sha256 de 42 archivos |
| `celda_xarm5_antes_del_escaneo.usda` | `isaac_respaldos/` | sha256 |
| Imagen del contenedor de Isaac de la portátil, 23 GB | `isaac_respaldos/isaac-sim-celda_2026-12-31.tar.zst` | sha256 y lectura completa. `zstd -dc … \| docker load` |
| `datasets/vio_bags` (18 archivos, 5,5 GB): bags de la medición de odometría contra el xArm5 | `visuomotor_ros2_archivo_2026-12-31/vio_bags.tar` | comparado con el original archivo por archivo, leyendo del disco (`tar -d`); `SHA256SUMS` |
| `datasets/vio_frames` (562 273 archivos, 28 GB): cuadros sacados de esos bags y de las demos v8 y v9 (caché de DROID-SLAM) | `visuomotor_ros2_archivo_2026-12-31/vio_frames.tar` | ídem |

La copia local de `vio_bags` y `vio_frames` se borró después de esa comprobación (34 GB). Los bags crudos de las demostraciones (`datasets/raw_bags/`) siguen aquí. Para volver a usarlos
(rehacer un dataset v8/v9 con `make_v8_training_set.sh`, o los experimentos de odometría):

```bash
W=/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-31
(cd $W && sha256sum -c SHA256SUMS)
tar -C datasets -xf $W/vio_bags.tar
tar -C datasets -xf $W/vio_frames.tar                                         # todo, o solo una parte: … vio_frames/demonstrations_real_v8
```

## Borrado, con el visto bueno del usuario

| Qué | Por qué | Antes de borrar |
|---|---|---|
| `robo_imitate/xarm_bringup/isaac/demos_prueba` (3,9 GB) | 105 demostraciones de ensayo del grabador (2026-12-30), con la tijera provisoria; ningún dataset las usó | lista en `demos_prueba_lista.txt` |
| `log/build_*` (5,5 GB) | registros de `colcon build`; quedan los dos últimos y unos pocos de `root` | solo había `.log` |
| `robo_imitate/…/headless_autorun.py.bak_*` | copias de trabajo | iguales a las del respaldo en el WD |
| Imágenes Docker `visuomotor_orbslam3:v1` y `visuomotor_open3d:0.18` | la comparación de odometría terminó en noviembre | ningún contenedor las usaba; se rehacen con sus Dockerfile (`docker/README.md`) |
| Contenedor de Isaac anterior (agosto de 2026, 32 GB en `/`) | su contenido es la imagen `isaac-sim-celda:2026-12-31`, de donde salió el contenedor actual | mismas listas de archivos en `/opt/ros`, `/isaac-sim/husky`, `/isaac-sim/.local/share`, `/etc` y `/root/.ros`, y ninguno de los 36 790 archivos de Python falta; la imagen, comprobada en el WD |

Docker guarda en `/`, no en `/home`.
