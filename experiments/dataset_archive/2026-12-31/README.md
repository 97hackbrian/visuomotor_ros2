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
