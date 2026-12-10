# Videos de `datasets/` al disco WD (2026-12-10)

Pedido del usuario: mover a `/mnt/wdc/backup_bc/videos/` todos los `.mp4` de la carpeta `datasets/` del repo y dejar
registro. Ninguno estaba en git y ningún documento ni script apunta a un archivo concreto. Los scripts que los
generan (`tools/visualize_dataset.py`, `visualize_zarr.py`) siguen escribiendo los nuevos en `datasets/`.

## Qué se movió

113 archivos, 185 032 911 bytes (0,19 GB), fechados entre el 2026-09-29 y el 2026-11-02:

- 80 en la raíz de `datasets/`, sobre todo `demonstrations_v<N>_episode_<M>.mp4`: videos de episodios de los datasets
  de simulación.
- 33 en `datasets/visualizations_v8/` y sus subcarpetas (`last_20_episodes_891_910/`, `sample_*`).

En el disco conservan la ruta relativa a `datasets/`, porque hay 3 nombres repetidos en carpetas distintas. Ejemplo:
`datasets/visualizations_v8/sample_80_batch1/x.mp4` → `/mnt/wdc/backup_bc/videos/visualizations_v8/sample_80_batch1/x.mp4`.
Las carpetas de origen quedaron con sus demás archivos; ninguna quedó vacía.

## Método y verificación

Por archivo:
1. sha256 del original;
2. copia con la fecha original (`cp --preserve=timestamps`) y `fsync`;
3. sha256 y tamaño de la copia.

El original se borró solo si los dos coincidían: 113/113, 0 con problema.

Límite: la relectura pasa por la caché de ntfs-3g. Para comprobar el disco mismo, remontarlo y correr:

```bash
cd /mnt/wdc/backup_bc/videos && awk -F'\t' 'NR>1{print $5"  "substr($2, length("/mnt/wdc/backup_bc/videos/")+1)}' MANIFIESTO.tsv | sha256sum -c --quiet
```

## Archivos de este registro

- `MANIFIESTO.tsv`: origen, destino, bytes, fecha de modificación, sha256 y estado de cada archivo. Hay una copia en
  el disco: `/mnt/wdc/backup_bc/videos/MANIFIESTO.tsv`.
- `move.log`: registro de la corrida.

## Para recuperarlos

```bash
cd /mnt/wdc/backup_bc/videos && cp -r --preserve=timestamps --parents $(awk -F'\t' 'NR>1{print substr($2, length("/mnt/wdc/backup_bc/videos/")+1)}' MANIFIESTO.tsv) <repo>/datasets/
```
