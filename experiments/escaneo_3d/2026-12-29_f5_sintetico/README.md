# F5: escaneo con datos sintéticos (practicas-Disc, 2026-12-29)

Prueba del refinado del escaneo antes de tener la D435i: una herramienta con geometría exacta, capturada en Isaac como
la capturaría la cámara, reconstruida y medida contra su malla. Scripts y Dockerfile: `tools/scan/sintetico/`.
Los datos (1,3 GB) quedan en `/mnt/datadrive/hackbrian/f5_scan/data/` y no van a git.

## Captura

- Objeto: `others/Pruning_shears/scene.usdc` de robo_imitate (tijera de poda, escala 0,0003 como en `new_world_3.usda`).
  Mide 211 × 84 × 17,7 mm y está acostada en el centro del ChArUco A3 (`charuco_board.yaml`: DICT_5X5_100, 9 × 7, 36/27 mm).
- 300 tomas en 3 vueltas, con elevación de 25°, 45° y 70° (± 3°), a 28–40 cm, apuntando con ± 15 mm y un giro de ± 6°.
  Render RTPT con dos lámparas difusas y cielo (`capture_isaac.py`).
- Color 1920 × 1080 y profundidad 1280 × 720 alineada, con los mismos intrínsecos escalados.
- Degradación D435i (`simulate_d435i.py`):
  - color: desenfoque de movimiento de 0 a 4 px, ruido de 2 DN y JPEG 92;
  - profundidad: σ = 0,3 mm · (z/0,28)², cuantización de 0,1 mm, huecos en bordes y estructuras finas, y 1 % de huecos al azar.
  - Medido sobre la herramienta: 0,46 mm RMS y 18 % de huecos (p90 21 %). La D435i real tiene 9 % (p90 18 %): la
    sintética es más dura.
- Poses de la cámara con el tablero (`charuco_poses.py`, detectBoard + solvePnP), que es lo que se tendrá en la captura real:
  298 de 300 tomas. Error frente a las exactas: 0,27 mm de mediana y 0,46 mm p95; 0,03° de mediana y 0,07° p95.
- Partición: 30 tomas de prueba (una de cada 10) y 268 de entrenamiento.

## Resultados

Superficie en mm. La completitud se calcula solo sobre la parte visible (77 % de la malla exacta). La cara apoyada en
el tablero no la ve ninguna toma: sin ese filtro, el p95 sube a 5–6 mm.

| | A: TSDF (Open3D, vóxel 0,6 mm) | B: 2DGS (gsplat) + profundidad |
|---|---|---|
| Precisión malla → exacta, mediana / p95 | **0,15 / 0,82** | 0,17 / 0,95 |
| Completitud visible, mediana / p95 | **0,16 / 1,05** | 0,20 / 1,81 |
| Parte visible a < 1 mm | **94 %** | 87 % |
| Error en largo / ancho / espesor | +0,38 / −0,09 / +0,06 | +0,54 / −0,20 / +0,04 |
| IoU de la silueta de la malla (30 tomas de prueba), mediana (mín.) | **0,976 (0,971)** | 0,963 (0,953) |
| IoU de la silueta del splat, mediana (mín.) | — | 0,968 (0,961) |
| PSNR en la silueta, mediana (mín.) | 18,8 dB (12,6), colores de vértice | **23,4 dB (13,3)**, splat |
| Tiempo | 0,75 min | 1,8 min (5000 iteraciones) |
| VRAM pico | (CPU) | 5,5 GiB (torch) |

Meta ≤ 1 mm e IoU ≥ 0,97:
- **A la cumple:** mediana, p95 de precisión y cotas bajo 1 mm, e IoU 0,976. Solo el p95 de completitud queda en 1,05 mm.
- **B queda cerca:** las cotas y la mediana están bajo 1 mm; el IoU es 0,963 en la malla y 0,968 en el splat.

**Decisión: la forma la da la malla TSDF y la apariencia el splat (2DGS).** El splat se ve mejor (+4,6 dB) pero no mide
mejor que la fusión directa de la profundidad.

## Lo que no funcionó (para no repetirlo)

- **Afinado de poses (`--pose_opt 1`):** empeoró las poses del tablero de 0,27 a 0,62 mm. Las poses del ChArUco ya
  bastan: queda apagado por defecto.
- **2DGS con 15 000 iteraciones:** divergía.
  - gsplat 1.5.3 devuelve `surf_normals` sin la dimensión de cámara: `[H, W, 3]` y no `[1, H, W, 3]`. Corregido en la
    pérdida de normales.
  - Con `scene_scale = 1` la poda por tamaño solo actúa sobre más de 10 cm y se apaga al terminar la densificación:
    algunas gaussianas crecieron hasta 1,7 m. Ahora `scene_scale = 0.3` y tope de 5 mm por splat.
  - Aun estable, más iteraciones dejan flotantes (p95 de 21 mm a 15 000 iteraciones). Con 5000 iteraciones, densificación
    hasta la 3000 y pérdida de profundidad sobre la profundidad esperada (no la mediana), sale la tabla de arriba.

## Sombra del splat en RTX (Isaac 6.0)

Un splat no proyecta sombra. Una malla con `primvars:hideForCamera = true` en la misma posición se la da, y la cámara
no la ve (`test_sombra_proxy.py`, `resultado_sombra_proxy.json`). Píxeles oscuros junto a cada objeto (umbral: 0,75 × suelo):

| Caso | Píxeles en sombra (de 636) |
|---|---|
| Splat solo | 73 |
| Splat + malla oculta | 478 |
| Malla visible (control) | 502 |
| Malla oculta sola | 483, y no aparece en la imagen |

Así, cada herramienta puede ir como splat (lo que ve la cámara) más su malla TSDF oculta (sombra y colisión). Falta
comprobar si la malla oculta aparece en los anotadores de profundidad y segmentación de replicator.

## Licencias

- PyTorch: BSD-3.
- gsplat 1.5.3: Apache-2.0.
- Open3D 0.19: MIT.
- OpenCV: Apache-2.0.
- trimesh y xatlas: MIT.
- numpy y scipy: BSD.
- imageio: BSD-2.
- plyfile: GPL-3.0; solo está instalado, los scripts no lo usan.
- Imagen base `nvidia/cuda:12.8.1-cudnn-devel`: licencia de NVIDIA (Deep Learning Container License).

Todas permiten el uso académico. El modelo de la tijera viene de Sketchfab (texturas `Scene_-_Root_*`), con licencia sin
anotar en robo_imitate: no publicar renders suyos hasta confirmarla.

## Pendiente

- Textura 4K proyectada sobre la malla TSDF: hoy lleva color por vértice, de ahí el PSNR de 18,8 dB.
- Masa, colisión y USD en metros.
- Probar con datos reales de la D435i.
