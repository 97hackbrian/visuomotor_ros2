# Programa de captura del escaneo: pruebas con datos sintéticos (2026-12-30, practicas-Disc)

Programa: `tools/scan/capture/` (guía en `docs/escaneo_3d/README.md`, sección 5). Imagen `visuomotor_scan_capture:v1`
(`tools/scan/capture/Dockerfile`), Open3D 0.19 con CUDA, RTX 4090. Datos: la captura sintética de F5
(`experiments/escaneo_3d/2026-12-29_f5_sintetico/`), tijera de 211 × 84 × 17,7 mm sobre el ChArUco, D435i simulada. Las
imágenes no van a git (licencia del modelo sin confirmar).

## 1. Profundidad en pasos de 1 mm (como entrega realsense-ros)

El F5 usó pasos de 0,1 mm. Con 1 mm, la TSDF de refinado (vóxel de 0,6 mm, `f5_tsdf_profundidad_1mm.json`) **no empeora**:

| | Pasos de 0,1 mm (F5) | Pasos de 1 mm |
|---|---|---|
| Precisión, mediana / p95 | 0,146 / 0,82 mm | 0,148 / 0,88 mm |
| Completitud visible, mediana / p95 | 0,157 / 1,049 mm | 0,156 / 1,044 mm |
| Cotas largo / ancho / espesor | +0,38 / −0,09 / +0,06 mm | +0,42 / −0,08 / +0,06 mm |
| IoU de silueta (mediana) | 0,976 | 0,976 |

No hace falta pyrealsense2 con unidades más finas.

## 2. TSDF en vivo con el programa (`--replay`, 300 vistas, profundidad de 1 mm)

`replay_1mm.json`: 212 tomas clave, cobertura del 96 %. Contra la malla exacta: 0,18 mm de mediana (p95 2,1, por la base
del tablero y los bordes) y cotas +0,54 / −0,06 / −0,37 mm. Vóxel de 1 mm en CUDA.

Rendimiento:
- 9,4 ms por cuadro (p95 60) y 27 ms por integración.
- La GPU sube 3,6 GB sobre el inicio. El VoxelBlockGrid reserva 40 000 bloques y no crece; con tres pasadas seguidas
  tampoco sube, porque cada pasada libera la anterior.
- En la RTX 4060 de 8 GB cabe, sin Isaac abierto.

## 3. Corrección de la escala de la profundidad

Con la profundidad multiplicada por 1/0,986 (`replay_1mm_escala0986.json`), el ajuste contra el plano del tablero da un factor
de 1,0134 (el real es 1,0142), con un residuo de 0,53 mm. La superficie y las cotas salen iguales que sin inyectar.

## 4. Unión de las dos caras con la pieza de dos lados

**Montaje:**
- Segunda captura de Isaac (`capture_isaac.py --pieza`, 160 vistas por cara).
- Placa de 40 × 40 × 3,2 mm con un ArUco 6X6 de 30 mm por lado, sujeta al costado de la tijera.
- Cara 2: el conjunto se volteó 180° sobre su eje largo, se giró de 20° a −35° y se corrió 1 cm.

**Pose de la pieza:** con las esquinas solas (IPPE), el error era de 1–6 mm por toma, casi todo en profundidad. El programa
ajusta el plano de la placa con la profundidad medida dentro del marcador y lleva a ese plano las esquinas. Con eso el error
queda en 0,22–0,58 mm por toma, y la mediana de cada pasada tiene 0,3 mm de dispersión.

**Resultado** (`union_caras.json`):

| | Error de la unión, mediana / p95 / máx | Giro | Espesor (exacto 17,67) |
|---|---|---|---|
| Pieza sola | 0,17 / 0,23 / 0,26 mm | 0,10° | 17,96 mm (+0,29) |
| Pieza + ICP | 0,43 / 1,53 / 1,74 mm | 0,90° | 19,00 mm (+1,33) |

El ICP empeora la unión porque las dos caras casi no se solapan, así que queda apagado por defecto (`--icp-max-mm 0`).
El espesor de la pieza se mide con calibre en la real.

Con el replay corto (40 vistas por cara, el que se manda a la portátil): 19–23 tomas clave por cara, unión de 0,28 mm y espesor
+0,32 mm.

## 5. Interfaz

Probada sin pantalla, con la ventana simulada. Se mostraron 120 cuadros, se marcó un punto de sujeción con dos clics (64,3 mm)
y se pasó a la segunda cara con [N]. La vista previa de la TSDF se dibuja (nube con z-buffer). Dos fallas corregidas: la vista
previa con la TSDF vacía y la comprobación de los clics.

## Falta (con la cámara real)

- Que se pierdan cuadros de 1920 × 1080 por DDS (opción `--qos reliable`).
- La distorsión del color: hoy se usa K sin distorsión.
- Fijar la exposición por parámetros del driver: los tipos se leen del nodo.
- El refinado desde una sesión real, con el recorte de la pieza y del taco.
