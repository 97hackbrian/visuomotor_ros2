# Refinado del escaneo desde las sesiones del programa de captura (2026-12-30, practicas-Disc)

Herramienta: `tools/scan/refine/refine.py` (guía en `docs/escaneo_3d/README.md`, sección 4). Imagen `visuomotor_scan:v2`,
que agrega usd-core a la de F5. Corre en la RTX 4090.

## Datos

Tijera sintética de 211 × 84 × 17,7 mm con la pieza de unión. Cada cara son 160 vistas de Isaac con ruido de D435i
(profundidad en pasos de 1 mm), escaneadas con `scan_capture.py --replay`.

- **Sin taco:** la cara 2 va volteada, girada de 20° a −35° y corrida 1 cm (`refinado_sin_taco.json`).
- **Con taco:** lo mismo, más un taco de 35 × 35 × 40 mm bajo la herramienta, corrido 3 cm en la cara 1 y −4 cm en la cara 2
  (`refinado_taco.json`, `capture_isaac.py --taco 0.04`).

Las imágenes no van a git: la licencia del modelo de la tijera no está confirmada.

## Resultados contra la malla exacta (marco del tablero de la cara 1)

| | Sin taco | Con taco |
|---|---|---|
| Precisión, mediana / p95 | 0,104 / 0,66 mm | 0,095 / 0,48 mm |
| Completitud, mediana / p95 | 0,137 / 3,26 mm | 0,140 / 3,09 mm |
| Malla exacta a < 1 mm | 84,8 % | 85,2 % |
| Cotas (largo / ancho / espesor) | −0,36 / −0,06 / −0,15 mm | −0,13 / −0,21 / −0,21 mm |
| Vértices tallados (aire) / placa | 2 438 / 274 | 45 895 / 370 |
| Tiempo, GPU | 0,7 min, 0,9 GiB | 0,9 min, 0,7 GiB |

**Lectura:**
- Con una sola cara, la completitud era del 76,6 %. Con las dos, el 85 % de la malla exacta queda a menos de 1 mm. Lo que falta
  son las superficies internas del resorte y las caras ocultas entre las hojas.
- La talla quita el taco entero: la p95 de la precisión no sube con él.
- La malla visual pasa por un Taubin de 10 iteraciones; contra la malla exacta queda igual (0,093 / 0,48 mm).

## En Isaac Sim 6.0 (`check_usd_isaac.py`)

`herramienta.usda` se soltó desde 5 cm sobre un piso:
- Cuerpo rígido con 0,245 kg.
- Colisión `convexDecomposition`.
- Se apoya con la base en z = 0,0000 m y queda quieta (0,0 mm en el último segundo).
- `punto_de_sujecion` presente, con un agarre de prueba de dos dedos de 28,1 mm. Los dedos caen a 1,0–1,7 mm de la malla.
- Con RTX se ve con su textura.

## Fallas encontradas y corregidas

1. **Rasterizado del atlas:** `fillConvexPoly` dejaba grietas entre triángulos; ahora se rasteriza en la GPU con medio texel
   de margen.
2. **Islas pegadas:** xatlas las empacaba sin separación y el color de una sangraba en otra. Ahora van con 4 texeles de margen.
3. **Astillas de cubos marchantes:** xatlas les daba islas propias de área nula, que salían como puntos en la textura. Se
   corrigió fundiendo los vértices a menos de 0,15 mm y diezmando al 70 %.
4. **Bordes de silueta:** con la pose 0,3 mm corrida, el borde toma el fondo. Ahora se excluyen los píxeles con un salto de
   profundidad mayor de 2 mm en una ventana de 5 × 5.
5. **Texeles sin foto buena:** se rellenan con el promedio de sus vecinos pintados, y solo si no queda otra con el color de la TSDF.

## Splat (`splat.py`, `splat_taco.json`)

En las 18 tomas de prueba (1 de cada 10, fuera del entrenamiento):
- IoU de la silueta 0,95 (mín. 0,91).
- PSNR dentro de la silueta 20,7 dB.
- Opacidad mediana 0,9999, también en los píxeles oscuros de la herramienta (18 de 18 tomas): no quedan zonas negras huecas.
- 113 mil gaussianas, 1,7 min, 3,7 GiB de GPU.

Dos correcciones hicieron falta:
1. Se ignoran los píxeles donde algo tapa la herramienta (el taco) y la placa de la pieza proyectada. Si no, el splat pintaba
   manchas del taco y de la pieza. La IoU pasó de 0,89 a 0,95.
2. Se quitó el reinicio de opacidad al final del entrenamiento.

## Color (`color_cal.py`, `inject_tint.py`)

La D435i tiñe la imagen según la posición: centro cian (R/G 0,85) y bordes rosados. Medido por la portátil en 302 fotos reales.

**Prueba.** Inyecté un tinte provisional parecido en las fotos sintéticas: R/G 0,85 en el centro y 1,49 en las esquinas. Las
mismas pasadas se refinaron con y sin corrección. El color de la textura se comparó cara a cara (101 mil caras con área real)
contra el refinado de las fotos sin tinte.

| | ΔE76 mediana / p95 | Δab mediana / p95 | R/G mediano (ref. 1,00) |
|---|---|---|---|
| Con tinte, sin corrección | 7,1 / 11,3 | 6,4 / 10,1 | 0,90 |
| Con tinte, corregido | 1,0 / 2,4 | 0,0 / 1,4 | 1,00 |

- **Ajuste:** residuo del blanco 0,8 %; el tablero cubrió el 81 % de la imagen.
- **Sin tinte:** el ajuste sale neutro (R/G 1,00 en el centro y en los bordes).

**Con los coeficientes reales de la D435i** (302 fotos de la portátil, `inject_tint.py --coef camara_real.json`):
- La ganancia se evalúa solo dentro de |u| ≤ 0,8 y |v| ≤ 0,6. Por encima va el tinte fijo del rojo de 0,955.
- R/G inyectado: 0,884 en el centro y 1,03 en las esquinas.
- El ajuste lo recupera: 0,883 en el centro y 1,015 en los bordes, con residuo 0,9 %.

| | ΔE76 mediana / p95 | Δab mediana / p95 | R/G mediano (ref. 1,00) |
|---|---|---|---|
| Tinte real, sin corrección | 4,3 / 8,6 | 4,1 / 7,6 | 0,94 |
| Tinte real, corregido | 0,0 / 2,4 | 0,0 / 1,4 | 1,00 |
- **Material:** `ior` 1,2 (reflejo de 0,8 % en vez de 4 %): la foto ya trae el reflejo.
- **Isaac:** `check_usd_isaac.py` y `capture_isaac.py` usan la curva lineal (`/rtx/post/tonemap/op = 1`), como la celda.
  `capture_isaac.py` reinicia DLSS 3 cuadros tras cada salto de cámara. En una captura de prueba de 12 vistas no se ve rastro
  de la vista anterior.

## Falta

- Quedan puntos oscuros leves en las empuñaduras.
- La cámara real.
