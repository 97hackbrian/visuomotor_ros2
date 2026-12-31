# Splat con las fotos reales de las cinco herramientas (2026-12-31, escritorio, RTX 4090)

Pregunta: ¿sirve un splat 2DGS hecho con las fotos reales como referencia, o para corregir la forma o la textura de los modelos actuales? El splat no
es lo que ve el robot: lleva la luz de la sesión de escaneo pegada.

Modelos comparados (copias en `datasets/scans_2026-12-31/`, fuera de git; los de `datasets/scans/` no se tocaron): `tijera_poda/refinado_v9`,
`tijera_fruta/refinado_v4`, `recolector/refinado_v2`, `rociador/refinado_v2` y `hoz/refinado_v2`, con los crudos de `croc_inbox/2026-12-30_noche/`.

## Corrección previa de `splat.py`: la profundidad no estaba en la cámara de color

Las imágenes de profundidad están en su propia cámara, corrida ~0,6° y ~2 mm respecto de la de color (`correccion/extrinseca.json`,
`T_color_profundidad`). `refine.py` lo aplica (`T_board_cam @ T_cd`), pero `splat.py` usaba la profundidad como si fuera de la cámara de color.
Consecuencias en el rociador:

| | sin la extrínseca | con la extrínseca |
|---|---|---|
| profundidad medida − malla, mediana | −3,5 a −5,6 mm | −1,5 a 0,0 mm |
| píxeles de la herramienta tomados como «tapados» (descartados) | 62–89 % | 11–24 % |
| IoU del splat contra la máscara de la malla (la medida de `splat.py`) | 0,47 | 0,86 |

**Esto invalida cualquier splat anterior hecho con datos reales.** Con los sintéticos no se notaba: las pasadas de Isaac no tienen
`correccion/extrinseca.json` (solo lo escribe `board_fit.py`, que corre con la cámara real), así que allí `T_cd` es la identidad.

`splat.py` ahora:
- reproyecta la profundidad a la cámara de color (`profundidad_color`, con el punto más cercano por píxel y las grietas de un píxel rellenadas);
- separa la carga de las tomas (`cargar_tomas`), que comparte con `comparar_splat.py`;
- tiene `--out`;
- busca las pasadas por nombre en la carpeta de la herramienta;
- tiene `--ocluye-mm`, el umbral para tomar un píxel como tapado. El valor por defecto sigue en 3 mm, pero con el ruido de ±3–4 mm de la D435i
  real descartaba ~30 % del rociador, así que aquí se usó 10.

## Cómo se midió (`tools/scan/refine/comparar_splat.py`)

`splat.py` mide su IoU contra la máscara de la malla, que es justo lo que el splat aprendió: contra la malla daría 100 %. Aquí el splat y la malla
actual con su textura (`visual.obj` + `textura.png`, dibujada por trazado de rayos con las mismas cámaras) se miden contra una silueta sacada de la
FOTO, en las tomas apartadas (1 de cada 10: 5, 15, 25…).

Silueta de la foto:
- Recolector: por color, la herramienta entera (`color_mask` con el `contorno` de `herramientas.yaml`, como en `casco.py`).
- Las demás: por profundidad. Cuenta como herramienta lo que está más de 3 mm por encima del tablero y no más abajo que el punto más bajo de la
  herramienta, dentro de su caja agrandada 3 cm. Sin profundidad, el píxel no cuenta.

**Fiabilidad de la silueta por profundidad:**
- **Rociador (parado, sin taco): fiable.**
- **Tijeras y hoz: NO fiable.** Los tacos donde apoyan quedan por encima del punto más bajo de la herramienta y entran en la silueta; además, el metal
  y la madera dejan huecos sin profundidad.
- Recuerdo en las partes de color parejo: tijera de fruta 0,996, tijera de poda 0,83 y hoz 0,35.
- Por eso, en esas tres solo valen el PSNR en la zona común (foto ∩ splat ∩ malla) y la IoU del splat contra la malla. La IoU contra la foto queda
  en la tabla solo como referencia.

Números por toma apartada:
- IoU contra la foto.
- PSNR dentro de la silueta de la foto (cada modelo sobre blanco), que mezcla color y silueta.
- PSNR en la zona común, que compara solo el color.
- PSNR del splat sin el término que depende del ángulo (armónicos de grado 0): sin los brillos.
- Nitidez: energía del gradiente de la imagen dibujada sobre la de la foto, en la zona común (1 = igual de nítida que la foto).

## Resultado (medianas en las tomas apartadas)

| Herramienta | Tomas | Silueta de la foto | IoU splat | IoU malla | IoU splat vs malla | PSNR común splat | splat sin brillos | malla | Nitidez splat / malla |
|---|---|---|---|---|---|---|---|---|---|
| Rociador | 42 | profundidad (fiable) | 0,913 | **0,926** | 0,889 | **26,4** | 21,2 | 24,4 | 0,88 / 0,73 |
| Recolector | 53 | color | 0,690 | **0,874** | 0,704 | **22,5** | 20,4 | 22,0 | 0,78 / 1,12 |
| Tijera de poda | 48 | profundidad (no fiable) | (0,767) | (0,727) | 0,869 | **18,6** | 16,7 | 17,9 | 0,53 / 0,90 |
| Tijera de fruta | 62 | profundidad (no fiable) | (0,670) | (0,568) | 0,672 | **18,0** | 16,4 | 16,8 | 0,45 / 0,85 |
| Hoz | 53 | profundidad (no fiable) | (0,611) | (0,625) | 0,907 | **21,9** | 19,0 | 17,2 | 0,90 / 0,95 |

PSNR en dB. Entre paréntesis, IoU con una silueta no fiable.

**Por qué el splat pinta mejor:**
- Su ventaja de color sale del brillo que depende del ángulo, no de una textura más nítida. Sin ese término (grado 0), el splat queda por debajo
  de la malla en cuatro de cinco herramientas: rociador −3,2 dB, recolector −1,6, tijera de poda −1,2 y tijera de fruta −0,4.
- El splat también es más borroso que la malla, salvo en el rociador: nitidez 0,45–0,90 frente a 0,73–1,12.
- Ese brillo no se puede pasar a una textura difusa. Para la simulación no aporta: la luz de la celda es otra.
- **Hoz, la excepción:** aun sin brillos, el splat gana 1,8 dB (19,0 contra 17,2). Es lo único que apunta a que su textura actual se puede mejorar
  (la hoja metálica).

**Forma:**
- **Recolector:** el splat no sirve para la forma. Rellena las ventanas de la jaula con una bruma (IoU 0,69 contra 0,87 de la malla).
- **Rociador:** el contorno de la malla es mejor que el del splat (0,926 contra 0,913). El splat tiene «pelusa» en el mango negro.

## Malla sacada del splat (profundidades fundidas, TSDF de 0,6 mm, 150 tomas de entrenamiento)

| Herramienta | splat → malla actual, mediana / p95 (mm) | malla actual → splat (mm) | Caja de la malla del splat (mm) | Caja de la malla actual (mm) | Calibre (mm) |
|---|---|---|---|---|---|
| Rociador | 0,78 / 23,8 | 0,59 / 13,2 | 231,9 × 142,7 × 260,9 | 231,4 × 124,1 × 259,5 | 250 × 230 × 125 |
| Recolector | 2,26 / 20,9 | 2,91 / 13,1 | 206,1 × 126,8 × 81,4 | 204,8 × 94,5 × 83,6 | 205 × 100 × 75 |
| Tijera de poda | 0,89 / 10,5 | 0,77 / 6,4 | 183,1 × 144,2 × 43,1 | 183,3 × 143,0 × 20,5 | 200 (diagonal) × 140 × 18 |
| Tijera de fruta | 1,46 / 11,8 | 0,91 / 5,0 | 178,7 × 144,1 × 31,8 | 179,3 × 135,5 × 20,9 | 175 × 115 × 16 |
| Hoz | 0,47 / 2,2 | 0,50 / 2,1 | 335,0 × 155,0 × 27,7 | 328,3 × 158,1 × 28,7 | 305 × 190 × 25 |

(El calibre del rociador está en otros ejes: 250 de alto, 230 y 125.)

- Donde coinciden, la malla del splat está a 0,5–0,9 mm de la actual (mediana).
- Pero engorda donde la herramienta es delgada o tiene huecos: la tijera de poda pasa de 20 a 43 mm de espesor, la de fruta de 21 a 32 mm, y la
  jaula del recolector de 94 a 127 mm de ancho.
- No acerca las cotas al calibre en ninguna herramienta.
- **No sirve para corregir la forma.** En la hoz coincide con la actual (0,47 / 2,2 mm): la confirma, pero no la mejora.

## Conclusión

- **Como referencia de color de la sesión de escaneo, sí.** Reproduce las fotos apartadas mejor que la malla (+0,5 a +4,7 dB). La razón es que
  guarda los brillos de esa luz, así que como textura de la simulación no aporta.
- **Para corregir la forma, no.** Su contorno es peor que el de la malla donde se puede medir bien (rociador y recolector), y su malla engorda las
  partes delgadas.
- **Única pista útil:** la textura de la hoz, que se podría mejorar sin usar el splat (por ejemplo, repasando el registro de la foto sobre la hoja).

## Archivos

- **Código (git):**
  - `tools/scan/refine/splat.py`: corregido como se explica arriba.
  - `tools/scan/refine/comparar_splat.py`: nuevo.
- **Fuera de git** (modelos, renders y fotos), en `datasets/scans_2026-12-31/<herramienta>/splat_real/`:
  - `splat_herramienta.ply`, `splat.json` y `revision_splat.jpg`;
  - `comparacion/comparacion.json`, con los números por toma;
  - `comparacion/lamina.jpg`: foto con su silueta | splat | malla actual, en tres tomas apartadas;
  - `comparacion/malla_splat.ply`.
- Se conservan también los splats del rociador de las pruebas previas: `splat_real_sin_extrinseca`, `splat_real_grietas` y `splat_real_ocluye3`.
- Tiempos: splat de 3,9–4,9 min y 8,6–12,8 GiB de GPU por herramienta; comparación de ~3 min. Todo en `visuomotor_scan:v2` con `--cpus 8`, una
  cosa a la vez.

Comandos:

```bash
R=datasets/scans_2026-12-31
docker run --rm --gpus all --cpus 8 -v "$PWD":/ros -w /ros visuomotor_scan:v2 python tools/scan/refine/splat.py $R/hoz --refinado $R/hoz/refinado_v2 --ocluye-mm 10 --out $R/hoz/splat_real
docker run --rm --gpus all --cpus 8 -v "$PWD":/ros -w /ros visuomotor_scan:v2 python tools/scan/refine/comparar_splat.py $R/hoz --refinado $R/hoz/refinado_v2 --splat $R/hoz/splat_real --out $R/hoz/splat_real/comparacion
```
