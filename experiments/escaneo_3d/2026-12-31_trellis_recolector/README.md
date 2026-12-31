# TRELLIS contra el escaneo, en el recolector (2026-12-31, escritorio, RTX 4090)

Pregunta: ¿mejora la forma del recolector un modelo generativo de imagen a 3D, alimentado con fotos reales de la sesión de escaneo? El
recolector se probó primero porque su jaula de ventanas es la parte más difícil del escaneo. La regla acordada era no seguir con las otras
cuatro herramientas si TRELLIS no superaba a la malla vigente.

**Resultado: no la supera. Se queda la lámina (`refinado_v3`) y no se sigue con las otras herramientas.**

## Modelo y licencias

| Componente | Licencia | Uso |
|---|---|---|
| TRELLIS, código, commit `193e050` | MIT | sí |
| `microsoft/TRELLIS-image-large`, pesos, revisión `25e0d31` | MIT | sí, descargado en `/mnt/datadrive/hackbrian/modelos_cache/trellis` |
| DINOv2 `dinov2_vitl14_reg` | Apache-2.0 | sí (condición de imagen) |
| FlexiCubes modificado (`815e075`) | Apache-2.0 | sí (extracción de la malla) |
| `diffoctreerast`, `mip-splatting`, `diff-gaussian-rasterization` | Inria, solo investigación | no instalados: solo se pide la malla |
| `nvdiffrast`, `kaolin` | NVIDIA | no instalados. De kaolin, FlexiCubes solo usa `check_tensor`, una comprobación de forma, y aquí lo reemplaza una función vacía |
| `plyfile` | GPL-3.0 | no instalado. Solo lo usan las gaussianas; se reemplaza por un módulo vacío |
| `rembg` | MIT, con modelo u2net | no instalado. Las fotos ya traen alfa |

Descartados antes de empezar:
- **Hunyuan3D-Omni:** su licencia prohíbe usar las salidas para mejorar otros modelos (5(b)) y excluye la UE, el Reino Unido y Corea del Sur (5(c)).
- **TRELLIS.2:** necesita DINOv3 (licencia propia con cláusulas ITAR) y RMBG-2.0 (CC BY-NC 4.0).

Imagen: `tools/scan/trellis/Dockerfile` (`visuomotor_trellis:v1`, 9 GB). Script: `tools/scan/trellis/trellis_forma.py`, en tres pasos: `fotos`,
`generar` y `medir`.

## Qué se hizo

**Entrada** (elegidas con los marcos de `refinado_v2`; las tomas y las apartadas son las mismas con v3): 3 fotos de ENTRENAMIENTO, nunca apartadas, elegidas lo más separadas posible (91°–170° entre las vistas): `cara3` 11, `cara1` 154 y
`cara3` 32. Llevan el color corregido y la silueta de color como alfa, con las ventanas transparentes y sin motas sueltas.

Dos variantes, cada una con 3 semillas (0, 1 y 2), multiimagen `stochastic`:
- **escaneo:** la ocupación, una grilla de 64³ con vóxeles de 3,18 mm (7028 ocupados), sale del modelo vigente (`refinado_v3/malla.ply`, la
  lámina) en su marco y con escala uniforme. TRELLIS genera el detalle dentro de esos vóxeles, condicionado por las fotos, y la malla vuelve al
  marco de la herramienta con la misma escala, sin registro. Comprobación: el ICP solo corrige 0,1 mm y una escala de 1,0003.
- **solo fotos:** `run_multi_image`. Se registra al modelo vigente con escala UNIFORME más ICP desde 24 giros, y se mide además la escala por
  eje que la ajustaría mejor.

Tiempo: 12 min en total, contando la descarga de DINOv2; ~2–4 s por malla y 15,4 GiB de GPU de pico.

**Medidas**, contra `refinado_v3` y en las mismas 53 tomas apartadas que el splat (lista en `fotos.json`):
- IoU contra la silueta de color de la foto.
- Distancia donde se vio bien: puntos del modelo vigente a menos de 1 mm de la profundidad medida (93 % del modelo).
- Caja exterior.
- Zona de 35 mm alrededor del punto de sujeción.
- Zonas en el marco de la herramienta: cuello x < −65 mm, cúpula −65..−30, barras −30..55, dientes > 55, gancho x < −40 con y < −30.

## Resultado

Las tres primeras filas son el modelo vigente (`refinado_v3`), la malla anterior y la malla del splat; las demás son TRELLIS.

| | IoU foto, mediana (mín) | Bien visto, mediana / p95 (mm) | Caja (mm) | Sujeción, mediana / p95 (mm) | Escala por eje |
|---|---|---|---|---|---|
| **Lámina `refinado_v3` (vigente)** | **0,888 (0,789)** | — | 203,4 × 94,6 × 80,6 | — | — |
| `refinado_v2` (malla anterior) | 0,874 (0,789) | | 204,8 × 94,5 × 83,6 | | |
| escaneo s0 | 0,876 (0,786) | 0,22 / 0,82 | 203,2 × 92,3 × 79,9 | 0,24 / 1,04 | 1,001 / 1,000 / 0,999 |
| escaneo s1 | 0,875 (0,791) | 0,21 / 0,82 | 203,3 × 93,3 × 79,8 | 0,23 / 1,07 | 1,001 / 0,999 / 1,000 |
| escaneo s2 | 0,872 (0,793) | 0,21 / 0,80 | 202,5 × 93,6 × 80,1 | 0,26 / 1,07 | 1,002 / 0,998 / 1,002 |
| solo fotos s0 | 0,636 (0,564) | 1,51 / 7,07 | 210,0 × 80,6 × 123,9 | 1,29 / 3,96 | 1,000 / 1,054 / **0,831** |
| solo fotos s1 | 0,665 (0,572) | 1,40 / 6,33 | 208,8 × 87,5 × 99,1 | 1,22 / 4,60 | 1,000 / 1,108 / **0,859** |
| solo fotos s2 | 0,186 (0,042) | 35,5 / 71,9 | 93,1 × 73,1 × 39,2 | 35,8 / 54,5 | registro fallido |

Calibre: 205 × 100 × 75 mm.

En la variante escaneo, la distancia por zona (vigente → TRELLIS, mediana / p95, en mm) es:

| Zona | Distancia |
|---|---|
| cuello | 0,33–0,38 / 1,2–1,3 |
| cúpula | 0,17–0,19 / 0,60–0,66 |
| barras | 0,23–0,27 / 0,85–0,93 |
| dientes | 0,16–0,17 / 0,61–0,63 |
| gancho | 0,14–0,17 / 0,44–0,51 |

**Control del gancho:** la variante escaneo no lo mueve (p95 ≤ 0,51 mm, por debajo de 1,5). La de solo fotos sí: de TRELLIS al modelo hay
p95 de 13,8–16,2 mm.

**Criterios de aceptación:**
- **Variante escaneo: falla 3 de 4.** Pasa «bien visto» (mediana ≤ 0,5 y p95 ≤ 1,5 mm). Falla la IoU (0,872–0,876 contra 0,888), la zona de
  sujeción (p95 de 1,0–1,1 mm, cuando el límite es 0,3) y la caja a 1 mm en dos de las tres semillas (ancho 92,3–93,6 contra 94,6).
- **Solo fotos: falla todos.** Además, para encajar necesitaría estirar el ancho un 5–11 % y aplastar el alto un 14–17 %: TRELLIS inventa
  proporciones. La semilla 2 sale con otra forma y no se puede registrar.

## Lectura

- **Escaneo:** reproduce la ocupación que se le da, a ~0,2 mm, y la suaviza (lámina `lamina_escaneo.jpg`). Las fotos no le aportan
  información nueva: las ventanas y las barras son las de la lámina, con los bordes más redondeados, y la silueta empeora 1,2–1,6 puntos.
  En las zonas con detalle fino (cuello y sujeción), el suavizado se aleja más de 1 mm.
- **Solo fotos:** con 3 fotos de una jaula calada, TRELLIS no reconstruye la geometría. Inventa barras que no existen, cierra ventanas y cambia
  las proporciones (lámina `lamina_fotos.jpg`).
- **Lo que aporta el escaneo:** todo lo que la variante escaneo tiene de correcto viene de la ocupación medida. La comparación entre las dos
  variantes mide cuánto aporta el escaneo, y la respuesta es que todo.

## Archivos

- **Código (git):**
  - `tools/scan/trellis/Dockerfile`
  - `tools/scan/trellis/trellis_forma.py`
  - `tools/scan/refine/comparar_mallas.py`: dos modelos texturizados contra las mismas tomas apartadas. Con él se midió la lámina contra v2:
    IoU 0,874 → 0,889, mejor en 44 de 53 tomas, y PSNR en la zona común 22,12 → 22,55 dB, mejor en 51 de 53.
- **Fuera de git** (`datasets/scans_2026-12-31/recolector/trellis_v1/`):
  - `fotos/` (entradas), `fotos.json` (con las 53 tomas apartadas), `generacion.json` y `medicion.json`;
  - las mallas `*_s{0,1,2}.ply` y `*_marco.ply`;
  - las láminas `lamina_escaneo.jpg` y `lamina_fotos.jpg`: foto apartada | modelo vigente | TRELLIS | diferencia de 0 a 3 mm.
- **Fuera de git** (`datasets/scans_2026-12-31/recolector/comparacion_v2_v3/`): la comparación v2 contra v3.

Comandos:

```bash
R=datasets/scans_2026-12-31
docker run --rm --gpus all --cpus 8 -v "$PWD":/ros -w /ros visuomotor_scan:v2 python tools/scan/trellis/trellis_forma.py fotos $R/recolector --refinado $R/recolector/refinado_v3 --out $R/recolector/trellis_v1
docker run --rm --gpus all --cpus 8 -v "$PWD":/ros -v /mnt/datadrive/hackbrian/modelos_cache/trellis:/cache -w /ros visuomotor_trellis:v1 python tools/scan/trellis/trellis_forma.py generar $R/recolector --refinado $R/recolector/refinado_v3 --out $R/recolector/trellis_v1
docker run --rm --gpus all --cpus 8 -v "$PWD":/ros -w /ros visuomotor_scan:v2 python tools/scan/trellis/trellis_forma.py medir $R/recolector --refinado $R/recolector/refinado_v3 --out $R/recolector/trellis_v1 --verificar-marco --zonas '<JSON de zonas>'
```
