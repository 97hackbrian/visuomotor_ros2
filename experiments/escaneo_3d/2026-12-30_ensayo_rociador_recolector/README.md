# Ensayo del escaneo del rociador y del recolector (2026-12-30, simulación, escritorio)

El usuario escanea estas dos herramientas después de la tijera de poda, y ninguna es plana. El rociador se escanea parado. El
recolector es una canasta calada. Las dos se armaron en Isaac Sim con formas simples, sin fotos ni modelos bajados. La geometría está en `tools/scan/sintetico/herramientas_simples.py`.

- **Rociador:**
  - botella de 13 cm de diámetro y 19 cm de alto, con hombro, cuello y bomba negros;
  - pico a un lado y mango al otro: 215 × 130 × 275 mm;
  - pieza de unión como aleta en el costado de la botella, bajo el pico.
- **Recolector:**
  - canasta de 18 × 12 × 12 cm hecha de barras de 6 mm cada 2 cm, con la boca abierta;
  - tubo de 25 mm en la base: 267 × 120 × 120 mm;
  - aleta horizontal en un costado.

El tablero y la pieza llevan las texturas de las hojas que se imprimen. El recorrido es el de `video_escaneo.py`: 78 paradas en
vueltas a 22°, 42°, 62° y 80°, a la distancia de `herramientas.yaml`. Cada caso pasó por `scan_capture.py` (replay sin ventana, con
`--tool`), `check_scan.py`, `refine.py` y `check_usd_isaac.py`.

## Resultado

Error contra la malla exacta sin caras internas (`malla_exacta.py`). Las cotas son las del modelo en su marco.

| Caso | Pasadas | Mediana / p95 (mm) | Superficie a < 1 mm | Cotas (mm) | Refinado |
|---|---|---|---|---|---|
| Rociador, 2 caras | parado + acostado completo | 0,13 / 0,56 | 99,6 % | 215,0 × 130,9 × 275,7 | 2,6 min |
| Rociador, cara 2 parcial | parado + acostado, solo las 27 paradas del lado de la base | 0,11 / 0,32 | 99,7 % | 214,9 × 130,3 × 275,5 | 2,2 min |
| Rociador, 1 cara | parado, base cerrada con un plano | 0,08 / 0,22 | 98,0 % | 214,9 × 130,1 × 274,9 | 2,1 min |
| Recolector, 2 caras | sobre el taco, dada vuelta | 0,09 / 0,32 | 99,9 % | 267,5 × 121,0 × 120,5 | 3,7 min |

- **Restos:** en ningún caso quedó en el modelo algo de la mesa, el tablero, el taco ni la placa (0 puntos a más de 2 mm de la
  malla exacta).
- **Rociador de una cara:** no ve la parte de abajo del brazo ni del pico (el 15 % de las superficies que miran hacia abajo, el 2 %
  del total).
- **Unión de las caras:** 0,15 a 0,31 mm de dispersión de la pose de la pieza.
- **Isaac Sim:** con `check_usd_isaac.py`, los tres modelos caen y quedan quietos (0,0 mm de movimiento en el último segundo).
  Ninguno tiene `punto_de_sujecion`: en la simulación no se marcan los clics.
- **Tiempos:**
  - captura en Isaac de las dos caras: 75 s (rociador) y 78 s (recolector);
  - `scan_capture.py`: ~30 s por cara;
  - pico de GPU del refinado: 1,4–1,5 GiB.

### En cuántas de las 78 paradas se ven el tablero y la pieza

El tablero cuenta con su pose aceptada: 4 marcadores enteros o más y una desviación esperada de 0,6 mm o menos en el punto de mira.

| Pasada | Tablero | Pieza | Los dos |
|---|---|---|---|
| Rociador parado | 78 | 39 | 39 |
| Rociador acostado | 68 | 51 | 46 |
| Rociador acostado, solo la base | 24 de 27 | 18 de 27 | 17 de 27 |
| Recolector, cara 1 | 72 | 37 | 34 |
| Recolector, cara 2 | 76 | 36 | 36 |

`check_scan.py` dio LISTO en los cuatro casos: el de una cara con `--una-cara` y el parcial con `--parcial b_parcial`.

## Lo que falló en `refine.py` y cómo quedó

1. **Marco de una herramienta parada:**
   - antes, z era siempre el eje de menor varianza; en el rociador parado, ese eje queda acostado;
   - ahora, si ese eje se aparta más de 25° de la vertical de la primera cara, z es esa vertical y x es el eje largo en el plano
     horizontal.
2. **Sección casi cuadrada (no se esperaba):**
   - en el recolector (12 × 12 cm), el eje de menor varianza giraba al azar alrededor del largo y las cotas salían
     268 × 138 × 139 mm;
   - con dos ejes menores parecidos (varianza < 1,5 veces la del menor) también vale la vertical: 267,5 × 121,0 × 120,5;
   - la tijera de poda no cambia: relación 23,6 y el mismo marco, comprobado.
3. **Volumen de trabajo:** llegaba a 25 cm de alto. Ahora sale de `altura_max_m` de `herramientas.yaml` más 2 cm (38 cm para el
   rociador). `--roi` sigue mandando si se da.
4. **Una sola cara, sin segunda pasada:**
   - la unión ya se saltaba, pero la base quedaba abierta;
   - `--cerrar-base auto` (una sola pasada con color) baja cada borde abierto que está a menos de 6 mm del fondo hasta un plano y lo
     tapa (corte de orejas, sin bibliotecas nuevas);
   - parada y sin taco, el plano es el del tablero; sin eso, la base quedaba 1,3 mm alta, porque el recorte del tablero deja el borde
     medido 1,5 mm arriba.
5. **Segunda cara parcial:** funcionó sin cambios (unión con 26 tomas de la pieza).
6. **Falta de memoria en la textura del recolector:**
   - el rasterizado del atlas iba en trozos fijos de 20 000 triángulos, y con triángulos grandes en UV pedía 2 GiB más que los 23,5
     de la RTX 4090;
   - ahora los trozos tienen como mucho ~2·10⁷ texeles candidatos.
7. **Colores:** cerrar la base borraba los colores por vértice de `malla.ply` (no la textura); corregido.

Dos defectos que no son del refinado:

- **Malla exacta del ensayo:** la primera versión traía las tapas internas, por ejemplo entre la botella y el hombro. Ahí la
  completitud del rociador daba 21 % a más de 1 mm; quitándolas, 0,5 %.
- **`check_usd_isaac.py`:** su cámara fija encuadra mal una herramienta alta (en la imagen del rociador solo se ve la botella).

## Propuesta para la guía (`docs/escaneo_3d/guia/guia_escaneo.tex`; no se editó)

1. **Rociador: parado completo, y después acostado solo del lado de la base** (unas 25 paradas, con la pieza a la vista en por lo
   menos 10).
   - Da lo mismo que dos caras completas (99,7 % frente a 99,6 %) en la mitad del tiempo.
   - Ve la base y la parte de abajo del brazo y del pico.
   - Si no se puede acostar, basta parado: la base se cierra sola con un plano.
   - Lo que se pierde es la cara de abajo del pico y del brazo.
2. **Aleta del rociador:** con la aleta vertical en el costado, cada lado de la pieza se ve desde media vuelta (39 de 78 paradas).
   La guía puede decirlo para que nadie se preocupe al ver que la pieza «desaparece» media vuelta.
3. **Rociador acostado:** tapa más tablero (68 de 78 paradas con pose). Conviene ponerlo en diagonal sobre el tablero y con el pico
   hacia afuera.
4. **Recolector:**
   - se escanea bien sobre el taco y dado vuelta;
   - las barras caladas no molestan, porque la profundidad las resuelve;
   - nada que cambiar, salvo dejar la boca de la canasta hacia el centro del tablero.
5. **Pieza pegada al costado:** el refinado le quita 1 mm alrededor (antes 4 mm, que mordía el mango de la tijera). En la guía:
   - la cinta o la masilla no debe sobresalir más de 1 mm del borde de la placa;
   - pegarla donde la herramienta no se agarre, porque donde toca la herramienta queda una ranura de ~3 mm sin medir (en la tijera,
     43 × 3 mm en el mango).

## Archivos

- **Código** (repo):
  - `tools/scan/sintetico/herramientas_simples.py` (geometría y malla exacta);
  - `ensayo_herramientas.py` (captura en Isaac);
  - `malla_exacta.py` (rehace `gt_mesh.ply` sin Isaac);
  - `tools/scan/refine/refine.py`.
- **Datos** (`datasets/scans/_ensayo_rr/`, fuera de git):
  - `captura/` (lo que ve la D435i y la malla exacta);
  - `escaneos/` (pasadas de `scan_capture.py`);
  - una carpeta por caso con sus pasadas y `refinado/`, más los refinados anteriores a cada corrección (`refinado_*`).

Comandos (desde la raíz del repo; Isaac lee el script y las texturas copiados a su `/tmp`):

```bash
docker exec -u 0 -w /isaac-sim isaac-sim-6.0-x11 ./python.sh /tmp/ens/ensayo_herramientas.py rociador /tmp/ens/tex /tmp/ens/rociador
docker run --rm --gpus all -e HOME=/tmp -v "$PWD":/ros -w /ros visuomotor_scan_capture:v1 bash -c "source /opt/ros/jazzy/setup.bash && \
  python3 tools/scan/capture/scan_capture.py --tool rociador --replay <captura>/cara_a --headless --hold 3 --peso-g 600 --out-root /ros/datasets/scans/_ensayo_rr/escaneos"
python3 -B tools/scan/capture/check_scan.py datasets/scans/_ensayo_rr/rociador_parcial --parcial b_parcial   # aquí, en visuomotor_scan:v2 (el host no tiene OpenCV)
tools/scan/refine/run_refine.sh datasets/scans/_ensayo_rr/rociador_1cara --out <salida> --espesor-pieza-mm 3.0 --gt <captura>/cara_a
```
