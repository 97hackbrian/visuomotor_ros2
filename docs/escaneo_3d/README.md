# Escaneo 3D de las herramientas con la RealSense D435i

Estado (2026-12-31): **hecho para las cinco herramientas**, todo en la portátil. Lo que se usó de verdad, con medidas y resultados, está en
`experiments/escaneo_3d/2026-12-30_cinco_herramientas/` (y `2026-12-31_jaula_recolector/`). Las secciones 1 a 4 son el plan previo; esto es lo que cambió:

- **La forma no sale de un solo método.** Tijeras y rociador, de la profundidad cara por cara (`caras.py`); la hoz, de dos láminas con el espesor del calibre (`lamina_mango.py`); el
  recolector, de las siluetas (`casco.py`) y después como lámina con ventanas (`lamina_jaula.py`). `refine.py --malla` les pone textura, punto de sujeción y forma de choque.
- **No hizo falta talco ni balanza** (masas estimadas), y ni el splat ni TRELLIS se usan: no mejoran la forma (`2026-12-31_splat_real/`,
  `2026-12-31_trellis_recolector/`).
- **La cámara se corrige en cada pasada** contra el tablero (`board_fit.py`: lente, y giro entre la cámara de color y la de profundidad).

- **Para ver qué quedó mal:** `foto_vs_modelo.py` y `render_fotos_isaac.py` ponen la foto real al lado del modelo en Isaac Sim, desde la misma cámara. Las medidas de parecido no muestran
  todo: una punta que falta o un borde deshilachado casi no las cambian. `contorno_fotos.py` mide cuánto falta en cada borde, en mm.
- **Para arreglarlo** (`experiments/escaneo_3d/2026-12-31_tijera_y_rociador/`): `forma_por_fotos.py` lleva la superficie hasta los contornos de las fotos (plástico negro);
  `hojas_tijera.py` y `correa_lazo.py` hacen las piezas delgadas como lo que son, una placa curva y una cinta. Bordes ondulados en una pieza vista por las dos caras: revisar primero
  la unión, ubicando en 3D los mismos puntos (tornillos, puntas) por separado en cada cara.

- **Lo definitivo (2026-12-31, `experiments/escaneo_3d/2026-12-31_parts_and_materials/`):** las cinco herramientas están hechas pieza por pieza sobre la foto del teléfono del usuario, con el escaneo
  como referencia de tamaño y altura, y un material por parte. Se rehacen con `tools/scan/refine/rebuild_{pruning_shears,fruit_picker,fruit_shears_parts,sickle,sprayer}.sh`.

**Guía para quien escanea** (carta, con imágenes): `guia/guia_escaneo.tex`.

## 1. Idea

**Se escanea en vivo y se refina solo.** Mientras mueves la cámara, el modelo crece en la pantalla y muestra qué falta. Al
terminar, el escritorio (RTX 4090) lo refina con las mismas tomas, sin que hagas nada más.

Sobre lo que se consultó:

- **NVIDIA NuRec** no escanea en vivo. Reconstruye después de la captura, con fotos (COLMAP + 3DGUT) o con un par estéreo
  (cuSFM + FoundationStereo + nvblox + 3DGUT). Su documentación para robótica no incluye RealSense, RGB-D ni objetos
  sueltos, y pide una GPU de 24 GB o más. Sirve como motor del refinado.
- **En vivo con D435i:** 2DGS-SLAM (licencia MIT) lo documenta. No publica velocidad ni memoria, y su calidad con objetos
  pequeños está por probar.
- **Isaac Sim 6.0** importa Gaussian Splatting (`omni.kit.converter.gsplat`, `.ply` a USD). Un splat trae la luz del escaneo
  pegada y no tiene superficie para agarrar.

Por eso de cada captura salen **dos modelos**: el splat y una malla con textura y colisión. Antes de elegir cuál ve la cámara
del robot, se prueba si Isaac mueve bien un splat pegado a un cuerpo rígido.

**¿Alcanza la D435i?** Sí para la textura: a 30 cm y 1920 × 1080 da ~0,2 mm por píxel, y el robot verá las herramientas a
~0,5 mm por píxel o más. La profundidad da la escala y la forma de las partes mates. En metal brillante, plástico
translúcido y hojas finas falla, y ahí la forma sale de las fotos.

## 2. Qué preparar

- D435i en un puerto USB 3 de la portátil (ahí ya tiene los permisos).
- Tablero ChArUco A3 ya medido (cuadros de 36,0 mm), pegado en algo rígido. Da la escala y la posición de la cámara. Si se perdió,
  `run_capture.sh pdf` saca uno igual en dos hojas carta.
- Pieza de unión de caras (la otra hoja que saca `run_capture.sh pdf`; sección 5).
- Un taco mate de 3 a 5 cm para levantar la herramienta y ver sus bordes.
- Luz pareja y difusa: dos lámparas con papel o tela, sin sol directo ni flash.
- Balanza de cocina y calibre (pie de metro).
- Talco o spray mate removible para el metal y el plástico translúcido.

## 3. Por cada herramienta

1. Pésala y mide 3 a 5 cotas con calibre, incluido el **espesor de las hojas**.
2. Fíjala en la posición en que se usará. Las tijeras, siempre con la misma apertura. La correa negra de la de frutas, sujeta.
3. Déjala quieta sobre el taco, en el centro del tablero. **Se mueve la cámara, no la herramienta**, para que los brillos no
   cambien de lugar.
4. Escanea a la distancia de `tools/scan/capture/herramientas.yaml` (28–42 cm las planas, hasta 60 el rociador), avanzando y deteniéndote, en
   tres vueltas (baja, en diagonal y alta) y con tomas desde arriba. Termina cuando la cobertura esté completa en pantalla.
5. Dale la vuelta y repite, con la **pieza de unión** sujeta todo el tiempo (sección 5).
6. En las difíciles, dos caras más con talco. Se usan solo para la forma; el color sale de las pasadas sin talco.
7. `run_capture.sh check datasets/scans/<herramienta>` antes de despegar la pieza.

**El rociador se escanea parado sobre su base, sin taco.** Si en los ensayos siempre va a estar parado, basta esa cara, sin pieza de unión: la base nunca se
ve (`check --una-cara`). Si va a estar acostado, se agrega una segunda cara, acostado y sin taco (`check --parcial <pasada>`). La pieza va en el costado
de la botella, bajo el pico, como una aleta: con medidas supuestas se ve en 14 de 78 paradas parado y en 22 acostado (mínimo 10). Acostado sobre el taco
tapaba el tablero.

| Herramienta | Dificultad | Qué cuidar |
|---|---|---|
| Rociador verde | Media | Casi todo mate, pero grande: parado y más lejos. Definir por dónde se agarra |
| Tijera de poda roja | Media | Mango brillante, resorte cromado |
| Tijera de frutas naranja | Alta | Hojas finas, resorte abierto, correa que se mueve |
| Recolector naranja | Alta | Plástico translúcido y calado: pasada con talco |
| Hoz (echona) | Alta | Hoja de chapa fina y pulida: el escaneo solo no da bien el filo |

**Hojas de chapa (hoz y tijeras):** el contorno sale de la foto y el espesor del calibre. Queda más exacto que cualquier escaneo.

## 4. Qué hace el escritorio después

```bash
tools/scan/refine/run_refine.sh build                                        # una vez (imagen visuomotor_scan:v2)
tools/scan/refine/run_refine.sh datasets/scans/rociador --out datasets/scans/rociador/refinado --espesor-pieza-mm <calibre>
```

`refine.py` toma todas las pasadas de la carpeta (o `--pasadas ...`; `--solo-forma <pasada>` para las de talco) y:

1. Une las caras con la pieza de dos lados, todas al marco del tablero de la primera.
2. Deja en cada toma solo lo que sobresale del tablero, fuera de la placa, con la escala de profundidad de su pasada, y lo
   funde en una TSDF de 0,6 mm.
3. Talla con votos de espacio libre: quita el taco (al dar vuelta la herramienta queda donde otras tomas ven aire), la placa
   y las islas.
4. Marco de la herramienta: z arriba (cara 1), x a lo largo, base en z = 0.
5. Corrige el tinte de la cámara en cada pasada (`color_cal.py`). Primero ajusta la ganancia por canal según la posición en la
   imagen, con el papel blanco del tablero en todas las tomas. Después lleva el papel a sRGB 207 neutro. Fuera de la zona que
   cubrió el tablero no extrapola y avisa en `refinado.json`. `--sin-correccion-color` la apaga.
6. Textura de 4096 px (UV de xatlas con 4 texeles de margen), proyectando las fotos con prueba de visibilidad y sin los
   bordes de la silueta.
7. Escribe `malla.ply`, `visual.obj` + `textura.png`, `modelo.usda` (visual, colisión `convexDecomposition` como guía y
   `punto_de_sujecion`: x = cierre de los dedos, z = arriba, `customData.ancho_m`) y `herramienta.usda` (el modelo como
   cuerpo rígido con la masa pesada y el centro de masa), más `refinado.json` con las cotas frente al calibre.

**Medido con datos sintéticos** (tijera sobre un taco de 4 cm, volteada entre caras): 0,095 mm de mediana (p95 0,48) contra la
malla exacta, el 85 % a menos de 1 mm. Cotas a ≤ 0,21 mm y un minuto en la RTX 4090. En Isaac
(`tools/scan/refine/check_usd_isaac.py`) cae, se apoya quieta y se ve con su textura. Detalle:
`experiments/escaneo_3d/2026-12-30_refinado/README.md`.

Después, el splat (2DGS, gsplat) en el mismo marco: `docker run ... python tools/scan/refine/splat.py <carpeta> --refinado
<carpeta>/refinado` (unos 2 min). Aprende solo la herramienta, con la máscara de `malla.ply`. Se entrena sobre un fondo de
color al azar, así lo oscuro tiene que quedar opaco: con el fondo negro de F5 las zonas negras salían huecas. No usa los
píxeles tapados por el taco ni por la pieza. Escribe `splat_herramienta.ply`, `splat.json` y `revision_splat.jpg`.

Falta: los materiales por zona.

**Se acepta si** las cotas difieren ≤ 1 mm del calibre, la silueta coincide en tomas no usadas (IoU ≥ 0,97) y el usuario lo aprueba.

## 5. Programa de captura (portátil)

Todo desde la raíz del repo; nada se instala en el host. Guarda en `datasets/scans/<herramienta>/<fecha>_<pasada>/` (fuera de
git): color PNG, profundidad uint16 en mm (alineada y nativa), `intrinsics.json`, `frames.json` (pose ChArUco por toma, desfase
color/profundidad, pose de la pieza), `meta.json`, `preview_tsdf.ply` y `SHA256SUMS`. Nunca reescribe una carpeta.

```bash
tools/scan/capture/run_capture.sh build                    # una vez (~3 GB; Open3D con CUDA, OpenCV 4.10 con ventana)
tools/scan/capture/run_capture.sh replay <carpeta_sintetica>   # prueba sin cámara (ventana; Q para salir)
tools/scan/capture/run_capture.sh camera                   # terminal 1: D435i, color 1920x1080 y profundidad 1280x720 a 15 Hz
tools/scan/capture/run_capture.sh scan --tool rociador --peso-g 412 --cotas "largo=231.5,ancho=88.0"   # terminal 2
tools/scan/capture/run_capture.sh join datasets/scans/rociador/<pasada1> datasets/scans/rociador/<pasada2> \
    --espesor-mm <calibre> --out datasets/scans/rociador/union
```

**En pantalla:** arriba, la cámara con el aviso (TOMADA con marco verde en cada foto; si no, la razón: sin tablero, muy cerca, muy lejos,
moviendo, borrosa, esta vista ya está), la distancia y las tomas; abajo, el modelo (una vista fija y una que gira) y la cobertura (acimut ×
elevación; el borde es la vuelta baja; verde = 2 tomas o más). Toma una vista solo con la cámara **casi quieta** (< 3 cm/s, < 8°/s), dentro de
la distancia de la herramienta, nítida y a más de 2 cm / 5° de las anteriores.

**Teclas:** [P] empezar, pausa y seguir (arranca en pausa), [N] siguiente cara (cierra la pasada, abre otra y queda en pausa mientras se da
vuelta la herramienta), [G] punto de sujeción (congela la imagen; clic en el apoyo de cada dedo; avisa si pasa de 84 mm), [Q] guarda y sale.

**Dónde marcar la sujeción:** una parte rígida, de menos de 5 cm de ancho y cerca del centro de masa. En las tijeras, junto al eje y no en los mangos: con
65 mm la garra entra solo ~8 mm y el resorte cede. En el rociador parado, arriba en la cabeza, lo más cerca posible del eje de la botella: la garra baja en
vertical. Se puede corregir después con `tools/scan/refine/poner_sujecion.py`, sin repetir el escaneo.

**La pose sale de las esquinas del tablero y de los marcadores enteros** (mínimo 4). Las esquinas solas no alcanzaban: cada una pide libres sus dos
marcadores vecinos, y con la herramienta encima, desde arriba, casi nunca quedaban las 12 que se exigían.

**Al empezar** fija la exposición, la ganancia y el balance de blancos en los valores automáticos del momento (obligatorio:
el color tiene que ser constante). Las primeras 8 tomas ajustan la escala de la profundidad contra el plano del tablero
(`z_medida = a·z + b`, en `meta.json`); se aplica en vivo y al refinar, sin tocar el crudo.

**Pieza de unión de caras:** `run_capture.sh pdf` imprime, a escala 1:1 y en carta, dos ArUco DICT_6X6_50 de 30 mm, ids 0 y 1, en una sola tira
que se dobla y abraza una placa rígida de 40 × 40 mm: así los dos quedan alineados sin medir. Trae tres tiras, para placas de 2, 3 y 4 mm; se
usa una. Va sujeta a un costado de la herramienta en las dos caras, sin moverse; `join_faces.py` une las caras con ella (el ICP queda apagado:
empeora). Da lo mismo qué lado queda arriba.

**Medido con datos sintéticos (tijera de 211 mm, D435i simulada, profundidad en pasos de 1 mm):**
- TSDF en vivo de 1 mm en la GPU, sobre la malla exacta: 0,18 mm de mediana y cotas a ≤ 0,54 mm. La GPU llega a 3,6 GB,
  también con 3 pasadas seguidas. El cuadro tarda 8–9 ms (p95 40–100) y la integración, 21–27 ms (RTX 4090).
- Escala ×1/0,986 inyectada: estimada en 1,0134 (la real, 1,0142); el resultado no cambia.
- Unión de dos caras (volteada y corrida entre pasadas): 0,17 mm de mediana (p95 0,23) y 0,10°. Espesor de 17,96 mm frente a
  17,67 exacto.
- Detalle: `experiments/escaneo_3d/2026-12-30_captura/README.md`.

**Paso de las imágenes grandes por DDS:** probado en la portátil con una cámara falsa que publica los tres flujos reales (color y profundidad
alineada a 1920 × 1080, profundidad nativa a 1280 × 720, 15 Hz). Con la memoria por defecto el programa recibía 4,9 pares por segundo, con huecos de
1,1 s; con `cyclonedds_scan.xml` (4 MB, sin permisos de administrador), 15,0 pares por segundo y 0,07 s. `run_capture.sh` ya lo usa. Si aun así
faltan cuadros con la cámara real, probar `--qos reliable`.

**Falta:** la cámara real y el refinado (§4) desde una sesión real.

## 6. Fuentes

- NuRec, cámara simple: https://docs.nvidia.com/nurec/reconstruct/generate-robotics-scenes-from-mono-camera-data
- NuRec, estéreo: https://docs.nvidia.com/nurec/reconstruct/generate-robotics-scenes-from-stereo-camera-data
- Isaac Sim 6.0.1, volúmenes neuronales: https://docs.isaacsim.omniverse.nvidia.com/6.0.1/assets/usd_assets_nurec.html
- 2DGS-SLAM: https://github.com/PRBonn/2DGS-SLAM
