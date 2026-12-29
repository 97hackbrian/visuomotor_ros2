# Escaneo 3D de las herramientas con la RealSense D435i

Estado (2026-12-29): flujo propuesto; las órdenes `tools/scan/*` todavía no existen. Se prueba primero con el rociador (la
más fácil) y la hoz (la más difícil), y se ajusta antes de escanear las cinco.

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
- Tablero ChArUco A3 ya medido (cuadros de 36,0 mm), pegado en algo rígido. Da la escala y la posición de la cámara.
- Un taco mate de 3 a 5 cm para levantar la herramienta y ver sus bordes.
- Luz pareja y difusa: dos lámparas con papel o tela, sin sol directo ni flash.
- Balanza de cocina y calibre (pie de metro).
- Talco o spray mate removible para el metal y el plástico translúcido.

## 3. Por cada herramienta

1. Pésala y mide 3 a 5 cotas con calibre, incluido el **espesor de las hojas**.
2. Fíjala en la posición en que se usará. Las tijeras, siempre con la misma apertura. La correa negra de la de frutas, sujeta.
3. Déjala quieta sobre el taco, en el centro del tablero. **Se mueve la cámara, no la herramienta**, para que los brillos no
   cambien de lugar.
4. Escanea a 28–40 cm, despacio, en tres vueltas: baja, a 45° y desde arriba. Termina cuando la cobertura esté completa en pantalla.
5. Dale la vuelta y repite.
6. En las difíciles, una pasada más con talco. Se usa solo para la forma; el color sale de las pasadas sin talco.

| Herramienta | Dificultad | Qué cuidar |
|---|---|---|
| Rociador verde | Baja | Casi todo mate. Es ancho: definir por dónde se agarra |
| Tijera de poda roja | Media | Mango brillante, resorte cromado |
| Tijera de frutas naranja | Alta | Hojas finas, resorte abierto, correa que se mueve |
| Recolector naranja | Alta | Plástico translúcido y calado: pasada con talco |
| Hoz (echona) | Alta | Hoja de chapa fina y pulida: el escaneo solo no da bien el filo |

**Hojas de chapa (hoz y tijeras):** el contorno sale de la foto y el espesor del calibre. Queda más exacto que cualquier escaneo.

## 4. Qué hace el escritorio después

1. Descarta tomas borrosas y separa la herramienta del fondo.
2. Afina la posición de cada toma y une las dos caras.
3. Entrena el splat con color y profundidad, y saca la malla.
4. Proyecta las fotos sobre la malla (textura 4K) y separa los materiales: metal, plástico, goma y madera.
5. Agrega masa medida, centro de masa y colisión, y exporta el USD en metros.
6. Devuelve una lámina que compara foto y modelo.

**Se acepta si** las cotas difieren ≤ 1 mm del calibre, la silueta coincide en tomas no usadas (IoU ≥ 0,97) y el usuario lo aprueba.

## 5. Fuentes

- NuRec, cámara simple: https://docs.nvidia.com/nurec/reconstruct/generate-robotics-scenes-from-mono-camera-data
- NuRec, estéreo: https://docs.nvidia.com/nurec/reconstruct/generate-robotics-scenes-from-stereo-camera-data
- Isaac Sim 6.0.1, volúmenes neuronales: https://docs.isaacsim.omniverse.nvidia.com/6.0.1/assets/usd_assets_nurec.html
- 2DGS-SLAM: https://github.com/PRBonn/2DGS-SLAM
