# Ensayo del escaneo con las hojas que se imprimen (2026-12-30, simulación)

Pedido del usuario: ver en video cómo se escanea y comprobar la pieza de unión del PDF con la tijera de poda en Isaac Sim. Escena:
`tools/scan/sintetico/video_escaneo.py`, con el tablero A3 y la hoja 1 rasterizados de sus PDF como texturas (`texturas_video.py`), la D435i a 35 cm y un
recorrido como el de una persona: 78 paradas por cara (vueltas a 22°, 42° y 62°, y tomas a 80°). El video y las imágenes no van a git (licencia del
modelo de la tijera sin confirmar).

## Resultado

| | Cara 1 | Cara 2 |
|---|---|---|
| Tomas (de 78 paradas) | 78 | 78 |
| Cobertura | 86 % | 94 % |
| Escala de la profundidad (exacta: 1) | 1,0003 | 1,0003 |
| Tomas con la pieza a la vista | 54 (A) | 54 (B) |

**Unión de las caras con la pieza doblada: 0,08 mm de mediana, 0,17 en el p95, 0,20 de máximo y 0,10° de giro** (`union.json`; con la placa simulada antes,
0,17 mm). El espesor de `union.json` no vale: la vista previa todavía incluye el taco, que quita el refinado.

## Defectos encontrados y corregidos en el programa de captura

1. **El tablero se perdía al mirar desde arriba.** La pose pedía 12 esquinas, y cada esquina, sus dos marcadores vecinos libres. Con la herramienta encima
   casi no quedaban: la tijera perdía 20 de 78 vistas y, en `visibilidad.py`, el recolector y el rociador se quedaban casi sin ninguna a 45° o más. Ahora
   valen también las esquinas de los marcadores enteros (mínimo 4): 78 de 78, con 0,14 mm de mediana y 0,20 de máximo en el centro de la herramienta
   (antes, 0,12 y 2,70).
2. **Poses malas con pocos marcadores a un lado.** Con el tablero tapado como lo haría el recolector, 7 poses con buena reproyección erraban 2,6 mm de
   mediana y 3,6 de máximo. Se calcula la desviación esperada en la herramienta y se rechaza por encima de 0,6 mm: lo aceptado queda en 0,50 mm como máximo.
3. **La escala de la profundidad usaba puntos de la mesa,** fuera del tablero (faltaba el límite superior): 1,032 y −9,9 mm de corrimiento donde lo exacto
   es 1 y 0. En las capturas simuladas anteriores no había mesa y no se notaba.
4. **La cobertura pedía 12 sectores también desde arriba,** donde la cámara casi no se desplaza: el 100 % era inalcanzable. Ahora son 12, 12, 8 y 4.

También cambió la ventana: arranca en pausa y vuelve a la pausa al dar vuelta la herramienta; avisa cada toma y las vistas repetidas; [G] congela la imagen
(antes los dos clics podían ser de cuadros distintos). `check_scan.py` revisa las pasadas antes de despegar la pieza.

## Rociador

Acostado tapa el tablero: a 50 cm y mirando desde arriba, solo la mitad de las vistas conserva 4 marcadores enteros. Parado sobre su base, a 50–60 cm, los
conserva en el 96–100 %. La pieza va en el costado de la botella, bajo el pico, como una aleta: se ve en 14 de 78 paradas parado y en 22 acostado sin taco
(`rociador.py`; mínimo 10). Si siempre va a estar parado, no hacen falta ni la segunda cara ni la pieza. Medidas supuestas de la foto (botella de 13 cm, 28 cm de alto): comprobar con las reales.

## Falta

La cámara real. En el escritorio (2026-12-30): el refinado completo de este ensayo y el mismo ensayo con un rociador y un recolector simplificados.
