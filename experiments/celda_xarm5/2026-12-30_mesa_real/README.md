# Modo «mesa real» de la celda simulada (2026-12-30)

**Pregunta:** ¿la cámara simulada ve la mesa igual que la D435i real? El usuario pidió que la mitad de las demostraciones simuladas sean lo
más fieles posible a su mesa, en luz y en posición, con el suelo verde del mundo anterior.

**Datos reales (solo lectura):** primer cuadro de 354 demostraciones (241 de v8 y 113 de v9; 302 con los dos ArUco a la vista para el mantel) y
29 demostraciones de Free-Drive, donde la pose de la cámara sale de los encoders. Programas: `tools/sim/celda_xarm5/real/`.

## Resultado

50 escenas simuladas al azar (semillas 300–349) frente a 119 fotos reales (una de cada tres):

| | Real | Simulado |
|---|---|---|
| Color del mantel, mediana RGB | 155, 168, 168 | 157, 168, 168 |
| R/G entre demostraciones, p5 / 50 / 95 | 0,909 / 0,924 / 0,964 | 0,907 / 0,931 / 0,970 |
| Brillo (G) entre demostraciones, p5 / 50 / 95 | 162 / 168 / 175 | 160 / 168 / 175 |
| ArUco, negro y blanco | 49 y 158 | 50 y 160 |
| Ancho de un borde nítido | 1,05 px | 1,08 px |
| Diferencia por punto de la imagen, media absoluta RGB | | 2,9, 2,8, 3,2 de 255 |

La comparación es del mantel y los ArUco. El suelo es distinto a propósito y la herramienta es provisoria. El montaje de la cámara también
cambió (acople de 18°), así que las dos imágenes no se superponen: se comparan por lugar de la imagen.

## Qué se corrigió con las medidas

1. **Posición de la mesa.** 100 fotos del brazo: bordes a 1–2 mm de una recta. La mesa está girada −1,35° respecto de los ArUco (−1,06°, −1,68° y
   −1,47° según el borde), centrada en y = −0,020 m y mide 74,7 cm con el mantel. Antes estaba a escuadra: los bordes laterales caían a 5 y 11 mm
   del real; ahora, el cercano a 0 mm y los laterales a 3–4 mm (medido antes de sumar los 7 mm del mantel).
2. **Movimiento entre demostraciones.** Mesa baja (20): mediana de −2 mm en x y −7 mm en y, 0,4° de giro; p10–p90 de 9 mm en x y 16 mm en y. En este
   modo se sortea dentro de 1 cm y ± 0,7°. Los 7 cm quedan solo para el exterior.
3. **Color de la cámara.** El centro sale cian (R/G 0,91 del nominal) y los bordes rosados. Ajuste polinómico con 0,5 % de residuo
   (`camara_real.json`), aplicado en `camera_node.py`.
4. **Curva de tono.** Escalera de grises en el render: con ACES (la del simulador), la luz por unidad de albedo iba de 0,33 (oscuros) a 1,52 (claros)
   respecto del gris 0,18. Con la lineal, de 0,97 a 1,03. Importa para las herramientas escaneadas: con ACES saldrían más contrastadas.
5. **Rastro de la escena anterior.** DLSS conserva cuadros previos: al destapar un ArUco quedaba el contorno del trapo, incluso después de 200 cuadros.
   Diferencia contra la misma escena sin historia: 2,24 niveles sin el arreglo, 0,35 con él, 0,33 al repetir. `check_environment.py` lo comprueba.
6. **Arrugas del relieve.** Inclinaban la tela hasta 54° y con sol bajo parecían cuerdas. Ahora, de 4° a 12°.

## 100 escenas al azar (semillas 100–199, escenario `auto`)

`escenas_100_199.json`. Se corrieron con el objetivo de brillo anterior (3 niveles más oscuro en `mesa_real`); lo demás no cambió.

- 50 `mesa_real` y 50 `exterior`; en el sorteo de 1000 semillas, 500 y 500.
- Píxeles quemados: 0,07 % como máximo. Brillo medio de la imagen, de 116 a 139 de 255.
- Herramienta visible: 88 % como mínimo.
- Los ArUco se reparten parejo entre libre, a medias y tapado: 12 % de las escenas con los dos libres.

## Límites

- Una sola condición de luz real: el laboratorio de noviembre y diciembre. Si cambian los tubos o hay ventana abierta, hay que repetir la medida.
- La profundidad simulada no tiene el ruido ni los huecos de la real.
- Las fotos de v8 y v9 vienen comprimidas en JPEG: el ruido real de la cámara puede ser algo mayor que el simulado.

## Repetir

```bash
# en el contenedor de ROS 2, desde /ros (R=tools/sim/celda_xarm5/real)
python3 $R/first_frames.py /tmp/real_v8.npz datasets/vio_frames/demonstrations_real_v8
python3 $R/first_frames.py /tmp/real_v9.npz datasets/raw_bags/demonstrations_real_v9 --cada 2
python3 $R/extract_real_cloth.py /tmp/mantel_real visuomotor_bringup/config/realsense/table_markers.yaml /tmp/real_v8.npz /tmp/real_v9.npz
python3 $R/fit_real_table.py datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr visuomotor_bringup/config/realsense/table_markers.yaml
python3 $R/compare_real.py <carpeta de check_environment.py> /tmp/real_v8.npz /tmp/real_v9.npz
```
