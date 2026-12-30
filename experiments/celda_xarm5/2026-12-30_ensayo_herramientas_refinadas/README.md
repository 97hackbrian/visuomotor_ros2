# De la herramienta refinada a la demostración grabada (2026-12-30, simulación, portátil)

El tramo entre `refine.py` y el grabador no se había probado con un `herramienta.usda` de verdad. Se hizo con los tres modelos que dejó el ensayo del escaneo
(tijera de poda, rociador parado y recolector), en un mundo aparte: el oficial no cambió. Ninguno traía punto de sujeción (en simulación no hay clics) y se puso
con `tools/scan/refine/poner_sujecion.py`. La tijera va dos veces: tomada por los mangos y junto al eje.

| Herramienta | Punto de sujeción (m) | Ancho (mm) | Altura sobre la mesa (m) |
|---|---|---|---|
| Tijera, mangos | 0,018 / 0,0015 / 0,009 | 65 | 0,009 |
| Tijera, eje | −0,044 / −0,001 / 0,009 | 49 | 0,009 |
| Rociador, brazo de la cabeza | 0,060 / 0 / 0,262 | 30 | 0,262 |
| Recolector, tubo | −0,090 / 0 / 0,0605 | 25 | 0,061 |

## Resultado final

Con las correcciones: 24 de 24 guardadas al primer intento (corrida 3). `build_sim_dataset.py --forward` y `build_geometry_targets.py --from-dataset`
(8 episodios) pasan con las cuatro, y `check_ros_flow.py` da 8/8 con cada una (driver y puente del robot contra la caja virtual, error de llegada de 0,18 a 0,27 mm).

| Corrida | Qué cambió | Guardadas | Intentos fallidos |
|---|---|---|---|
| 1 | nada | 28 de 30 | rociador: 12 por C24; 3 cierres de la tijera; 2 de arranque |
| 2 | tope de altura del experto; tijera por el eje | 48 de 48 | 6 cierres de la tijera por los mangos; 3 del rociador; 2 de arranque |
| 3 | arranque corregido | 24 de 24 | ninguno |

Todos los intentos están en `intentos.csv`.

## Lo que falló y cómo quedó

1. **El experto se detenía por C24 con una herramienta alta.**
   - El embudo pide más altura cuanto más lejos está la herramienta. Con el punto a 26 cm de la mesa, el brazo subía por encima de HOME3 mientras avanzaba, el
     codo quedaba casi recto y las juntas pasaban de π rad/s.
   - Ahora el embudo tiene un tope: hombro a muñeca de 0,52 m como máximo mientras se acerca (`experts.py`, `ceiling`).
   - `ensayo_numerico.py`, 300 posiciones por altura: a 0,282 m fallaba el 26 % y a 0,386 m (mesa elevada), el 41 %. Con el tope, 0 de 1200. En las herramientas
     bajas la duración no cambia (6,9 s de mediana).
   - El límite es el de la caja real (π rad/s): lo más probable es que hubiera pasado también en el robot.
2. **La primera orden no movía la herramienta, con varias en el mundo.**
   - Al crear el cuerpo rígido de una herramienta, PhysX relee la escena y devuelve las demás a la pose del archivo. La primera orden creaba los de las otras
     después de mover la elegida. Con la mesa elevada, la mesa la atravesaba y la herramienta caía al piso. Con una sola herramienta no pasaba.
   - Ahora se crean todos antes de mover ninguno (`environment_node.py`, `_cuerpos`). Va dentro del USD: **entra al mundo oficial al rehacerlo** con las
     herramientas escaneadas.
   - Además, el grabador compara dónde quedó la herramienta con lo pedido y no graba si hay más de 15 mm (`herramienta_corrida_max_mm`). Máximo medido: 0,3 mm.
3. **La tijera tomada por los mangos se soltaba:** 9 de 37 cierres, frente a 0 de 18 junto al eje. Varias posiciones se repiten entre corridas, así que no son
   37 casos independientes.
   - Por la forma de la garra, la punta baja 7,9 mm dentro de la tijera con 65 mm de apertura y 11,0 mm con 49 mm (la brida no baja de 0,205 m).
   - En la tijera real, además, los mangos ceden con el resorte. Se agregó a la guía de escaneo.
4. **`check_ros_flow.py` suponía** una posición alcanzable y el cierre a lo ancho. Ahora pide la posición (`--xy`, `--giro`), elige la herramienta y gira la garra
   según el punto de sujeción.

## Lo que queda

- **Rociador, 600 g tomados a 5 cm del centro de masa:** se inclina al levantarlo; 3 de 29 cierres no pasaron la prueba de agarre. La tarea no pide levantar: la
  prueba solo filtra. Con el modelo real conviene el punto más cercano al eje de la botella.
- La forma y el peso del rociador y del recolector son inventados. Repetir `ensayo_numerico.py` y una corrida corta con los modelos reales.

## Repetir

```bash
# modelos en celda_xarm5/herramientas_ensayo/<nombre>/ (junto al mundo); poner_sujecion.py con los puntos de la tabla
bash usd_python.sh build_cell.py --isaac-dir <...> --params cell_ensayo.yaml --markers table_markers.yaml --out celda_ensayo.usda
MUNDO=celda_ensayo.usda tools/sim/celda_xarm5/grabar.sh _ensayo 24 --elevada 0.3
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/celda_xarm5/ensayo_numerico.py -n 300
```

Las demostraciones de estas corridas se borraron: eran de prueba. La tijera es un modelo sin licencia confirmada, así que no se publican sus imágenes.
