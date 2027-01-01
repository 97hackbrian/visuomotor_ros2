# T7, entrenado solo con datos reales, en la celda simulada con la tijera roja (2027-01-01)

Pedido del usuario: correr el T7 (época 30, el mismo archivo que en el robot) en el mundo actual, **sin modificarlo**, con la tijera de podar roja ya reconstruida, y ver si se acerca. En los ensayos reales de
diciembre iba hacia esa tijera aunque se entrenó con otra parecida. Si aquí hace lo mismo, la simulación se parece a la realidad.

**El mundo no se tocó** (`f6d6004e6f6f71ee` antes y después). No se grabaron demostraciones.

## 1. Cómo se hizo
- **Dónde estaba la tijera real:** el rojo de sus mangos en la primera foto de cada ensayo, llevado al plano de la mesa y calzado con el de la tijera reconstruida (`find_places.py`). Error del calce: 0,8 a 1,0 mm, es
  decir, la forma es la misma.
- **La cámara cambió de lugar en la brida.** En diciembre su cuerpo iba al centro y el sensor RGB quedaba 31 mm a un costado (calibración cámara-brida del 2026-11-24, la de los datos del T7). Ahora va en el acople de
  18°, a 11 cm del eje. El T7 ve y pide poses de la brida de diciembre; `december_wrist.py` las pasa a la de hoy. Es una transformación fija: no agrega puntos ni decide nada.
- **Tres comparaciones:** los ensayos reales, la simulación con la cámara como en diciembre (solo en memoria, sin garra ni acople a la vista) y el mundo tal cual.
- **Medidas, las mismas para todos:** de dónde apunta el centro de la imagen sobre la mesa al medio de la tijera, y si el centro de la imagen cae dentro de la caja que ocupa la tijera, que es el criterio de los
  ensayos reales (`real_trial_metrics.py`; la versión por forma coincide con la de colores en los seis).

## 2. Resultado
| | Termina sobre la tijera | Del centro de la imagen a la tijera |
|---|---|---|
| Robot real, 14 de diciembre (ensayos 16, 34, 38, 39, 40 y 41) | 5 de 6 | mediana 24 mm; perdió la del 40 (164 mm) |
| Simulación, cámara como en diciembre, mismos lugares | 6 de 6 (y 4 de 4 con la tijera girada, §3) | mediana 12 mm, máximo 48 |
| **Mundo actual tal cual, mismos lugares** | **6 de 6** | mediana 26 mm, máximo 62 |
| **Mundo actual tal cual, 28 lugares** (los 6, las 9 celdas de la mesa por cada cara y 4 giros) | **26 de 28** (IC 95 %: 77–98 %) | mediana 30 mm, p90 62 |
| Cadena real con ROS (`policy_node`, filtro, `xarm5_bridge` y driver oficial) contra el robot simulado, 7 lugares | 7 de 7 | 19 a 57 mm |

- **El ensayo 39 es el comparable uno a uno** (la misma tijera sola sobre el mantel): el camino simulado queda a 15 mm del real (mediana), termina a 16 mm frente a 23, y la señal de término llega a 0,19 en los dos.
  Los otros tenían cartón, un tablero impreso u otra tijera al lado, que aquí no están.
- **El T7 casi nunca dice que terminó** con esta tijera: 1 de 6 en el robot, 0 de 6 en la simulación con su cámara, 1 de 28 en el mundo actual (y esa, equivocada). Después de llegar sigue bajando, como en los ensayos.
- **No sabe que hay una garra:** en 11 de 28 la garra empujó la tijera más de 1 cm, y en 4 la caja detuvo el brazo por contacto (C31). Es de esperar: se entrenó sin garra y con otra tarea, sin cerrar.

- **Con ROS** (`../ros_trials/t7_red_shears_home3/`): sin errores de la caja; la cinemática cambió órdenes solo en la celda 1, junto a la base (14 de 45 lecturas del estado). Un primer juego dio 6 de 7
  (`../ros_trials/t7_red_shears/`): el brazo empezaba en el HOME3 de diciembre llevado a la muñeca nueva, que deja la cámara 11° de lado, y la tijera de la celda 9 quedaba en el borde de la imagen. Se repitieron los siete
  desde el HOME3 de hoy.

## 3. Por qué perdía la tijera con la garra puesta
**No es por ver la garra: es por dónde va ahora la cámara.** Las mismas posiciones giradas, con la tijera en el centro de la mesa (centro de la imagen a la tijera, en mm):

| Hojas giradas | Cámara como en diciembre | Mundo actual | Mundo actual, garra presente pero sin dibujar |
|---|---|---|---|
| −90° | 35, llega | **216, la pierde** | **181, la pierde** |
| −45° | 8, llega | 14, llega | 13, llega |
| +45° | 39, llega | **107, la pierde** | **107, la pierde** |
| +90° | 41, llega | 30, llega | 64, llega |

- **La causa:** la cámara va inclinada 18° y a 11 cm del eje de la muñeca. En un brazo de cinco ejes, girarla para alinearse con una tijera girada la hace además mirar hacia un lado, y el T7 nunca vio eso: se pasa de
  giro y la tijera sale de la imagen. En diciembre la cámara miraba derecho por el eje y solo giraba.
- **El tope de velocidad suma.** En el lugar del ensayo 39, con el tope de aquellos ensayos (5 cm/s y 0,5 rad/s) la pierde, 3 de 3 veces; con el de hoy (10 cm/s y 0,67 rad/s) llega, 4 de 4. Con la cámara nueva la brida
  tiene que ir a 7–9 cm/s (p95) para apuntar igual. Si el puente recorta el avance pero no el giro, la cámara gira antes de tiempo. En otras nueve posiciones el tope no cambió el resultado.
- **Para el modelo nuevo:** se entrena con la muñeca de hoy, así que aprende a mirar desde ahí, y no hace falta convertir nada. **En el robot real, el puente tiene que ir con los topes de las demostraciones
  (0,10 m/s y 0,67 rad/s), no con los 0,05 que trae `xarm5_real_params.yaml`.**

## 4. Cuánto corrige la cinemática que evita choques, con un modelo de verdad
- En 23 de 28 intentos no cambió ninguna orden. En los otros 5 cambió 1525 de las 25 583 órdenes del total (6 %).
- Cuatro son las celdas junto a la base (1 y 2): el T7 quiso girar la muñeca más de lo que el acople permite. Quedó en su tope de 94°, a 19–21 mm del antebrazo, la posición siguió, y los cuatro terminaron sobre la tijera.
- El quinto es el giro de +45°, donde de todas formas la perdía.
- Lo más cerca que el brazo estuvo de sí mismo: 15,3 mm.

## 5. Archivos
`trials.json` (los lugares), `run/`, `run_today*/`, `run_turned/` (un renglón por intento y su recorrido), `results.json`, `results.txt`, `real_and_simulated.png`. Los cuadros y videos no van a git: se ven el acople y la
celda (`misc/real_model_T7_2027-01-01/`).

```bash
WRISTS=today tools/sim/celda_xarm5/try_real_model.sh experiments/celda_xarm5/2027-01-01_real_model_T7/trials.json <carpeta> deploy/jetson/models/T7_e30 --film 39      # today | unseen | december
DECEMBER=1 bash tools/sim/celda_xarm5/ros_policy_trials.sh experiments/celda_xarm5/2027-01-01_real_model_T7/ros_positions.json <nombre> deploy/jetson/models/T7_e30 --ids 39,34
```
