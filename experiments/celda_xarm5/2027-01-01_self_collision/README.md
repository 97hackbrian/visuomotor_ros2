# El brazo contra sí mismo: el acople de la cámara y los eslabones (2027-01-01)

El usuario notó en el video `simulation_overview.mp4` que, al girar las últimas articulaciones, el soporte de la cámara parecía chocar con el brazo. Pidió que la cinemática inversa lo tuviera en cuenta, en la
simulación y en el robot real, con un mínimo de **15 mm**, también entre los propios eslabones, y que otro acople no obligue a tocar código. El acople no se puede rehacer. Uso y detalle: `tools/xarm5/collision/README.md`.

## 1. Qué pasaba de verdad
| Camino del experto anterior a las 400 posiciones de evaluación (v9 y v9_b) | |
|---|---|
| Lo toca | nunca |
| Lo más cerca del acople al antebrazo | 7,8 mm (FCL: 8,2) |
| Trayectorias con menos de 15 mm | 76 |

**No lo tocaba, pero pasaba a 8 mm y nada lo vigilaba:** ni la cinemática, ni el puente, ni la física de Isaac. Y HOME2, la posición inicial de fábrica, deja el acople a 4 mm del antebrazo.

**Error propio, corregido:** la primera cuenta decía que 51 trayectorias atravesaban el antebrazo, hasta 48 mm. Era falso. La malla del antebrazo no es un cascarón cerrado, y contar cuántas veces la cruza un rayo daba
«adentro» a una cámara que estaba a 1 cm. Ahora adentro es lo que no se alcanza desde afuera (`signed_grid`), y una segunda opinión con otro método y otra librería lo comprueba (`judge/`).

## 2. Cuánto lugar hay con este acople
Con solo girar la muñeca, el acople pasa a 10,9 mm del extremo del antebrazo y a 12,9 mm del eslabón de la muñeca, en cualquier postura. Con 15 mm, la última articulación puede girar de −138° a +94° (sin límite, −180° a +180°).
El xArm5 tiene cinco ejes: para una misma pose de la garra no hay otra postura, así que **las herramientas con las hojas hacia el robot quedan fuera**.

| Distancia mínima exigida (las demostraciones guardan 2 mm más) | Posiciones posibles, de 400 |
|---|---|
| 8 mm | 381 |
| 10 mm | 345 |
| 12 mm | 326 |
| **15 mm (elegida), con el rango de la caja de control** | **305** |

Lo que más se pierde son las dos tijeras y la hoz (25 a 29 de 80 cada una); el rociador no pierde ninguna. En los juegos nuevos (`evaluacion_sim_v10` y `_b`) esas 95 se sortearon otra vez: solo cambian el lugar y el giro.

## 3. Análisis para el robot real, antes y después de implementarlo
| Lo que puede fallar en tiempo real | Qué se hizo | Medido |
|---|---|---|
| El cálculo no entra en el ciclo de 33 ms | consulta por grupos de puntos, bucles en C, y el nodo sin pausas de memoria ni turnos largos entre hilos | 2,3 ms lo normal y 21 el peor, dentro del nodo (al empezar, 36) |
| Una orden sale tarde y la siguiente pegada | el paso se cuenta desde que salió la orden anterior | sin errores en 80 órdenes al azar |
| Órdenes bruscas o a destiempo: la caja corta por velocidad (C24) | tope de 0,9 rad/s y 25 rad/s² por articulación (las demostraciones usan 0,7 en lo normal) | 0 cortes en 400 s de órdenes al azar con ±12 ms de desfase (con 1,3 rad/s, 502); el puente de antes cortaba en 55 de 56 corridas de 40 s |
| Dos hilos del puente piden distancias a la vez | cada consulta usa su propia memoria | prueba unitaria con 8 hilos: detecta la versión con el defecto |
| La cinemática del brazo real no es exacta a la nominal | al armar se mide la diferencia con las juntas que informa el brazo | prueba unitaria |
| El programa falla o falta el archivo de las formas | el puente no arranca; y vigila las juntas medidas: a 10 mm se detiene | `check_bridge.sh` |
| Otro programa mueve el brazo | la caja de control tiene su propio rango por articulación | `check_bridge.sh`: se detiene sola |
| La Jetson es más lenta | `self_collision_benchmark.py` | **falta correrlo ahí** |

## 4. Resultados

Con los valores finales, el mundo `f6d6004e6f6f71ee` y las posiciones nuevas:

| Prueba | Resultado |
|---|---|
| Experto en Isaac, sin ROS, tan rápido como da el equipo: la v10 en la portátil y la v10_b en el escritorio (`../evaluaciones/expert_v10_laptop/`, `expert_v10_b_desktop/`) | 400 de 400; lo más cerca que el brazo estuvo de sí mismo, 17,5 y 19,4 mm; el puente no tuvo que apartarlo en ninguna |
| Con ROS: driver oficial, puente real y caja de control dentro de Isaac, 10 casos con las muñecas más giradas | 10 de 10, todas las comprobaciones; 18,2 mm como mínimo; la cinemática tarda 1 ms (4 en 99 de 100 ciclos) |
| Ensayo del grabador con la receta (`--rehearsal`, no guarda nada): demostraciones 100 a 129 y 300 a 329 del lote, 12 por herramienta | 60 de 60 al primer intento; 18,7 mm como mínimo; el brazo se mueve 0,32 mm como mucho mientras cierra la garra; 520 por hora con dos simuladores. Después se cambió el final (los 2 s cuentan desde que la garra se asienta: una tijera de fruta había quedado con 38 imágenes de término) y se repitieron 28, 14 de ellas con esa tijera: todas con 42 o más |
| Puente real y driver oficial en tiempo real contra la caja virtual (`check_bridge.txt`) | 14 de 14; 120 órdenes al azar, 18,7 mm como mínimo, sin errores |
| Lo mismo, con el driver y el puente metidos en dos núcleos lentos de la portátil, a 3,2 GHz y con dos simuladores cargando el equipo (`CORES=16-17 check_bridge.sh --wild 60`) | 14 de 14; la cinemática tarda 2,3 ms, 4,3 en 99 de 100 ciclos y 6,7 en el peor, de 33 disponibles. **Falta medirlo en la Jetson** |
| Los casos típicos de cada herramienta, a la vista (`showcase.py --part cases`): 26, por cada cara y apuntando adelante, atrás a la izquierda y a la derecha | llega en los 26; 17,6 mm como mínimo. Con las hojas directo hacia el robot no llega (tres casos aparte): no entran en la receta |
| 16 órdenes al azar que harían chocar el acople o lo dejarían a menos de 8 mm (`--part clearance`) | 16,4 mm como mínimo, sin errores. Las mismas órdenes del caso más justo: 9,8 mm antes y 19,2 ahora |
| Si la cinemática no estuviera, ¿el brazo simulado choca de verdad? (`check_self_contact.py`) | sí: se detiene contra sí mismo con C31, y sin esos choques lo atraviesa (4 de 4) |
| 400 trayectorias del experto, en números (`way_check.py`) | llegan las 400; 17,5 mm como mínimo |
| Segunda opinión con FCL, 5832 posturas de esas trayectorias y 1200 al azar (`judge.sh`) | ningún contacto en las trayectorias (18,1 mm como mínimo); en las del azar, 732 contactos y el modelo los vio todos |
| Otros dos acoples, entregados como malla, sin tocar código | el extremo 6 mm más bajo: 350 de las 400 posiciones de antes; el brazo 20 mm más largo: 343. En todas llega, a 17 mm o más |
| El conector USB de la cámara, en el extremo opuesto al sensor RGB (32 mm de largo) | nunca a menos de 39 mm del brazo en las 400 trayectorias; el usuario va a sujetar el cable a un eslabón |
| La configuración actual del robot real, sin el acople nuevo (`check_xarm5_bridge.py`, `check_freedrive_bridge.py`) | igual que antes: 37 de 37 y 43 de 43 |

