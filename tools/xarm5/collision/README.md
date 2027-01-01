# El xArm5 no debe tocarse a sí mismo

El controlador del brazo, su driver y el puente de antes solo conocían una brida desnuda: nada sabía que en la muñeca van el acople de la cámara, la D435i y la garra. Ahora la cinemática inversa los lleva en su
modelo del robot, con sus formas reales, junto con los eslabones del propio brazo. Mínimo entre dos partes cualesquiera: **15 mm** (usuario, 2027-01-01).

## Cómo funciona
1. **Las formas salen de las mallas** (`build_collision_model.sh`, medio minuto): para cada eslabón, una rejilla con la distancia a su superficie; para cada pieza que lo puede tocar, puntos sobre la suya. Como el
   asistente de MoveIt, prueba miles de posturas para saber qué pares de piezas pueden acercarse.
2. **La cinemática inversa busca la postura** (`visuomotor_bringup/self_collision.py`, `SafeIK`): la posición sigue por su línea, y el giro de la muñeca (y, si hace falta, una inclinación de hasta 15°) hace lugar.
   MoveIt Servo, en cambio, frena al acercarse y no busca otra postura.
3. **El mismo archivo corre en los tres lugares:** el puente real (`xarm5_bridge.py`), el simulado (`simulated_bridge.py`) y el experto de las demostraciones, que planifica con 2 mm más para que el puente no tenga que
   corregirlo. Los movimientos a HOME se revisan enteros antes de empezar.
4. **Respaldos, cada uno por su cuenta:** la caja de control recibe al armar un rango por articulación dentro del cual nada puede acercarse; el puente se detiene si las juntas **medidas** dan menos de 10 mm; y en Isaac el
   brazo choca consigo mismo.

| Archivo | Qué es |
|---|---|
| `visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.yaml` | los parámetros: incertidumbre × factor de seguridad, desde dónde reacciona, cuánto puede inclinarse, el rango para la caja, y de dónde salen las mallas |
| `…/xarm5_wrist_v2.npz` | las formas ya procesadas. **No va a git** (es la forma del acople del usuario): se rehace con el comando de abajo, o se copia |
| `visuomotor_bringup/src/self_collision.c` | los bucles internos en C; los compila `colcon`. Sin ellos funciona igual, más lento |
| `check_bridge.sh` | el puente real y el driver oficial contra la caja virtual, en tiempo real, con órdenes que llevan al choque y órdenes al azar |
| `way_check.py` | el camino entero del experto a cada posición de una evaluación, en números |
| `judge/judge.sh` | segunda opinión: FCL, la librería de choques de MoveIt, triángulo contra triángulo |
| `ros2 run visuomotor_bringup self_collision_benchmark.py` | cuánto tarda un ciclo en el equipo donde se corre (va en el paquete, para tenerlo en la Jetson) |

## Con otro acople (sin tocar código)
```bash
# 1. En build.parts del YAML: el prim del mundo, o un archivo propio: {file: acople.stl, scale: 0.001, xyz_m: [...], rpy_deg: [...]} en el marco de la brida
# 2. Recargar las formas; dice cuánto puede girar la muñeca con ellas
tools/xarm5/collision/build_collision_model.sh xarm5_wrist_v2
# 3. Comprobar
tools/xarm5/collision/judge/judge.sh && tools/xarm5/collision/check_bridge.sh
```
Lo que no tiene malla se agrega como un tubo en `build.tubes`. El conector USB de la cámara va en el extremo opuesto al sensor RGB; probado ahí con 32 mm de largo, nunca queda a menos de 39 mm del brazo, así que no está puesto.
El cable, sujeto a un eslabón (usuario), tiene que dejar libre el giro de la última articulación, de −138° a 94°.

## Qué admite la caja de control (manual Developer v2.0.1 y SDK oficial)
- **No acepta mallas.** Para el choque propio solo tiene formas fijas: sus garras, o *un* cilindro o *un* prisma. Un prisma que encierre el acople y la garra ya toca la muñeca en cualquier postura, así que no sirve.
- **Sí acepta un rango por articulación** (`set_reduced_joint_range`, registro 58), que rige en modo reducido (`set_reduced_mode`, registro 50), y están en el driver de ROS. El puente se lo da cada vez que arma:
  J4 de −65° a 115° y J5 de −138° a 94°, más 1,5° de margen. Dentro de ese rango no hay ninguna postura de la muñeca a menos de 15 mm del antebrazo ni del eslabón de la muñeca.
- No se guarda en la caja: al apagarla lo olvida. Mientras está encendida protege al brazo aunque lo mueva otro programa, UFACTORY Studio incluido.
- **Sin confirmar en el brazo real:** el manual no dice con qué error se detiene al llegar al límite. La caja virtual usa C23, el de los límites de fábrica.

## En el robot real, antes de usarlo (el usuario presente, en la parada de emergencia)
1. Copiar `xarm5_wrist_v2.npz` a la Jetson, al lado de su `.yaml` (scp), y compilar el paquete con `colcon`. Sin el archivo, el puente no arranca con `xarm5_wrist_v2_params.yaml`.
2. En el contenedor de la Jetson, `ros2 run visuomotor_bringup self_collision_benchmark.py`: tiene que decir FITS.
3. Con el brazo en HOME3, `~/arm` y mirar el registro: «Control box: joints limited to…».
4. Confirmar el límite de la caja: desarmar, y desde UFACTORY Studio girar **solo J5, despacio**, hacia 96°: tiene que detenerse sola cerca de 95°. A 100° el acople queda a unos 16 mm del antebrazo: hay lugar para probar.
5. **No usar HOME2** (la posición inicial de fábrica, J4 = −90°): deja el acople a 4 mm del antebrazo. El puente la rechaza; UFACTORY Studio, solo si tiene puesto el rango.
