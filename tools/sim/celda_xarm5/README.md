# Celda real del xArm5 en Isaac Sim

El mundo copia la celda del laboratorio: xArm5 XF1305 con gripper AG1011, D435i en el acople de 18°, base tipo Husky, mesa blanca con
los dos ArUco y el suelo del mundo anterior, en plano. El control va **dentro del USD**: el driver oficial de UFACTORY se conecta como
al robot real, cambiando solo la IP. Plan y estado: `docs/plans/plan_gemelo_digital_celda_xarm5.md`.

## Usarla

```bash
tools/sim/celda_xarm5/run_cell.sh gui --max-rtf 1.0      # con ventana, a tiempo real
tools/sim/celda_xarm5/run_cell.sh headless               # sin ventana, lo más rápido que pueda
tools/sim/celda_xarm5/run_cell.sh stop                   # o: log
```

En el contenedor de ROS, con el mismo `ROS_DOMAIN_ID` (42 si no se indica):

```bash
ros2 launch visuomotor_bringup xarm5_real.launch.py robot_ip:=127.0.0.5 dry_run:=false \
    max_linear_speed_m_s:=0.10 max_angular_speed_rad_s:=0.67 \
    extra_params_file:=/ros/visuomotor_bringup/config/xarm5/xarm5_wrist_v2_params.yaml
python3 tools/sim/celda_xarm5/check_ros_flow.py          # HOME3, aproximación al punto de sujeción y cierre del gripper
```

Con una IP `127.x`, el launch pasa todos los nodos al reloj de la simulación (`/clock`). Con el robot real nada cambia.
Las velocidades del launch son solo para la simulación: con los 0,05 m/s del YAML el recorrido de `check_ros_flow.py` no cabe en sus
tiempos (5/7, error de 66 mm). No cambiar `xarm5_real_params.yaml`.

## Ambiente por demostración

Al abrir, el mundo está en modo **referencia** (luz de laboratorio, sin variación). Para pedir un ambiente, **con el brazo en HOME3** (si está
abajo, la herramienta cae sobre el gripper y sale empujada):

```bash
ros2 topic pub --once /sim/environment/command std_msgs/msg/String '{data: "{\"seed\": 12, \"scene\": \"outdoor\", \"conditions\": {\"lighting\": \"low_sun\", \"aruco\": [\"covered\", \"uncovered\"]}}"}'
```

| Campo | Qué hace |
|---|---|
| `seed` | El mismo pedido da siempre el mismo ambiente, en cualquier equipo y venga lo que venga antes |
| `scene` | `auto` (según la receta: 50 % y 50 %), `real_table`, `outdoor` o `reference` |
| `conditions` | Opcional: qué opción de cada grupo (tabla de abajo). Lo que falte lo sortea la semilla con los porcentajes de la receta |
| `tool`, `xy`, `yaw`, `rest_pose` | Opcionales: cuál se usa, dónde (link_base, grados), antes de correr la mesa, y sobre qué cara o posición natural. Las demás esperan escondidas |
| `raise_m` | Opcional: metros que sube la mesa. `0.104` es la elevada de v9; sin este campo, la baja (44,5 cm del suelo) |

- **`real_table`**: la mesa del laboratorio como la ve la D435i real. Mantel sacado de las fotos, posición y giro medidos con el brazo, y los
  defectos de color de la cámara. La mesa se mueve ~1 cm, como en la realidad. El suelo es el verde del mundo anterior (pedido del usuario).
- **`outdoor`**: otros cielos y soles, sombras de hojas, viento, polvo y la mesa corrida hasta 7 cm.
- Los ArUco se tapan en los dos, a medias o del todo, con papel, con un trapo o, afuera, con hojas.

Todo está en un solo archivo, `celda_xarm5.usda`: las escenas son del nodo `/World/Control/environment`, no mundos distintos.

**En el robot real, si se eleva la mesa,** hay que subir también el piso del puente (`workspace_z_min`, 0.205 para la mesa baja): 0.309 con 10,4 cm.

Lo aplicado se lee en `/sim/environment/state`: las condiciones, cuánto quedó tapado de cada ArUco, el corrimiento de la mesa y `grasp` (punto en link_base, dirección de cierre y ancho de la
herramienta elegida). `/sim/tool/grasp` publica dónde está ese punto **ahora**, medido en la física: es a donde debe ir el experto. Prueba: `check_environment.py`.

## La receta: qué porcentaje de cada cosa

`demo_recipe.yaml` dice cuántas demostraciones tocan de cada opción, en porcentajes (pedido del usuario, 2026-12-31). Se edita ese archivo, o una copia. Qué significa cada opción (qué tan alto
está el sol en `low_sun`, cuánto tapa `partial`) está en `environment_params.yaml`; esos rangos van dentro del mundo, así que después de cambiarlos hay que rehacerlo (si no, el grabador se niega).
La receta se cambia sin rehacer nada.

```bash
python3 tools/sim/celda_xarm5/demo_recipe.py --demos 500                            # cuántas tocan de cada cosa, sin abrir Isaac ni grabar
python3 tools/sim/celda_xarm5/demo_recipe.py --demos 500 --csv lote.csv             # el lote entero, una fila por demostración
python3 tools/sim/celda_xarm5/demo_recipe.py --report datasets/raw_sim/<nombre>     # lo que se grabó de verdad, contra lo pedido
```

| Grupo | Opciones | Con la receta actual |
|---|---|---|
| `tool` | las cinco | 20 % cada una |
| `table` | `low`, `raised` | 70 y 30 % |
| `scene` | `real_table`, `outdoor` | 50 y 50 % |
| `aruco` (cada uno de los dos) | `uncovered`, `partial` (30 a 70 % del marcador), `covered` (entero, con su borde) | 60, 30 y 10 % |
| `aruco_cover` | `paper`, `cloth`, `leaves` (solo afuera) | adentro 40 y 60 %; afuera 30, 45 y 25 % |
| `lighting`, adentro | `normal`, `dim`, `bright` | 100, 0 y 0 % |
| `lighting`, afuera | `full_sun`, `sun_and_clouds`, `leaf_shadow`, `low_sun`, `overcast` | 30, 15, 25, 15 y 15 % |
| `leaves_on_tool`, afuera | `none`, `one`, `several` (2 a 5) | 40, 30 y 30 % |
| `wind`, `dust`, `branch`, `passerby`, afuera | | 30/40/30, 50/50, 70/30 y 75/25 % |

- **Exactos, no en promedio:** el 10 % de 500 son 50. Los de afuera son porcentajes de las demostraciones de afuera: `full_sun` son 75 de 250, el 15 % del total.
- **Parejos:** cada herramienta recibe la misma proporción de cada cosa, y también cada mitad del lote.
- **Repetible:** la misma receta, la misma semilla y la misma cantidad dan siempre el mismo lote, y cada demostración la misma escena en cualquier equipo. `scene_sha` (en cada demostración y en cada intento
  de evaluación) resume qué quedó puesto y dónde: si dos equipos dan el mismo, vieron la misma escena.
- **Si lo que tapa no cabe** con la herramienta en ese lugar, se vuelve a sortear el lugar de la herramienta. El porcentaje no cambia.
- `aruco` habla de lo que se pone encima. En una de cada cinco posiciones la propia herramienta cae sobre parte de un ArUco: eso queda anotado aparte (`aruco_hidden_by_tool`).

**Cuánto se parece `real_table` a las fotos** (302 fotos reales; `real/compare_real.py`; detalle en
`experiments/celda_xarm5/2026-12-30_mesa_real/README.md`):

| | Real | Simulado |
|---|---|---|
| Color del mantel (RGB, mediana) | 155, 168, 168 | 157, 168, 168 |
| ArUco: negro y blanco | 49 y 158 | 50 y 160 |
| Ancho de un borde nítido | 1,05 px | 1,08 px |
| Diferencia media punto a punto | | 3 de 255 |

## Poner una herramienta escaneada

1. Copiarla junto al mundo: `tools/sim/celda_xarm5/agregar_herramienta.sh sprayer=datasets/scans/rociador/refinado_v5`. Pasa a 2048 px la textura y `orm.png`
   (rugosidad y metal de cada parte: sin ella, la herramienta se ve mate).
2. Agregarla en `cell_params.yaml`, en `herramientas`: `{nombre: sprayer, usd: celda_xarm5/herramientas/sprayer/herramienta.usda, posicion_xy_m: [0.62, 0.0], giro_deg: 0, friccion: 0.9}`. La masa, la forma de choque y el punto de sujeción vienen en el archivo. La forma de choque la hace `tools/scan/refine/colision.py` (envolventes que siguen la superficie a 0,6 mm junto al punto de sujeción): hay que repetirla si se mueve ese punto.
   - **Si rueda** (el recolector es casi un cilindro), no basta con la posición del escaneo: después de rehacer el mundo una vez, `asentar_herramienta.py` la suelta desde 24
     giros y anota dónde descansa. Su salida va a `<refinado>/rest_poses.json`; al copiar la herramienta otra vez y rehacer el mundo, cada demostración la pone en una de esas
     posiciones, por partes iguales (pedido del usuario, 2026-12-31). Las que no se quedan al ponerla de nuevo se descartan solas.
   - **Si se deja sobre cualquiera de sus dos caras** (la hoz y las dos tijeras), lo mismo: `asentar_herramienta.py` encuentra las dos y salen mitad y mitad.
   - **Si se para sobre su base** (el rociador), `base_plana_mm` en `tools/scan/capture/herramientas.yaml`: con 0,3 mm de desnivel se balancea sola y el experto falla.
3. Rehacer el mundo (abajo), compararlo con el anterior (`python3 tools/sim/celda_xarm5/compare_worlds.py ANTERIOR.usda isaac_worlds/celda_xarm5.usda`: solo tiene que cambiar lo que se quiso
   cambiar) y mirar la herramienta en varias poses y luces (`lamina_realismo.py … --en-poses 6`).
4. Ensayar el experto sin abrir Isaac, con la altura del punto de sujeción sobre `link_base` (mesa baja y elevada). Tarda segundos y avisa si el brazo
   pasaría sus límites (C23, C24) o no llegaría:

```bash
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/celda_xarm5/ensayo_numerico.py --alto 0.282 0.386
```

5. Probarla con el driver y el puente: `check_ros_flow.py --semilla 12 --herramienta sprayer --giro 150` (con `run_cell.sh` abierto). Debe dar 10/10.

**El punto de sujeción** se marca con dos clics sobre el modelo: `tools/scan/capture/run_capture.sh agarre <carpeta>`. También se puede escribir con
`tools/scan/refine/poner_sujecion.py <carpeta> --centro x y z --cierre-deg 90`. Su marco tiene x = cierre de los dedos, y = hacia las hojas, z = hacia donde se retira la garra.

- **Las hojas quedan siempre adelante** (arriba en la imagen de la muñeca), como en las demostraciones reales, aunque la muñeca tenga que girar hasta 177°.
- **Dónde conviene:** en una parte rígida, de menos de 5 cm y cerca del centro de masa. La tijera de poda se toma por un solo mango: 9 de 9 cierres aguantaron, contra
  1 de 23 cruzando los dos (`experiments/escaneo_3d/2026-12-30_cinco_herramientas/`).
- **Una herramienta con boca** (el recolector): `--mira x y z` dice hacia dónde tiene que mirar la cámara al cerrar, hacia adentro de la boca. La garra llega en esa dirección y la
  cámara termina siempre en el mismo ángulo respecto de la herramienta. Con `mira_max_deg` en `cell_params.yaml` solo aparece en las posiciones de descanso que el robot puede alinear.
- **Si un dedo bajaría sobre algo** (el gancho del recolector), se gira la dirección `--mira` alrededor de la parte que se toma y se ajusta la profundidad (`brida_m`) hasta que el dedo
  pase libre, sin mover el punto ni cerrar la garra antes. **El brazo nunca se mueve mientras la garra cierra** (usuario, 2026-12-31): hay una sola pose, `experts.meta`, y el evaluador,
  el grabador y `check_ros_flow.py` miden cuánto se movió (`brazo_al_cerrar_mm`).
- **Una parte parada** (el tubo del mango del rociador): con `--eje x y z` la garra llega perpendicular a ella. El xArm5 solo se inclina en su propio plano, así que la
  herramienta tiene que mirar al robot: `giro_robot_deg: [180, 5]` y `x_min_m` en `cell_params.yaml`. Se ensaya con `ensayo_numerico.py --alto 0.2043 0.3083 --inclinado 19.5`.

**Para ver cómo la toma:** `fotos_agarre.py` cierra la garra sobre cada herramienta y saca fotos desde afuera y con la cámara de la muñeca (`--apoyos`: una por cada posición
de la que rueda). Las de afuera muestran el acople del usuario: no subirlas a git. Sin simulador, `tools/scan/refine/ver_agarre.py` dibuja la garra sobre el modelo.

**Para ensayar sin tocar el mundo oficial:** `build_cell.py --params <otro.yaml> --out celda_ensayo.usda`, y después `MUNDO=celda_ensayo.usda grabar.sh …` o
`CELL_WORLD=<ruta en el contenedor> run_cell.sh headless`.

## Grabar demostraciones

```bash
tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v1 500                     # el lote de la receta, con dos simuladores a la vez; sin ROS ni run_cell.sh
RECIPE=otra.yaml tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v2 300    # con otros porcentajes
ONLY=250:500 tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v1 500        # la segunda mitad del mismo lote, en otro equipo
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/celda_xarm5/build_sim_dataset.py \
    datasets/demonstrations_sim_v1_xarm5.zarr datasets/raw_sim/demonstrations_sim_v1 --forward
```

- **Más rápido que el tiempo real, pero con la hora de la simulación.** Todo lleva el tiempo simulado: 20 imágenes por segundo exactas y el brazo a 120 Hz.
  El archivo es el mismo si el equipo va rápido o lento.
- **La cadena es la del robot** (experto a 20 Hz, límites del puente a 30 Hz, caja de control y física a 120 Hz), con las mismas funciones, pero sin red.
  Contra el driver y el puente reales, el brazo difiere 0,3 mm en la mediana y 3,8 mm en el peor instante (5 recorridos).
- **Cada demostración:** HOME3 con una variación pequeña, lo que le toca por la receta, un lugar sorteado en la mesa, aproximación, cierre y 2 s quieto. Después, sin grabar, levanta la
  herramienta 4 cm: si no sube con la garra, no se guarda. Las posiciones fuera del alcance del brazo se sortean de nuevo.
- **La herramienta cabe entera en la mesa** (`margen_mesa_m`), y antes de grabar comprueba que esté donde se pidió (`herramienta_corrida_max_mm`) y sin volcarse
  (`herramienta_volcada_max_deg`): si no, no graba y repite en otro lugar.
- **Nada queda atado a nada:** cada herramienta recorre todos los lugares y giros (`pose_draw.py`) y todos los ambientes (`demo_recipe.py`). El recolector aparece rodado, en cada una de sus
  posiciones naturales de descanso por igual.
- **La receta queda con los datos:** `batch.json` (receta y plan del lote) y `recipe_report.txt` (lo grabado contra lo pedido). En esa carpeta no se puede seguir con otra receta.
- **Ninguna imagen se pierde:** la cámara las entrega en una cola. Si faltara alguna, la demostración se repite.
- **Para probar el grabador sin grabar:** `record_demos.py … --rehearsal` hace todo el recorrido y no guarda nada; `tests/test_build_sim_dataset.py` comprueba el resto de la cadena (del
  experto al dataset) sin abrir Isaac. Correr los dos después de tocar el experto, el grabador o el armado del dataset.
- Si se corta, el mismo comando sigue donde quedó. Parámetros: `grabacion_params.yaml`.

## Qué se parece a lo real y qué no

| Parte | En la simulación |
|---|---|
| Control | La caja virtual habla el protocolo de la real (puertos 502 y 30001–30003), con firmware v2.5.1. Colisión C31 por desvío articular, descontado el atraso del seguimiento (umbrales nuestros, medidos en Isaac con `check_collision.py`: con la sensibilidad 3 salta con ~1 cm de recorrido bloqueado contra la mesa (puntas de la garra en la mesa, brida a 0,187 m) y no salta en movimiento libre hasta 3 rad/s; sin medir en el brazo real) y cerca cartesiana C35 (`set_reduced_tcp_boundary` + `set_fence_mode`); entran al USD al rehacer el Node Graph (`build_graph.py`) |
| Cámara | Mismos tópicos, tamaño (640 × 480), 30 imágenes/s e intrínsecos que la D435i. Profundidad en milímetros, sin el ruido ni los huecos de la real. Falta el IMU |
| Gripper | 30 N como máximo (manual). La velocidad está sin medir en el real. Al empujar la mesa con las puntas, la garra queda en su tope y cede el brazo, como en el real (`check_gripper_stop.py`). Para eso las seis juntas de la garra llevan armadura de 0,005 kg·m² (`GRIPPER_ARMATURE` en `build_robot.py`): sin ella, sus eslabones de 23–48 g no sostienen los topes y la garra se abría hasta 0,6 rad más allá de 0 |
| Cinemática | La nominal del fabricante. Tu brazo tiene su propia calibración: difiere 5 mm en HOME3 |
| Colores | Ajustados con fotos reales; acople negro. La curva de tono es lineal (la del simulador, ACES, oscurecía hasta 3 veces los tonos oscuros). Las patas de la mesa son aproximadas: la cámara no las ve |
| Herramienta | Las cinco del laboratorio, escaneadas (`experiments/escaneo_3d/2026-12-30_cinco_herramientas/`). Rígidas, salvo la tijera de fruta, que tiene bisagra y resorte. Masas y fuerza del resorte, estimadas |
| El brazo contra sí mismo | Los eslabones, el acople, la cámara y la garra chocan entre sí, y la caja de control obedece el rango por articulación que le da el puente (se detiene con C23; en la caja real falta ver con qué error). Cada demostración y cada intento anotan `self_distance_mm`, lo más cerca que estuvo: con menos de 15 mm, la demostración no se guarda |

## En otro PC

Git trae los programas, las medidas y las recetas de Docker. El mundo en sí (USD, texturas, robot y acople) está en `isaac_worlds/`, en la raíz de este repositorio, pero **no en
git**: pesa y lleva el acople sacado del CAD. Va en un paquete aparte, por croc o USB. El contenedor de Isaac monta esa carpeta en `/workspace/isaac_worlds`
(`docker/isaac/compose.yaml`); si no la monta, los programas usan el lugar de antes, `robo_imitate/xarm_bringup/isaac` (`rutas.sh`).

1. En el PC de origen: `tools/sim/celda_xarm5/pack_cell.sh` `<carpeta>` deja ahí `celda_xarm5_<fecha>_<huella>.tar.gz`. Sin carpeta, en el disco WD: `/mnt/wdc/backup_bc/isaac_respaldos/`.
2. En el PC nuevo, con GPU NVIDIA, Docker y NVIDIA Container Toolkit:

```bash
git clone https://github.com/97hackbrian/visuomotor_ros2.git ~/Documents/gits/visuomotor_ros2
W=~/Documents/gits/visuomotor_ros2/isaac_worlds; mkdir -p -m 777 $W
tar xzf celda_xarm5_<fecha>_<huella>.tar.gz -C $W && (cd $W && sha256sum -c SHA256SUMS)
mv $W/xarm5_wrist_v2.npz $W/../visuomotor_bringup/config/xarm5/self_collision/          # las formas de choque del brazo: sin ellas, ni el experto ni el puente arrancan
```

3. Crear los dos contenedores, Isaac Sim (`docker/isaac/README.md`) y ROS 2 con el driver (`docker/README.md`), y compilar el repo.
   Cada demostración y cada evaluación guardan la huella completa del mundo (`world_full_sha256`, `mundo_completo_sha256`): cuenta solo los archivos que el mundo usa, los mismos del paquete, así que tiene
   que ser igual en los dos PC.
4. Abrir la celda como en «Usarla». `check_ros_flow.py` debe dar 9/9 (10/10 con `--semilla`).

Con eso se usa el mundo. Para **rehacerlo** con los programas hace falta además el mundo anterior, de donde salen la base Husky y el suelo (`robo_imitate/xarm_bringup/isaac/new_world_3.usda` y lo que usa, 255 MB).

## Rehacer el mundo

Las medidas están en `cell_params.yaml`, cada una con su fuente. Dentro del contenedor de Isaac (tardan un segundo cada uno y no tocan
otros USD):

```bash
bash usd_python.sh build_robot.py --isaac-dir /workspace/isaac_worlds
bash usd_python.sh build_cell.py  --isaac-dir /workspace/isaac_worlds --markers visuomotor_bringup/config/realsense/table_markers.yaml
```

| Archivo | Para qué |
|---|---|
| `build_cell.py`, `build_robot.py`, `build_graph.py` | mundo, robot con la muñeca, y Node Graph |
| `virtual_control_box.py`, `control_box_node.py`, `camera_node.py`, `environment_node.py`, `leaves.py` | caja de control, cámara, ambiente y hojas que se apoyan; se copian dentro del USD |
| `check_cell.py`, `check_ros_flow.py`, `render_cell.py` | física, prueba con ROS e imágenes |
| `check_collision.py`, `check_gripper_stop.py` | choque C31 y tope de la garra |
| `demo_recipe.py` + `.yaml`, `environment_params.yaml`, `pose_draw.py` | qué le toca a cada demostración, qué significa cada opción y dónde va la herramienta |
| `check_leaves.py` | que ninguna hoja, papel ni trapo atraviese la herramienta, otra hoja, la mesa o el lugar de la garra, y que cada ArUco quede tan tapado como se pidió |
| `speed_study.py`, `jetson_loop.py` | a qué velocidad mover las demostraciones, y los retardos de la Jetson medidos en el robot real |
| `ros_policy_trials.sh`, `ros_policy_trials.py` | un modelo por toda la cadena del robot real (`policy_node`, filtro, puente y driver) contra el robot simulado. Con `DECEMBER=1`, uno entrenado con la muñeca de diciembre de 2026 (T1 a T7) |
| `try_real_model.sh` (`try_real_model.py`, `december_wrist.py`) | un modelo entrenado con el robot real, en la celda simulada: cuánto se parece la simulación a la realidad. La cámara cambió de lugar en la brida, así que sus poses se convierten; el mundo no se toca |
| `check_clearance.py` | que el robot no atraviese la rama ni la hoja que vuela, en todo su camino |
| `demo_catalog.sh` (`demo_plan.py`, `demo_catalog.py`) | el catálogo de un lote antes de grabarlo: cada caso con su nombre, su imagen y su porcentaje del total, y todas las combinaciones (PDF y CSV). Con otra receta: `RECIPE=otra.yaml`. No graba; la carpeta va fuera de git |
| `outside_view.py` | una cámara afuera del robot, solo para la sesión, para filmar |
| `showcase.sh` (`showcase.py`, `showcase_compose.py`) | videos y láminas para mostrar, pegados a la muñeca y con la distancia del brazo a sí mismo: cada herramienta por cada cara y hacia cada lado, el experto en cada escena, antes y ahora; nunca a git |
| `check_self_contact.py` | si la cinemática fallara, el brazo simulado choca de verdad consigo mismo y la caja lo detiene (C31) |
| `compare_worlds.py`, `world_fingerprint.py` | qué cambió en las herramientas entre dos mundos, y la huella del mundo con los archivos que usa (la misma en todos los equipos) |
| `experts.py`, `run_experts.py`, `ensayo_numerico.py` | demostradores expertos, su banco de pruebas con ROS (no graba demostraciones) y el ensayo sin simulador |
| `grabar.sh`, `record_demos.py`, `demo_writer.py`, `build_sim_dataset.py` | grabar demostraciones y armar el dataset de entrenamiento |
| `simulated_bridge.py` | lo que hace `xarm5_bridge`, sin ROS: lo comparten el grabador y el ensayo sin simulador |
| `tools/xarm5/collision/` | el brazo contra sí mismo: la cinemática inversa que conoce el acople, la cámara y la garra, y sus comprobaciones (15 mm como mínimo; la usan el experto y los dos puentes) |
| `real/` | medir la mesa, el mantel y la cámara en las grabaciones reales y comparar con la simulación |
| `cad2usd.py`, `usd_python.sh` | CAD a USD, y Python de USD sin abrir Isaac |

Las piezas del CAD y el mundo quedan en `isaac_worlds/` y no se versionan.
