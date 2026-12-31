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
    max_linear_speed_m_s:=0.15 max_angular_speed_rad_s:=1.0 \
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
ros2 topic pub --once /sim/ambiente/comando std_msgs/msg/String '{data: "{\"semilla\": 12, \"escenario\": \"auto\"}"}'
```

| Campo | Qué hace |
|---|---|
| `semilla` | La misma semilla da el mismo ambiente |
| `escenario` | `auto` (50 % `mesa_real`, 50 % `exterior`), `mesa_real`, `exterior` o `referencia` |
| `nivel` | 0 a 3, opcional: cuánta variación |
| `herramienta`, `xy`, `giro` | Opcionales: cuál se usa y dónde (link_base, grados), antes de correr la mesa. Las demás esperan escondidas |
| `elevacion` | Opcional: metros que sube la mesa. `0.104` es la elevada de v9; sin este campo, la baja (44,5 cm del suelo) |

- **`mesa_real`**: la mesa del laboratorio como la ve la D435i real. Mantel sacado de las fotos, posición y giro medidos con el brazo, y los
  defectos de color de la cámara. La mesa se mueve ~1 cm, como en la realidad. El suelo es el verde del mundo anterior (pedido del usuario).
- **`exterior`**: otros cielos y soles, sombras de hojas, viento, polvo y la mesa corrida hasta 7 cm.
- Los ArUco se tapan al azar en los dos.

Todo está en un solo archivo, `celda_xarm5.usda`: los modos son del nodo `/World/Control/ambiente`, no mundos distintos.

**En el robot real, si se eleva la mesa,** hay que subir también el piso del puente (`workspace_z_min`, 0.205 para la mesa baja): 0.309 con 10,4 cm.

Lo aplicado se lee en `/sim/ambiente/estado`: corrimiento de la mesa y `sujecion` (punto en link_base, dirección de cierre y ancho de la
herramienta elegida). `/sim/herramienta/sujecion` publica dónde está ese punto **ahora**, medido en la física: es a donde debe ir el experto.
Rangos: `ambiente_params.yaml`. Prueba: `check_environment.py`.

**Cuánto se parece `mesa_real` a las fotos** (302 fotos reales; `real/compare_real.py`; detalle en
`experiments/celda_xarm5/2026-12-30_mesa_real/README.md`):

| | Real | Simulado |
|---|---|---|
| Color del mantel (RGB, mediana) | 155, 168, 168 | 157, 168, 168 |
| ArUco: negro y blanco | 49 y 158 | 50 y 160 |
| Ancho de un borde nítido | 1,05 px | 1,08 px |
| Diferencia media punto a punto | | 3 de 255 |

## Poner una herramienta escaneada

1. Copiarla junto al mundo: `tools/sim/celda_xarm5/agregar_herramienta.sh rociador=datasets/scans/rociador/refinado`. Pasa la textura a 2048 px.
2. Agregarla en `cell_params.yaml`, en `herramientas`: `{nombre: rociador, usd: celda_xarm5/herramientas/rociador/herramienta.usda, posicion_xy_m: [0.62, 0.0], giro_deg: 0, friccion: 0.9}`. La masa, la forma de choque y el punto de sujeción vienen en el archivo. La forma de choque la hace `tools/scan/refine/colision.py` (envolventes que siguen la superficie a 0,6 mm junto al punto de sujeción): hay que repetirla si se mueve ese punto.
   - **Si rueda** (el recolector es casi un cilindro), no basta con la posición del escaneo: después de rehacer el mundo una vez, `asentar_herramienta.py` la suelta desde 24
     giros y anota dónde descansa. Su salida va a `<refinado>/apoyos.json`; al copiar la herramienta otra vez y rehacer el mundo, cada demostración la pone en una de esas
     posiciones, al azar (pedido del usuario, 2026-12-31).
   - **Si se deja sobre cualquiera de sus dos caras** (la hoz y las dos tijeras), lo mismo: `asentar_herramienta.py` encuentra las dos y salen mitad y mitad.
   - **Si se para sobre su base** (el rociador), `base_plana_mm` en `tools/scan/capture/herramientas.yaml`: con 0,3 mm de desnivel se balancea sola y el experto falla.
3. Rehacer el mundo (abajo).
4. Ensayar el experto sin abrir Isaac, con la altura del punto de sujeción sobre `link_base` (mesa baja y elevada). Tarda segundos y avisa si el brazo
   pasaría sus límites (C23, C24) o no llegaría:

```bash
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/celda_xarm5/ensayo_numerico.py --alto 0.282 0.386
```

5. Probarla con el driver y el puente: `check_ros_flow.py --semilla 12 --herramienta rociador --giro 150` (con `run_cell.sh` abierto). Debe dar 9/9.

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
tools/sim/celda_xarm5/grabar.sh demonstrations_sim_v1 500 --elevada 0.3        # dos simuladores a la vez; sin ROS ni run_cell.sh
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/celda_xarm5/build_sim_dataset.py \
    datasets/demonstrations_sim_v1_xarm5.zarr datasets/raw_sim/demonstrations_sim_v1 --forward
```

- **Más rápido que el tiempo real, pero con la hora de la simulación.** Todo lleva el tiempo simulado: 20 imágenes por segundo exactas y el brazo a 120 Hz.
  El archivo es el mismo si el equipo va rápido o lento.
- **La cadena es la del robot** (experto a 20 Hz, límites del puente a 30 Hz, caja de control y física a 120 Hz), con las mismas funciones, pero sin red.
  Contra el driver y el puente reales, el brazo difiere 0,3 mm en la mediana y 3,8 mm en el peor instante (5 recorridos).
- **Cada demostración:** HOME3 con una variación pequeña, ambiente y posición del sorteo, aproximación, cierre y 2 s quieto. Después, sin grabar, levanta la
  herramienta 4 cm: si no sube con la garra, no se guarda. Las posiciones fuera del alcance del brazo se sortean de nuevo.
- **La herramienta cabe entera en la mesa** (`margen_mesa_m`), y antes de grabar comprueba que esté donde se pidió (`herramienta_corrida_max_mm`) y sin volcarse
  (`herramienta_volcada_max_deg`): si no, no graba y repite en otro lugar.
- **El sorteo no ata nada con nada** (`sorteo.py`): cada herramienta recorre todos los lugares, giros, alturas de mesa y ambientes. El recolector aparece rodado al azar, en una de sus
  posiciones naturales de descanso.
- **Ninguna imagen se pierde:** la cámara las entrega en una cola. Si faltara alguna, la demostración se repite.
- Se turnan todas las herramientas del mundo: 500 demostraciones son 100 de cada una.
- **Para probar el grabador sin grabar:** `record_demos.py … --ensayo` hace todo el recorrido y no guarda nada; `tests/test_build_sim_dataset.py` comprueba el resto de la cadena (del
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

## En otro PC

Git trae los programas, las medidas y las recetas de Docker. El mundo en sí (USD, texturas, robot y acople) está en `isaac_worlds/`, en la raíz de este repositorio, pero **no en
git**: pesa y lleva el acople sacado del CAD. Va en un paquete aparte, por croc o USB. El contenedor de Isaac monta esa carpeta en `/workspace/isaac_worlds`
(`docker/isaac/compose.yaml`); si no la monta, los programas usan el lugar de antes, `robo_imitate/xarm_bringup/isaac` (`rutas.sh`).

1. En el PC de origen: `tools/sim/celda_xarm5/pack_cell.sh` `<carpeta>` deja ahí `celda_xarm5_<fecha>.tar.gz`. Sin carpeta, en el disco WD: `/mnt/wdc/backup_bc/isaac_respaldos/`.
2. En el PC nuevo, con GPU NVIDIA, Docker y NVIDIA Container Toolkit:

```bash
git clone https://github.com/97hackbrian/visuomotor_ros2.git ~/Documents/gits/visuomotor_ros2
W=~/Documents/gits/visuomotor_ros2/isaac_worlds; mkdir -p -m 777 $W
tar xzf celda_xarm5_<fecha>.tar.gz -C $W && (cd $W && sha256sum -c SHA256SUMS)
```

3. Crear los dos contenedores, Isaac Sim (`docker/isaac/README.md`) y ROS 2 con el driver (`docker/README.md`), y compilar el repo.
4. Abrir la celda como en «Usarla». `check_ros_flow.py` debe dar 8/8 (9/9 con `--semilla`).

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
| `virtual_control_box.py`, `control_box_node.py`, `camera_node.py`, `environment_node.py` | caja de control, cámara y ambiente; se copian dentro del USD |
| `check_cell.py`, `check_ros_flow.py`, `render_cell.py` | física, prueba con ROS e imágenes |
| `check_collision.py`, `check_gripper_stop.py` | choque C31 y tope de la garra |
| `experts.py`, `run_experts.py`, `ensayo_numerico.py` | demostradores expertos, su banco de pruebas con ROS (no graba demostraciones) y el ensayo sin simulador |
| `grabar.sh`, `record_demos.py`, `demo_writer.py`, `build_sim_dataset.py` | grabar demostraciones y armar el dataset de entrenamiento |
| `simulated_bridge.py` | lo que hace `xarm5_bridge`, sin ROS: lo comparten el grabador y el ensayo sin simulador |
| `real/` | medir la mesa, el mantel y la cámara en las grabaciones reales y comparar con la simulación |
| `cad2usd.py`, `usd_python.sh` | CAD a USD, y Python de USD sin abrir Isaac |

Las piezas del CAD y el mundo quedan en `isaac_worlds/` y no se versionan.
