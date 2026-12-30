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

Al abrir, el mundo está en modo **referencia** (luz de laboratorio, sin variación). Para pedir un ambiente:

```bash
ros2 topic pub --once /sim/ambiente/comando std_msgs/msg/String '{data: "{\"semilla\": 12, \"escenario\": \"auto\"}"}'
```

`escenario`: `auto`, `exterior`, `laboratorio` o `referencia`; `nivel`: 0 a 3 (opcional). La misma semilla da el mismo ambiente. Lo aplicado
se lee en `/sim/ambiente/estado` (incluye cuánto se corrió la mesa). Rangos: `ambiente_params.yaml`. Prueba: `check_environment.py`.

## Qué se parece a lo real y qué no

| Parte | En la simulación |
|---|---|
| Control | La caja virtual habla el protocolo de la real (puertos 502 y 30001–30003), con firmware v2.5.1. Colisión C31 por desvío articular (umbrales nuestros, sin validar en Isaac) y cerca cartesiana C35 (`set_reduced_tcp_boundary` + `set_fence_mode`); entran al USD al rehacer el Node Graph (`build_graph.py`) |
| Cámara | Mismos tópicos, tamaño (640 × 480), 30 imágenes/s e intrínsecos que la D435i. Profundidad en milímetros, sin el ruido ni los huecos de la real. Falta el IMU |
| Gripper | 30 N como máximo (manual). La velocidad está sin medir en el real |
| Cinemática | La nominal del fabricante. Tu brazo tiene su propia calibración: difiere 5 mm en HOME3 |
| Colores | Mantel, base y gripper, ajustados con fotos reales; acople negro. Las patas de la mesa son aproximadas: la cámara no las ve |
| Herramienta | La tijera del mundo anterior, provisoria. Se reemplaza por las cinco escaneadas |

## En otro PC

Git trae los programas, las medidas y las recetas de Docker. El mundo en sí (USD, texturas, robot y acople) **no está en git**: va en un
paquete aparte que se pasa por croc o USB, porque incluye el acople sacado del CAD.

1. En el PC de origen: `tools/sim/celda_xarm5/pack_cell.sh` deja `celda_xarm5_<fecha>.tar.gz` en `~/Documents/isaac_respaldos/`.
2. En el PC nuevo, con GPU NVIDIA, Docker y NVIDIA Container Toolkit:

```bash
git clone https://github.com/97hackbrian/visuomotor_ros2.git ~/Documents/gits/visuomotor_ros2
W=~/Documents/gits/robo_imitate/xarm_bringup/isaac; mkdir -p $W
tar xzf celda_xarm5_<fecha>.tar.gz -C $W && (cd $W && sha256sum -c SHA256SUMS)
```

3. Crear los dos contenedores, Isaac Sim (`docker/isaac/README.md`) y ROS 2 con el driver (`docker/README.md`), y compilar el repo.
4. Abrir la celda como en «Usarla». `check_ros_flow.py` debe dar 7/7.

Con eso se usa el mundo. Para **rehacerlo** con los programas hace falta además el mundo anterior (`new_world_3.usda` y lo que usa, 255 MB).

## Rehacer el mundo

Las medidas están en `cell_params.yaml`, cada una con su fuente. Dentro del contenedor de Isaac (tardan un segundo cada uno y no tocan
otros USD):

```bash
bash usd_python.sh build_robot.py --isaac-dir <robo_imitate/xarm_bringup/isaac>
bash usd_python.sh build_cell.py  --isaac-dir <...> --markers visuomotor_bringup/config/realsense/table_markers.yaml
```

| Archivo | Para qué |
|---|---|
| `build_cell.py`, `build_robot.py`, `build_graph.py` | mundo, robot con la muñeca, y Node Graph |
| `virtual_control_box.py`, `control_box_node.py`, `camera_node.py`, `environment_node.py` | caja de control, cámara y ambiente; se copian dentro del USD |
| `check_cell.py`, `check_ros_flow.py`, `render_cell.py` | física, prueba con ROS e imágenes |
| `cad2usd.py`, `usd_python.sh` | CAD a USD, y Python de USD sin abrir Isaac |

Las piezas del CAD y el mundo quedan en `robo_imitate/xarm_bringup/isaac/` y no se versionan.
