"""Bringup del xArm5 REAL: driver UFACTORY + pose_smoother + puente seguro xarm5_bridge.

No lanza la política: se ejecuta aparte (visuomotor_ros2/inference.launch.py) cuando el brazo está listo.

Ejemplos::

    # 1) Sin hardware: robot simulado, nada se conecta (prueba de la cadena completa)
    ros2 launch visuomotor_bringup xarm5_real.launch.py simulate_robot_state:=true

    # 2) Primera conexión real: driver conectado, puente en dry-run (lee estado, NO mueve)
    ros2 launch visuomotor_bringup xarm5_real.launch.py robot_ip:=192.168.1.228

    # 3) Movimiento real (solo tras validar 2): dry_run:=false y luego `ros2 service call /xarm5_bridge/arm ...`
    ros2 launch visuomotor_bringup xarm5_real.launch.py dry_run:=false

    # 4) Teleoperación desde RViz2 en otro equipo (mismo ROS_DOMAIN_ID): este launch ya publica robot_description,
    #    TF y el marcador interactivo /xarm5_teleop; en el otro equipo: ros2 launch visuomotor_bringup xarm5_rviz.launch.py

    # 5) Free-Drive (mover el brazo a mano, modo 2): exige dry_run:=false, haber medido la carga y ~/disarm
    ros2 launch visuomotor_bringup xarm5_real.launch.py dry_run:=false free_drive_enabled:=true

Todo argumento vacío ('') toma el valor de config/xarm5/xarm5_real_params.yaml.
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

GRIPPER_TYPES = ("xarm_gripper", "vacuum", "none")


def _as_bool(text: str) -> bool:
    value = str(text).strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise ValueError(f"Valor booleano inválido: {text!r}")


def _resolve(arg_value: str, yaml_value):
    return yaml_value if str(arg_value).strip() == "" else arg_value


def _opt_float(context, name: str):
    """Argumento numérico opcional: '' -> None (se usa el YAML); si no es número, error claro."""
    text = LaunchConfiguration(name).perform(context).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{name}={text!r} no es un número") from None


def launch_setup(context, *args, **kwargs):
    share = get_package_share_directory("visuomotor_bringup")
    params_file = LaunchConfiguration("params_file").perform(context)
    with open(params_file, "r") as f:
        cfg = yaml.safe_load(f)
    drv = cfg["ufactory_driver"]["ros__parameters"]
    brg = cfg["xarm5_bridge"]["ros__parameters"]

    robot_ip = str(_resolve(LaunchConfiguration("robot_ip").perform(context), drv["robot_ip"]))
    gripper_type = str(_resolve(LaunchConfiguration("gripper_type").perform(context), brg["gripper_type"]))
    dry_run = _as_bool(_resolve(LaunchConfiguration("dry_run").perform(context), brg["dry_run"]))
    simulate = _as_bool(_resolve(LaunchConfiguration("simulate_robot_state").perform(context),
                                 brg["simulate_robot_state"]))
    free_drive = _as_bool(_resolve(LaunchConfiguration("free_drive_enabled").perform(context),
                                   brg.get("free_drive_enabled", False)))
    start_driver = _as_bool(LaunchConfiguration("start_driver").perform(context)) and not simulate
    start_smoother = _as_bool(LaunchConfiguration("start_smoother").perform(context))

    # Gemelo en Isaac Sim: la caja virtual usa una IP local (127.x) y todo va con el reloj de la simulación
    sim_arg = LaunchConfiguration("use_sim_time").perform(context).strip()
    sim_time = robot_ip.startswith("127.") if sim_arg == "" else _as_bool(sim_arg)
    clock = {"use_sim_time": sim_time}
    extra_file = LaunchConfiguration("extra_params_file").perform(context).strip()
    extra = [extra_file] if extra_file else []

    overrides = {"dry_run": dry_run, "simulate_robot_state": simulate, "gripper_type": gripper_type,
                 "free_drive_enabled": free_drive}
    for speed_arg in ("max_linear_speed_m_s", "max_angular_speed_rad_s"):
        speed = _opt_float(context, speed_arg)
        if speed is not None:
            overrides[speed_arg] = speed     # el puente valida el techo max_*_limit_* al arrancar

    if gripper_type not in GRIPPER_TYPES:
        raise ValueError(f"gripper_type={gripper_type!r} inválido. Opciones: {GRIPPER_TYPES}")
    if simulate and not dry_run:
        raise ValueError("simulate_robot_state:=true exige dry_run:=true")

    actions = []
    if start_driver:
        xarm_default_params = os.path.join(get_package_share_directory("xarm_api"), "config", "xarm_params.yaml")
        actions.append(Node(
            package="xarm_api",
            executable="xarm_driver_node",
            name="ufactory_driver",
            output="screen",
            emulate_tty=True,
            parameters=[
                xarm_default_params,   # valores por defecto del paquete oficial
                params_file,           # superposición del proyecto (servicios habilitados, report_type, ...)
                *extra,
                clock,
                {
                    "robot_ip": robot_ip,
                    "add_gripper": gripper_type == "xarm_gripper",
                    "add_vacuum_gripper": gripper_type == "vacuum",
                },
            ],
        ))

    if start_smoother:
        actions.append(Node(
            package="visuomotor_bringup",
            executable="pose_smoother.py",
            name="pose_smoother",
            output="screen",
            parameters=[LaunchConfiguration("smoother_params_file").perform(context), clock],
        ))

    actions.append(Node(
        package="visuomotor_bringup",
        executable="xarm5_bridge.py",
        name="xarm5_bridge",
        output="screen",
        emulate_tty=True,
        additional_env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},      # matrices chicas: con varios hilos, de vez en cuando un ciclo tarda de más
        parameters=[
            params_file,
            *extra,
            clock,
            overrides,
        ],
    ))

    if _as_bool(LaunchConfiguration("start_rsp").perform(context)):
        import xacro  # solo se exige si se pide la descripción del robot

        rd = cfg["xarm5_robot_description"]["ros__parameters"]
        xacro_file = os.path.join(get_package_share_directory("xarm_description"), "urdf", "xarm_device.urdf.xacro")
        mappings = {
            "dof": str(rd["dof"]),
            "robot_type": str(rd["robot_type"]),
            "hw_ns": str(rd["hw_ns"]),
            "attach_to": str(rd["attach_to"]),
            "robot_ip": robot_ip,
            "add_gripper": "true" if gripper_type == "xarm_gripper" else "false",
            "add_vacuum_gripper": "true" if gripper_type == "vacuum" else "false",
        }
        robot_description = xacro.process_file(xacro_file, mappings=mappings).toxml()
        actions.append(Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="xarm5_robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_description}, clock],
            remappings=[("joint_states", rd["joint_states_topic"])],
        ))

    if _as_bool(LaunchConfiguration("start_teleop").perform(context)):
        actions.append(Node(
            package="visuomotor_bringup",
            executable="xarm5_teleop_marker.py",
            name="xarm5_teleop_marker",
            output="screen",
            parameters=[params_file, *extra, clock],
        ))

    mode = "DRY-RUN" if dry_run else "REAL (el brazo SE MOVERÁ tras ~/arm)"
    source = "SIMULADO (sin driver)" if simulate else (f"driver -> {robot_ip}" if start_driver else "driver externo")
    summary = LogInfo(msg=f"[xarm5_real] modo={mode} | estado={source} | gripper={gripper_type} | "
                          f"reloj={'simulación (/clock)' if sim_time else 'sistema'}{' | extra=' + extra_file if extra else ''}")
    return [summary] + actions


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory("visuomotor_bringup"), "config", "xarm5", "xarm5_real_params.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=default_params,
                              description="YAML con secciones ufactory_driver, xarm5_bridge, xarm5_teleop_marker y xarm5_robot_description"),
        DeclareLaunchArgument("robot_ip", default_value="", description="IP del controlador ('' = YAML)"),
        DeclareLaunchArgument("use_sim_time", default_value="",
                              description="Reloj de la simulación ('' = solo si robot_ip es 127.x, la caja virtual de Isaac Sim)"),
        DeclareLaunchArgument("extra_params_file", default_value="",
                              description="YAML que se superpone al principal (p. ej. xarm5_wrist_v2_params.yaml)"),
        DeclareLaunchArgument("gripper_type", default_value="",
                              description="xarm_gripper | vacuum | none ('' = YAML)"),
        DeclareLaunchArgument("dry_run", default_value="", description="true = no se envían comandos ('' = YAML)"),
        DeclareLaunchArgument("simulate_robot_state", default_value="",
                              description="true = sin driver, robot simulado ('' = YAML)"),
        DeclareLaunchArgument("free_drive_enabled", default_value="",
                              description="true = habilita ~/free_drive_on/off ('' = YAML)"),
        DeclareLaunchArgument("max_linear_speed_m_s", default_value="",
                              description="Velocidad lineal máxima del puente en m/s ('' = YAML; techo max_linear_speed_limit_m_s)"),
        DeclareLaunchArgument("max_angular_speed_rad_s", default_value="",
                              description="Velocidad angular máxima del puente en rad/s ('' = YAML; techo max_angular_speed_limit_rad_s)"),
        DeclareLaunchArgument("start_driver", default_value="true",
                              description="Lanzar el driver xarm_api (false si ya corre aparte)"),
        DeclareLaunchArgument("start_smoother", default_value="true",
                              description="Lanzar pose_smoother (target_frame_raw -> target_frame)"),
        DeclareLaunchArgument("smoother_params_file", default_value=os.path.join(
            get_package_share_directory("visuomotor_bringup"), "config", "xarm5", "xarm5_pose_smoother_params.yaml"),
                              description="Parámetros de pose_smoother para el xArm5 real (min_cutoff 1.5 Hz)"),
        DeclareLaunchArgument("start_rsp", default_value="true",
                              description="robot_state_publisher con la URDF del xArm5 (RobotModel en RViz2)"),
        DeclareLaunchArgument("start_teleop", default_value="true",
                              description="Marcador interactivo para RViz2 (no publica hasta 'Seguir' + ARMADO)"),
        OpaqueFunction(function=launch_setup),
    ])
