import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Argumentos de launch -> parámetro del nodo y su tipo. Un argumento vacío no pisa el valor del YAML.
_OVERRIDES = {
    'checkpoint_path': str,
    'output_dir': str,
    'n_iterations': int,
    'resume': lambda v: v.strip().lower() in ('1', 'true', 'yes'),
    'git_commit': str,
    'seed': int,
    'spawn_regions_file': str,
    # "42,43,44" -> [42, 43, 44]: un entorno por dominio DDS, todos en el proceso del nodo
    'env_domain_ids': lambda v: [int(x) for x in v.replace(' ', '').split(',') if x != ''],
}


def _launch_setup(context, *args, **kwargs):
    config = os.path.join(
        get_package_share_directory('visuomotor_ros2'),
        'config',
        'rl_training_params.yaml'
    )
    overrides = {}
    for name, cast in _OVERRIDES.items():
        value = LaunchConfiguration(name).perform(context)
        if value != '':
            overrides[name] = cast(value)

    return [Node(
        package='visuomotor_ros2',
        executable='rl_train_node',
        name='rl_train_node',
        output='screen',
        parameters=[config, overrides],
    )]


def generate_launch_description():
    descriptions = {
        'checkpoint_path': 'Ruta absoluta al checkpoint supervisado base (vacío: el del YAML)',
        'output_dir': 'Directorio de salida de la corrida RL (vacío: el del YAML)',
        'n_iterations': 'Número de iteraciones (vacío: el del YAML)',
        'resume': 'true: continuar desde output_dir/last/ (vacío: el del YAML)',
        'git_commit': 'Commit de git que se anota en run_config.json',
        'seed': 'Semilla de la corrida (vacío: el del YAML)',
        'spawn_regions_file': 'YAML de regiones de aparición del objeto (vacío: el del YAML)',
        'env_domain_ids': 'Dominios DDS de las instancias de Isaac Sim, p. ej. "42,43,44" (vacío: el del YAML)',
    }
    args = [DeclareLaunchArgument(n, default_value='', description=d) for n, d in descriptions.items()]
    return LaunchDescription(args + [OpaqueFunction(function=_launch_setup)])
