"""D435i con el perfil de escaneo (config/realsense/d435i_scan_params.yaml): color 1920x1080 y profundidad 1280x720 a 15 Hz,
alineada al color. Publica en /camera/camera/... como d435i_camera.launch.py; lo consume tools/scan/capture/scan_capture.py."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('visuomotor_bringup'), 'config', 'realsense', 'd435i_scan_params.yaml')
    return LaunchDescription([Node(package='realsense2_camera', executable='realsense2_camera_node', name='camera',
                                   namespace='camera', parameters=[config], output='screen')])
