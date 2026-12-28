"""esp_bridge.launch.py -- the ESP32 bridge alone (the car launch starts it too, with the settings of car.yaml).

  ros2 launch apex_esp_bridge esp_bridge.launch.py imu_axes:="x y z" [port:=/dev/ttyACM0] [record:=/path/new_file.raw]
      [enable_commands:=true]     sends /pre_drive to the motor after /esp/arm
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    text = {n: ParameterValue(LaunchConfiguration(n), value_type=str) for n in ('port', 'imu_axes', 'record')}
    text['enable_commands'] = ParameterValue(LaunchConfiguration('enable_commands'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='auto', description='auto = find the ESP32 by its USB name'),
        DeclareLaunchArgument('imu_axes', default_value='x y z', description="IMU axes for the car's front, left, up"),
        DeclareLaunchArgument('record', default_value='', description="file for the raw bytes ('' = none)"),
        DeclareLaunchArgument('enable_commands', default_value='false', description='true = may drive the car'),
        Node(package='apex_esp_bridge', executable='esp_bridge', name='esp_bridge', output='screen', parameters=[text]),
    ])
