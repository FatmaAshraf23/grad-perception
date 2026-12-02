"""load_replay.launch.py -- Pi load test (stage 6): our localization, obstacle and fusion nodes, fed by a REPLAYED
simulator recording that restamp_play.py publishes on the Pi's own clock (no /clock, no use_sim_time: like the
car and like our simulator runs, which also run on the normal clock).

What runs (the nodes of our simulator runs, minus the simulator and minus the simulator-only nodes):
  car_map_server + car_map_activator  the car's map (closed1) on /map, like sim_perception.launch.py's car_map
  sim_localization.launch.py, FILTERED  amcl_map_filter, AMCL + its activator, state_pipeline (ekf_local + ekf_global
                                      + state_estimate), sim_scan_relay. REMOVED (simulator only, see SIM_ONLY):
                                      fake_vehicle_sensors + fake_imu (they publish /vehicle/measured and /imu/data
                                      themselves -- zeros without a simulator, mixed with the bag's data: smoke run
                                      of 2 Dec, "WHEEL STUCK 0.00 m/s right after 4 m/s"), wheel_odometry (old
                                      comparison path, not on the car)
  obstacles.launch.py                 obstacle_node on /scan_a1 + /state_estimate
  fusion.launch.py                    fusion_node: /obstacles + /camera/detections -> /obstacles/fused
(2 Dec: the first version used `ros2 bag play --clock` + use_sim_time for every node -- each Python node then spent
~10 % of a Pi core only on /clock, and the activators could not start before the clock ran. Replaced.)
Settings via environment (defaults in brackets): LOAD_MAP [~/loadtest/maps/closed1/closed1.yaml], LOAD_TRACK
[closed1], LOAD_CALIB [the repo's Pi camera calibration].
"""
import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, LogInfo, SetLaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

HOME = os.path.expanduser('~')
MAP = os.environ.get('LOAD_MAP', f'{HOME}/loadtest/maps/closed1/closed1.yaml')
TRACK = os.environ.get('LOAD_TRACK', 'closed1')
CALIB = os.environ.get('LOAD_CALIB',
                       f'{HOME}/ros2_ws/src/tools/camera_calibration/results/calibration_1640x1232_pi.yaml')
SIM_ONLY = {'fake_vehicle_sensors', 'fake_imu', 'wheel_odometry'}


def launch_path(pkg, name):
    return os.path.join(get_package_share_directory(pkg), 'launch', name)


def include(pkg, name, args):
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(launch_path(pkg, name)),
                                    launch_arguments=list(args.items()))


def localization_without_sim_nodes():
    """sim_localization.launch.py's own actions (same parameters, same OpaqueFunctions), minus SIM_ONLY nodes."""
    spec = importlib.util.spec_from_file_location('sim_localization_launch',
                                                  launch_path('state_estimation', 'sim_localization.launch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kept, removed = [], []
    for e in mod.generate_launch_description().entities:
        exe = getattr(e, 'node_executable', None) if isinstance(e, Node) else None
        (removed if exe in SIM_ONLY else kept).append(exe if exe in SIM_ONLY else e)
    note = f'load_replay: removed simulator-only nodes {sorted(removed)} (expected {sorted(SIM_ONLY)})'
    return kept, LogInfo(msg=note if set(removed) == SIM_ONLY else 'WARNING ' + note)


def generate_launch_description():
    loc, note = localization_without_sim_nodes()
    return LaunchDescription([
        SetLaunchConfiguration('track', TRACK),          # set BEFORE sim_localization's own default (levine)
        note,
        Node(package='nav2_map_server', executable='map_server', name='car_map_server', output='screen',
             parameters=[{'yaml_filename': MAP}]),
        Node(package='state_estimation', executable='lifecycle_activator', name='car_map_activator',
             output='screen', parameters=[{'node_names': ['car_map_server']}]),
        *loc,
        include('lidar_perception', 'obstacles.launch.py', {'track': TRACK}),
        include('sensor_fusion', 'fusion.launch.py', {'mounts': 'sim', 'camera_info_file': CALIB}),
    ])
