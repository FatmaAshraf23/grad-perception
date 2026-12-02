"""Tests for monitor.py's program labels (no ROS needed): python3 -m pytest test_monitor.py -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monitor  # noqa: E402

CASES = [
    ('/usr/bin/python3 /home/dev/ros2_ws/install/state_estimation/lib/state_estimation/state_pipeline --ros-args '
     '-r __node:=state_pipeline --params-file /tmp/x.yaml', 'state_pipeline'),
    ('/opt/ros/humble/lib/nav2_amcl/amcl --ros-args -r __node:=amcl --params-file /tmp/a.yaml', 'amcl'),
    ('/opt/ros/humble/lib/nav2_map_server/map_server --ros-args -r __node:=car_map_server',
     'map_server[car_map_server]'),
    ('/usr/bin/python3 /opt/ros/humble/bin/ros2 launch state_estimation sim_localization.launch.py track:=closed1',
     'ros2 launch sim_localization.launch.py'),
    ('/usr/bin/python3 /opt/ros/humble/bin/ros2 bag play /home/dev/loadtest/bags/x --clock 100', 'ros2 bag play'),
    ('/home/apex/camenv/bin/python /home/apex/ros2_ws/src/pi_camera/cam_detect.py --source picamera2:820x616:30',
     'cam_detect.py'),
    ('python -m apex_pi_compute.run --windows 3', 'apex_pi_compute.run'),
    ('env ROS_DOMAIN_ID=1 /usr/bin/python3 /opt/ros/humble/bin/ros2 launch apex_bringup car.launch.py '
     'localization:=false', 'ros2 launch car.launch.py'),
    ('timeout -s INT -k 60 1800 bash /tmp/job.sh', 'job.sh'),
]


@pytest.mark.parametrize('cmd,want', CASES)
def test_label(cmd, want):
    assert monitor.label_of(cmd) == want


def test_kernel_thread_has_no_label():
    assert monitor.label_of('') is None
