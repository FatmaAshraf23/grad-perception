from glob import glob

from setuptools import find_packages, setup

package_name = 'apex_esp_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fatma',
    maintainer_email='fatmaashraf54321@gmail.com',
    description="The car's ESP32 (IMU + wheel speed over USB) to ROS 2: /imu/data and /vehicle/measured. Listens only.",
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'esp_bridge = apex_esp_bridge.bridge_node:main',
            'esp_view = apex_esp_bridge.esp_view:main',
            'esp_axes = apex_esp_bridge.esp_axes:main',
            'fake_esp = apex_esp_bridge.fake_esp:main',
        ],
    },
)
