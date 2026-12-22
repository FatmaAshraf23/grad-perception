# apex_esp_bridge — the ESP32 (IMU + wheel speed) to ROS 2

The car's ESP32 measures the IMU (MPU-6050) and the wheel speed (magnetic encoder) 100 times a second and sends them
over USB. This package turns those bytes into the two topics our estimator already reads in the simulator:

| topic | type | content |
|---|---|---|
| `/imu/data` | `sensor_msgs/Imu` | gyro (rad/s) + accelerometer (m/s², standing still: z = +9.8), car axes: x forward, y left, z up |
| `/vehicle/measured` | `ackermann_msgs/AckermannDriveStamped` | `drive.speed` m/s (+ forward), `drive.steering_angle` rad (+ left, the COMMANDED angle; 0 while disarmed) |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | 1 / s: connected?, restarts, IMU healthy?, why samples were not used |

`header.stamp` is the time the sample was **taken**, in the Pi's clock (`clock_map.py`, ~0.1 ms).

**It only listens.** The port is opened read-only: it cannot send commands to the motor or the steering.

## Start
```
ros2 run apex_esp_bridge esp_bridge --ros-args -p imu_axes:="x y z" [-p port:=/dev/ttyACM0] [-p record:=~/esp_01.raw]
ros2 launch apex_bringup car.launch.py esp:=true          # with the settings of car.yaml (esp section)
ros2 run apex_esp_bridge esp_view                         # what the sensors say, in words
ros2 run apex_esp_bridge esp_axes ~/esp_01.raw --drive 2.0 --turn 360    # how the IMU is mounted (below)
```
In Docker the port must be passed in (e.g. `-v /dev:/dev --device-cgroup-rule 'c 166:* rmw'` for a USB cable that
can be pulled and plugged in again).

## The rules (why a sample is NOT published)
Seen in the real recordings of 8 Dec 2026 — details in `samples.py`:
- the IMU did not answer and the ESP32 repeated its **last values** (8.6 s once): only new sample times count
- the same six numbers three times in a row (frozen / sleeping IMU)
- the firmware says the IMU is **not healthy**, or is **settling** (2 s after it starts)
- the wheel sample is marked invalid
- the data and timing halves of a pair do not match, or the CRC is wrong

A sample that must not be used is **missing, never 0**: the estimator has tested rules for missing data.

## IMU axes (`imu_axes`, `imu_yaw_deg`)
Today's firmware never marks the IMU "valid" because its mounting is not confirmed. We confirm it ourselves:
record (`-p record:=...`) while doing, each followed by ≥ 4 s without touching the car:
flat → front lifted → flat → left side lifted → flat → a full turn to the left → pushed forward over a taped distance.
`esp_axes` prints `imu_axes` (whole 90° steps, for car.yaml `esp`) and `imu_yaw_deg` (the few degrees left over, for
car.yaml `vehicle`), checks itself (front and left must be 90° apart, right-handed, 9.8 m/s²) and also reports the
turn and the distance (gyro and wheel scale).

## Tests
```
python3 test/test_esp_bridge.py     # no ROS: decoder (= the embedded team's on clean + damaged bytes), rules, clocks,
                                    # port, recordings of 8 Dec, mounting check for all 24 mountings
python3 test/test_bridge_node.py    # ROS: the node with a pretend ESP32 (fake_esp), cable pulled, restart, IMU silent
```
