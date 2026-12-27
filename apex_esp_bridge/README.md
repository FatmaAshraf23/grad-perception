# apex_esp_bridge — the ESP32 (IMU + wheel speed) to ROS 2

The car's ESP32 measures the IMU (MPU-6050) and the wheel speed (magnetic encoder) 100 times a second and sends them
over USB. This package turns those bytes into the two topics our estimator already reads in the simulator:

| topic | type | content |
|---|---|---|
| `/imu/data` | `sensor_msgs/Imu` | gyro (rad/s) + accelerometer (m/s², standing still: z = +9.8), car axes: x forward, y left, z up |
| `/vehicle/measured` | `ackermann_msgs/AckermannDriveStamped` | `drive.speed` m/s (+ forward), `drive.steering_angle` rad (+ left, the COMMANDED angle; 0 while disarmed) |
| `/embedded/native_latch` | `std_msgs/String` (JSON) | the steering and acceleration **command the ESP32 is using** (not a measurement), for the supervisor and the MPC. Only from firmware profile 12, only while armed (`latch.py`) |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | 1 / s: connected?, restarts, IMU healthy?, why samples were not used |

`header.stamp` is the time the sample was **taken**, in the Pi's clock (`clock_map.py`, ~0.1 ms).

**By default it only listens.** The port is opened read-only: it cannot send commands to the motor or the steering.

## Driving (`enable_commands:=true`)
Needs firmware profile 12 (command timeout + output frame). The rules are in `command_link.py`.

| name | type | what |
|---|---|---|
| `/pre_drive` | `AckermannDriveStamped`, in | the supervisor's command: `steering_angle` rad (+ left), `acceleration` m/s². `speed` is not used |
| `/supervisor/selection` | `String` (JSON), in | whose command it is → `source` in `/embedded/native_latch` |
| `/embedded/actuator_status` | `String` (JSON), out | 20 / s: `ready`, `estop_clear`, `expiry_ready` for the supervisor's launch. Needs `vehicle_profile_sha256` |
| `/esp/arm`, `/esp/disarm` | `std_srvs/Trigger` | a person unlocks / stops the motor and the steering |

- Only `/esp/arm` arms, never the program itself. Refused while the car moves, without drive commands, or when the
  command asks to accelerate.
- No command for 150 ms → brake with the steering held, then disarmed.
- Cable out, ESP32 restarted, no answer for 80 ms or no wheel speed → nothing more is sent; the ESP32 stops by itself
  after 100 ms. After every stop a person must arm again.
- `estop_clear` is false: no emergency stop is connected to the ESP32. `assume_estop_clear:=true` pretends it is
  released. Only for tests and raised wheels.
- It is NOT an emergency stop: if the ESP32's own program freezes, only cutting the motor power stops the car.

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
                                    # port, native_latch, recordings of 8 Dec, mounting check for all 24 mountings
python3 test/test_command_link.py   # no ROS: arming, driving, every way to stop, with a pretend ESP32 that answers
python3 test/test_drive_node.py     # ROS: the same through the topics and services
                                    # both with APEX_FW_LIB=<firmware built for the PC>: against the real firmware code
python3 test/test_bridge_node.py    # ROS: the node with a pretend ESP32 (fake_esp), cable pulled, restart, IMU silent
```
