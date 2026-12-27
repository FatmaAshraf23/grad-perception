# ESP32 (IMU + wheel encoder) on the car: check and calibrate

Copy to the Pi once: `scp tools/esp32/esp.sh tools/esp32/push.py apex@<Pi IP>:calib/`. Unplug the motor battery; the ESP32 runs from USB.

| Command (on the Pi) | What it does |
|---|---|
| `bash ~/calib/esp.sh start` / `stop` | the bridge (apex_esp_bridge) in its own container, with a recording |
| `bash ~/calib/esp.sh view 30` | IMU and wheel in words. Good: `IMU 100/s, wheel 100/s` on every line |
| `bash ~/calib/esp.sh axes "" --turn 360` | how the IMU is mounted -> `imu_axes`, `imu_yaw_deg` in car.yaml |
| `python3 ~/calib/push.py 3.0` | wheel-speed scale k: 5 pushes over 3.0 m, Enter on both marks |
| `python3 ~/calib/push.py --list` | every movement in the newest recording |

`esp.sh install` builds the bridge from `~/calib/esp/apex_esp_bridge` (a copy of this repo's apex_esp_bridge).

## Wheel-speed scale (27 Dec 2026): k = 0.920
Put it where the car reads it: `mkdir -p ~/.ros/apex_car && cp ~/ros2_ws/calib/esp/ekf_speed_scale.yaml ~/.ros/apex_car/`.
`docker/pi5/run_ros.sh` mounts `~/.ros`, so it survives the container. Backup: `calibration/`.
Use push.py and not `wheel_calib` on the car: wheel_calib also counts lifting the car back and ends a trial at every 1 s stop.
If the wheel size or the gearing is changed in the ESP32's firmware, k must be measured again.

## Encoder drops out (27 Dec 2026)
Cause: a disturbed SDA line. Cure: twist the encoder's SDA wire (insulated) around a GND wire along the whole length, keep SCL apart.
