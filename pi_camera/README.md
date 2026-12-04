# pi_camera — the car's camera + cone detector on the Pi host

The Raspberry Pi Camera V2 (IMX219, CSI) works only through Raspberry Pi's libcamera / picamera2, which run on
Raspberry Pi OS — not in our Ubuntu 22.04 ROS 2 container. So (decision 2026-11-08):

```
Pi host (Raspberry Pi OS)                                  ROS container (apex-humble, --net=host)
  cam_detect.py: picamera2 -> YOLO (ONNX, CPU) --UDP 5600-->  camera_publisher detection_bridge
  stamp = the moment the picture was TAKEN                    -> /camera/detections (CameraDetectionArray)
                                                              -> /camera/camera_info (the calibration)
                                                              -> sensor_fusion fusion_node -> /obstacles/fused
```

Only the boxes cross over (a 640 × 480 picture is ~0.9 MB; boxes are ~200 bytes). If YOLO is slower than the camera,
old frames are skipped, never queued.

## Files
| File | What |
|---|---|
| `cam_detect.py` | the loop: source → detector → UDP; stats every 5 s |
| `sources.py` | `picamera2` (the car), `folder`, `video` (laptop tests); each frame stamped in CLOCK_REALTIME ns |
| `detectors.py` | `onnx:<file>:<imgsz>[:<threads>]` (CPU; 2 threads if not given), `ultralytics:<file>` (laptop reference), `none` (timing tests) |
| `../camera_publisher/camera_publisher/detection_packet.py` | the UDP packet (shared by both sides) |
| `test_pi_camera.py` | 27 checks without a Pi or ROS |
| `compare_onnx.py` | ONNX vs ultralytics vs the labels on real pictures |
| `probe_packet.py` | latency test: one tiny grey picture (80 × 60) + its stamp per UDP datagram (cam_detect → led_probe) |
| `led_flash.py` | latency test: switches the green ACT LED at random moments, each switch timed to ~0.01 ms (alone: the LED check) |
| `led_probe.py` | latency test: blinks the LED and records every tiny picture + every switch (latency_probe's folder format) |
| `test_led_flash.py`, `test_led_probe.py` | pytest, no Pi: a fake LED folder, a fake camera with planted early stamps |

## On the car (steps; not yet run on our Pi)
1. **Model, on the laptop:** `yolo export model=best.pt format=onnx imgsz=320 opset=12` → `best.onnx` (rename
   `best_320.onnx`). Copy it to the Pi's `~/models/` (`mkdir -p ~/models` on the Pi first):
   `scp best_320.onnx apex@<pi ip>:~/models/`.
2. **Python on the Pi host** (picamera2 comes with Raspberry Pi OS):
   `python3 -m venv --system-site-packages ~/camenv && ~/camenv/bin/pip install onnxruntime opencv-python-headless`
   (`--system-site-packages` so the venv still sees picamera2.) Check: `~/camenv/bin/python -c "import picamera2, onnxruntime"`.
3. **Calibrate the camera first** (camera_calibration/README, Pi section) → `calibration_1640x1232_pi.yaml`, and copy
   it into the workspace on the Pi.
4. **Start the bridge in the container:**
   `ros2 run camera_publisher detection_bridge --ros-args -p camera_info_file:=<path>/calibration_1640x1232_pi.yaml`
5. **Start the camera on the host:**
   `~/camenv/bin/python ~/ros2_ws/src/pi_camera/cam_detect.py --source picamera2:820x616:10 --detector onnx:$HOME/models/best_320.onnx:320:1 --exposure-us 4000 --gain 4`
   It streams the full sensor view (mode 1640 × 1232, the calibrated framing) shrunk to 820 × 616, at **10 pictures/s**
   (4 Dec: YOLO keeps up with every picture -- boxes 90 ms after the picture, 0.81 core; at 30/s it skips pictures and
   is slower: 108 ms, 1.1 cores).
   YOLO runs with **1 thread** (`:320:1`, 4 Dec): with the rest of the car keeping ~2 cores busy, 2 threads sent the
   boxes 23 ms sooner (68 vs 91 ms), but they need 2 free cores at the same moment and almost doubled the p99
   response of a 50 Hz control-loop stand-in (5.5 -> 10.4 ms); with 1 thread it stayed at 5.5 ms (5.4 without
   YOLO). Revisit with the fan, or when the AI HAT takes YOLO off the CPU.
6. **Check:** the bridge's 5-s line (pictures/s, picture → published latency, dropped / lost); `ros2 topic hz /camera/detections`.
7. **Measure the delay:** the LED test below (or `sensor_fusion latency_probe` with a screen) → `--stamp-offset-ms`
   (or the fusion's `camera_delay_s`).

## Latency test with the green LED (no screen needed, 2026-12-02)
How late (or early) are the picture stamps? The fusion places a cone box where the car was at its picture's stamp.
1. Camera with the probe on (add the real `--detector` to measure under load):
   `~/camenv/bin/python cam_detect.py --source picamera2:820x616:30 --detector none --exposure-us 4000 --gain 4 --probe-port 5601`
2. Point the camera at the Pi's green LED from ~5 cm (blurry is fine; holding it by hand is fine).
3. `~/camenv/bin/python led_probe.py --seconds 75 --note idle` → `~/latency_tests/led_<time>/` (+ `view.png`: what the camera saw).
   The LED loses its SD-card blinking (trigger `mmc0`) until `echo mmc0 | sudo tee /sys/class/leds/ACT/trigger` or a reboot.
   On our Pi 5 the green LED lights when **0** is written to its brightness file (found 2 Dec); the analysis reads
   which way round it is from the pictures, so nothing needs setting.
4. Analyse: `python3 -m sensor_fusion.latency_probe --analyze <folder>` (laptop, folder copied) or
   `ros2 run sensor_fusion latency_probe --analyze <folder>` (container). The report ends with the correction:
   `--stamp-offset-ms` = minus the measured offset (it is added to every stamp).
   First result (2 Dec, Pi idle, LED 39 % down the picture): stamps **1.3 ms early** (sharp estimate; median
   method -4.3 +- 2.1 ms) -- the camera's stamps are good to a few ms.

Exposure: fixed (no auto exposure); 4 ms limits motion blur at speed; raise the gain (or the light) if pictures are dark.
Clocks: the host and the container share the kernel, so their CLOCK_REALTIME is the same; the bridge drops packets
older than 0.5 s and logs stamps in the future.
