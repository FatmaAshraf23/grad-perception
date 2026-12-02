# pi_loadtest — Pi 5 combined load test (stage 6 of the new-board plan)

**Question it answers:** can the Pi 5 run our perception stack, the camera + YOLO and the planner at the same time?
It measures CPU per program, temperature / throttling, the estimator's health (modes, LAG flag) and the planner's timing.
First results (2 Dec 2026, heatsink only): Project doc `perception-progress-log-2026-12-02-pi5-loadtest.md`.

## How it works
- **Localization inputs come from a simulator recording** (no car needed): `restamp_play.py` publishes `/scan_a1`,
  `/imu/data`, `/vehicle/measured` on the Pi's OWN clock (stamps shifted so the recording starts "now"), like live sensors.
- **Our real nodes run on it**: `load_replay.launch.py` = `sim_localization.launch.py` minus its simulator-only nodes
  (`fake_imu`, `fake_vehicle_sensors`, `wheel_odometry`) + the car map server + `obstacles.launch.py` + `fusion.launch.py`.
- **Live parts**: camera + YOLO 320 (1 thread) on the host (`pi_camera/cam_detect.py`) + `detection_bridge`; the A1M8
  through the car launch's LiDAR stage in **ROS domain 1** (its `/scan_a1` must not mix with the replayed one);
  Marwan's planner benchmark (`~/pi_planning`, Docker) in a loop.
- **`monitor.py`** records every 5 s: CPU per program (from `/proc`), temperature, `throttled`, ARM clock, memory.

| File | What |
|---|---|
| `run_loadtest.sh <bag> [parts] [play_s]` | host: starts everything, waits, stops everything, writes the summary |
| `ros_part.sh` | inside the container: live LiDAR + bridge, then the replay `parts` times |
| `load_replay.launch.py` | the replayed localization / obstacle / fusion nodes |
| `restamp_play.py <bag> topics...` | plays a recording on the Pi's own clock |
| `monitor.py --out DIR` / `--summary DIR` | the measurements |
| `analyze_run.py [run]` | one summary of a run from the nodes' own report lines -> `analysis.txt` |
| `planner_timing.py` | Marwan's plans inside a time window vs the idle reference |
| `stop_loadtest.sh [--hard]` | end a test early |
| `tf_static_repeater.py` | re-sends the simulator LiDAR mount TF (est/base_link -> est/laser, 0.275 m) |

## Setup on the Pi (once)
`~/loadtest/` with these files, `bags/<recording>/`, `maps/closed1/{closed1.yaml,closed1.png}`, `ros_home/` (copies of
the simulator EKF calibration files `ekf_speed_scale.yaml`, `ekf_speed_scale_learned.yaml`, `steering_calibration.yaml`,
`vehicle_slip.yaml`; mounted as the container's `~/.ros`). Also `~/pi_planning` (Marwan's benchmark),
`~/camenv` + `~/models/best_320.onnx` (camera), the `apex-humble` image.

## Run
```bash
bash ~/loadtest/run_loadtest.sh load_closed1_4p5_20261202_194020 2 0      # full test: the 16-min recording twice
bash ~/loadtest/run_loadtest.sh load_closed1_4p5_20261202_194020 1 150    # smoke test: 150 s
CAMERA=0 PLANNER=0 LIDAR=0 bash ~/loadtest/run_loadtest.sh <bag> 1 0      # control run: our stack only
bash ~/loadtest/stop_loadtest.sh                                          # stop early (clean)
python3 ~/loadtest/analyze_run.py                                         # summary of ~/loadtest/out/latest
```
Results: `~/loadtest/out/run_<time>/` (`latest` -> the newest): `run.log`, `ros_part.log`, `ros/*.log`, `monitor/*.csv`,
`analysis.txt`.

## Lessons (2 Dec)
- Do NOT replay with `ros2 bag play --clock` + use_sim_time on the Pi: each Python node then spends ~10 % of a core on
  `/clock`, and the lifecycle activators cannot start before the clock runs. Hence `restamp_play.py`.
- `cmd &` in a script IGNORES Ctrl+C -> every background program is started through `with_ctrlc`.
- `pkill -f name` from a shell whose own command line contains `name` kills that shell -> use `'[n]ame'`.
- `ros2 topic hz` (Humble) showed no messages for best-effort topics -> use the nodes' own report lines.
- The `throttled` bits 16-19 stay set until a reboot ("has happened"); bits 0-3 are "happening now".
