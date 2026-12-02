# lidar_yaw — how far is the LiDAR turned on the car?

`lidar_yaw_check.py` measures the LiDAR's mounting yaw (the `laser` yaw in `sensor_mounts_car.yaml`) from a car parked
PARALLEL to a long straight wall. Why: a 1 deg yaw error = a 1 deg heading error of the whole car (contract e_psi <= 1.5
deg) and ~3.5 cm sideways at 2 m; the 28 Nov bench check (+-2 deg by eye) is not precise enough and does not carry over
to the car.

How: in each scan, the points around the chosen side (left = +90 deg, right = -90 deg) -> RANSAC line (ignores a bin
or a door frame) -> total-least-squares line -> its direction theta_L in the LiDAR frame. Over many scans: robust mean.
`yaw = -theta_L - car_angle`, where car_angle (how much the car is NOT parallel) comes from two tape measurements.

```bash
# inside the ROS container, car launch's LiDAR stage running, car parked and still, wall 0.4-2 m away on the left:
python3 lidar_yaw_check.py live --side left --scans 40 --front 0.412 --rear 0.405 --baseline 1.0
python3 lidar_yaw_check.py bag <bag_folder> --side left        # scans recorded earlier (topic /scan_a1_raw)
python3 lidar_yaw_check.py selftest                            # synthetic walls, no ROS
python3 -m pytest test_lidar_yaw_check.py -q                   # 13 tests
```
`--front / --rear`: distance from the wall to the car's side at two points `--baseline` apart. Best: a straight ~1 m
board held against the front and rear wheel on the wall side; 3 mm of tape error = 0.17 deg over 1 m (0.67 deg over the
0.257 m wheelbase). Assumes the scan is not mirrored (driver `inverted: False`, checked 28 Nov).
