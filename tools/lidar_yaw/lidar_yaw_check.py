#!/usr/bin/env python3
"""lidar_yaw_check.py -- how far is the LiDAR turned on the car? (the laser yaw in sensor_mounts_car.yaml)

WHY: every LiDAR point is turned by the mounting yaw before AMCL, the de-skew and the obstacle node use it. A 1 deg
error is a 1 deg heading error of the whole car (the contract allows e_psi <= 1.5 deg) and ~3.5 cm sideways at 2 m.
The bench check of 28 Nov (motor side = +x, bottle placed by eye, +-2 deg) is not precise enough and does not
carry over to the car anyway (the mount decides).

HOW: park the car PARALLEL to a long straight wall, stand still, and let the LiDAR see the wall at the side
(best 0.4-2 m away, >= 1 m of wall visible). A wall is a straight line. In the LiDAR's own frame its direction is
theta_L. For a parallel car and a perfectly mounted LiDAR theta_L = 0, so
        yaw = -theta_L - car_angle
car_angle = how much the car itself is NOT parallel to the wall (0 if you trust the parking, or from two tape
measurements: --front / --rear / --baseline, see below).
Per scan: the points in a window around the chosen side (left = +90 deg, right = -90 deg in the LiDAR frame,
counter-clockwise positive as checked on 28 Nov), a RANSAC line (ignores a bin or a door frame next to the wall),
then a total-least-squares line through the inliers. Over many scans: robust mean, spread, standard error.
Assumes the scan is NOT mirrored (driver `inverted: False`, checked 28 Nov with the bottle test).

USE (inside the ROS container, the car launch's LiDAR stage running, car parked and still):
  python3 lidar_yaw_check.py live --side left [--topic /scan_a1_raw] [--scans 40]
  python3 lidar_yaw_check.py bag <bag_folder> --side left [--topic /scan_a1_raw]     (scans recorded earlier)
  python3 lidar_yaw_check.py selftest                                                  (synthetic walls, no ROS)
Parking correction (metres, optional): --front 0.412 --rear 0.405 --baseline 1.0
  front / rear = distance from the wall to the car's side at two points `baseline` apart along the car. Best: hold a
  straight board (e.g. 1 m) against the front and rear wheel on the wall side and measure the board's ends.
  Why the long board: 3 mm of tape error -> 0.17 deg over 1 m, but 0.67 deg over the 0.257 m wheelbase.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

DEG = math.pi / 180.0


# ----------------------------------------------------------------------------------------------- geometry (no ROS)
def wrap_line(t):
    """Direction of a LINE (no arrow): t and t + 180 deg are the same line -> [-90, +90) deg."""
    return (t + math.pi / 2) % math.pi - math.pi / 2


def side_points(ranges, angle_min, angle_inc, side, rmin, rmax, half_width_deg):
    """x, y (m, LiDAR frame) of the valid returns within +-half_width_deg of the chosen side."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + angle_inc * np.arange(len(r))
    centre = math.pi / 2 if side == 'left' else -math.pi / 2
    off = (a - centre + math.pi) % (2 * math.pi) - math.pi
    keep = np.isfinite(r) & (r >= rmin) & (r <= rmax) & (np.abs(off) <= half_width_deg * DEG)
    return np.column_stack([r[keep] * np.cos(a[keep]), r[keep] * np.sin(a[keep])])


def tls_line(p):
    """Total-least-squares line: the centroid + the main direction of the points (SVD)."""
    c = p.mean(axis=0)
    d = np.linalg.svd(p - c, full_matrices=False)[2][0]
    n = np.array([-d[1], d[0]])
    return c, d, n, (p - c) @ n


def ransac_inliers(p, tol, iters, rng):
    """The biggest set of points within tol of a line through two of them (None if nothing usable)."""
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(p), 2, replace=False)
        v = p[j] - p[i]
        length = math.hypot(v[0], v[1])
        if length < 0.05:                       # two neighbouring beams: direction too uncertain
            continue
        nrm = np.array([-v[1], v[0]]) / length
        inl = np.abs((p - p[i]) @ nrm) <= tol
        if best is None or inl.sum() > best.sum():
            best = inl
    return best


def fit_wall(ranges, angle_min, angle_inc, side, rmin=0.3, rmax=3.0, half_width_deg=50.0, tol=0.02,
             iters=200, min_points=30, rng=None):
    """One scan -> dict(theta, dist, n, length, rms) of the wall line, or (None, reason)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    p = side_points(ranges, angle_min, angle_inc, side, rmin, rmax, half_width_deg)
    if len(p) < min_points:
        return None, f'only {len(p)} points on the {side} side'
    inl = ransac_inliers(p, tol, iters, rng)
    if inl is None or inl.sum() < min_points:
        return None, 'no straight line with enough points'
    c, d, n, _ = tls_line(p[inl])
    inl = np.abs((p - c) @ n) <= tol               # refine once around the least-squares line
    c, d, n, resid = tls_line(p[inl])
    along = p[inl] @ d
    return dict(theta=wrap_line(math.atan2(d[1], d[0])), dist=abs(float(c @ n)), n=int(inl.sum()),
                length=float(along.max() - along.min()), rms=float(np.sqrt(np.mean(resid ** 2)))), ''


def combine(fits):
    """Robust mean over scans: drop scans more than 4 robust sigmas (or 0.5 deg) from the median."""
    th = np.array([f['theta'] for f in fits])
    med = float(np.median(th))
    mad = 1.4826 * float(np.median(np.abs(th - med)))
    keep = np.abs(th - med) <= max(4 * mad, 0.5 * DEG)
    t = th[keep]
    std = float(t.std(ddof=1)) if len(t) > 1 else float('nan')
    pick = [f for f, k in zip(fits, keep) if k]
    return dict(theta=float(t.mean()), std=std, sem=std / math.sqrt(len(t)) if len(t) > 1 else float('nan'),
                used=int(keep.sum()), rejected=int((~keep).sum()),
                dist=float(np.median([f['dist'] for f in pick])), length=float(np.median([f['length'] for f in pick])),
                rms=float(np.median([f['rms'] for f in pick])), n=int(np.median([f['n'] for f in pick])))


def car_angle(side, front, rear, baseline):
    """How much the car is turned (counter-clockwise +) relative to the wall, from two distances to the wall.
    Wall on the left: a car turned towards it has its front closer -> sin(a) = (rear - front) / baseline.
    Wall on the right: the other way round."""
    s = 1.0 if side == 'left' else -1.0
    x = s * (rear - front) / baseline
    if abs(x) >= 1.0:
        raise ValueError('front/rear differ by more than the baseline -- check the numbers')
    return math.asin(x)


def report(res, side, scans_seen, psi_car, park_text):
    yaw = -res['theta'] - psi_car
    L = [f"wall on the {side}: {res['used']} scans used, {res['rejected']} rejected (of {scans_seen} received)",
         f"  wall {res['dist']:.2f} m from the LiDAR, {res['length']:.2f} m of wall seen, ~{res['n']} points per "
         f"scan, line-fit RMS {res['rms'] * 1000:.1f} mm",
         f"  wall direction in the LiDAR frame: {res['theta'] / DEG:+.3f} deg  (spread over scans "
         f"{res['std'] / DEG:.3f} deg, standard error {res['sem'] / DEG:.3f} deg)",
         f"  car not parallel to the wall by: {psi_car / DEG:+.3f} deg {park_text}",
         f"  ==> LiDAR yaw = {yaw / DEG:+.3f} deg = {yaw:+.5f} rad   -> sensor_mounts_car.yaml, laser yaw "
         f"(check which unit that file uses)"]
    warn = []
    if res['used'] < 10:
        warn.append('fewer than 10 scans: collect more')
    if res['length'] < 0.8:
        warn.append('less than 0.8 m of wall seen: move closer or widen --half-width')
    if not 0.3 <= res['dist'] <= 2.5:
        warn.append('wall distance outside 0.3-2.5 m: precision suffers')
    if res['rms'] > 0.015:
        warn.append('line-fit RMS above 15 mm: is the wall really straight / smooth here?')
    if res['std'] > 0.5 * DEG:
        warn.append('scan-to-scan spread above 0.5 deg: was the car still?')
    if not park_text:
        warn.append('no parking correction: the result includes any angle between the car and the wall')
    L += [f'  CHECK: {w}' for w in warn] or ['  checks: all fine']
    return '\n'.join(L), yaw


# ---------------------------------------------------------------------------------------------- scan sources (ROS)
def scans_live(topic, n_scans, timeout_s):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    rclpy.init()
    node = rclpy.create_node('lidar_yaw_check')
    got = []
    node.create_subscription(LaserScan, topic, got.append, qos_profile_sensor_data)
    t0 = time.monotonic()
    while rclpy.ok() and len(got) < n_scans and time.monotonic() - t0 < timeout_s:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()
    return [(m.ranges, m.angle_min, m.angle_increment) for m in got]


def scans_bag(folder, topic):
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import LaserScan
    with open(os.path.join(folder, 'metadata.yaml')) as f:
        storage = yaml.safe_load(f)['rosbag2_bagfile_information'].get('storage_identifier', 'sqlite3')
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=folder, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    out = []
    while reader.has_next():
        _, data, _ = reader.read_next()
        m = deserialize_message(data, LaserScan)
        out.append((m.ranges, m.angle_min, m.angle_increment))
    return out


# --------------------------------------------------------------------------------------------- synthetic (tests)
def synthetic_scan(side='left', wall_dist=0.6, lidar_yaw=0.0, car_ang=0.0, noise=0.01, beams=1080,
                   wall_from=-2.0, wall_to=2.0, rng=None, box=None):
    """A scan of a straight wall (along the world x axis, y = +-wall_dist) seen by a LiDAR at the origin whose
    frame is turned by car_ang + lidar_yaw. box = (x_from, x_to, offset): a second short line `offset` m in front
    of the wall (e.g. a bin) to test that RANSAC ignores it."""
    rng = rng if rng is not None else np.random.default_rng(1)
    amin, inc = -math.pi, 2 * math.pi / beams
    a = amin + inc * np.arange(beams)
    beta = a + car_ang + lidar_yaw                      # beam direction in the world
    y_wall = wall_dist if side == 'left' else -wall_dist
    r = np.full(beams, np.inf)
    s = np.sin(beta)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = y_wall / s
        x = t * np.cos(beta)
        hit = (t > 0) & (x >= wall_from) & (x <= wall_to)
        r[hit] = t[hit]
        if box is not None:
            bx0, bx1, off = box
            yb = y_wall - off if side == 'left' else y_wall + off
            tb = yb / s
            xb = tb * np.cos(beta)
            hb = (tb > 0) & (xb >= bx0) & (xb <= bx1) & (tb < r)
            r[hb] = tb[hb]
    r = np.where(np.isfinite(r), r + rng.normal(0.0, noise, beams), np.inf)
    return r, amin, inc


def run_selftest():
    rng = np.random.default_rng(7)
    cases = [('left', 1.5, 0.0, None), ('right', -2.0, 0.0, None), ('left', 0.0, 1.0, None),
             ('left', 0.7, -0.4, (-0.3, 0.3, 0.10))]
    ok = True
    for side, yaw_deg, car_deg, box in cases:
        fits = []
        for _ in range(30):
            r, amin, inc = synthetic_scan(side, 0.6, yaw_deg * DEG, car_deg * DEG, 0.01, rng=rng, box=box)
            f, _ = fit_wall(r, amin, inc, side, rng=rng)
            fits.append(f)
        res = combine(fits)
        got = (-res['theta'] - car_deg * DEG) / DEG       # the car angle as if measured perfectly by tape
        good = abs(got - yaw_deg) < 0.1
        ok &= good
        print(f"{'ok ' if good else 'BAD'} {side:5s} true yaw {yaw_deg:+.2f} deg, car {car_deg:+.2f} deg"
              f"{', bin next to the wall' if box else ''} -> {got:+.3f} deg (spread {res['std'] / DEG:.3f})")
    print('selftest:', 'ALL OK' if ok else 'FAILED')
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['live', 'bag', 'selftest'])
    ap.add_argument('bag', nargs='?', help='bag folder (mode bag)')
    ap.add_argument('--side', choices=['left', 'right'], default='left', help='where the wall is (car frame)')
    ap.add_argument('--topic', default='/scan_a1_raw')
    ap.add_argument('--scans', type=int, default=40, help='live: how many scans to use')
    ap.add_argument('--timeout', type=float, default=30.0, help='live: give up after this many seconds')
    ap.add_argument('--rmin', type=float, default=0.3)
    ap.add_argument('--rmax', type=float, default=3.0)
    ap.add_argument('--half-width', type=float, default=50.0, help='degrees around the side (+-)')
    ap.add_argument('--tol', type=float, default=0.02, help='RANSAC inlier distance (m)')
    ap.add_argument('--front', type=float, help='parking: wall distance at the front point (m)')
    ap.add_argument('--rear', type=float, help='parking: wall distance at the rear point (m)')
    ap.add_argument('--baseline', type=float, help='parking: distance between the two points (m)')
    a = ap.parse_args(argv)
    if a.mode == 'selftest':
        return 0 if run_selftest() else 1
    if a.mode == 'bag':
        if not a.bag:
            ap.error('give the bag folder')
        scans = scans_bag(a.bag, a.topic)
    else:
        scans = scans_live(a.topic, a.scans, a.timeout)
    if not scans:
        print(f'no scans on {a.topic}')
        return 2
    rng = np.random.default_rng(0)
    fits, why = [], {}
    for ranges, amin, inc in scans:
        f, reason = fit_wall(ranges, amin, inc, a.side, a.rmin, a.rmax, a.half_width, a.tol, rng=rng)
        if f:
            fits.append(f)
        else:
            why[reason] = why.get(reason, 0) + 1
    if len(fits) < 3:
        print(f'only {len(fits)} of {len(scans)} scans gave a wall line: {why}')
        return 2
    psi, park = 0.0, ''
    if None not in (a.front, a.rear, a.baseline):
        psi = car_angle(a.side, a.front, a.rear, a.baseline)
        park = f'(front {a.front:.3f} m, rear {a.rear:.3f} m, baseline {a.baseline:.3f} m)'
    text, _ = report(combine(fits), a.side, len(scans), psi, park)
    print(text)
    if why:
        print(f'  scans without a usable wall: {why}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
