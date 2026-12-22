"""esp_axes.py -- how is the IMU mounted on the car? From one recording of a few simple movements. No ROS.

    ros2 run apex_esp_bridge esp_axes <recording.raw> [--drive 2.00] [--turn 360]

THE MOVEMENTS, each followed by >= 4 s without touching the car:
    1. flat on the floor            2. FRONT lifted (book under the front wheels)     3. flat
    4. LEFT side lifted             5. flat
    6. turned to the LEFT by hand (a full turn is best: start and end are easy to see on a floor-tile line)
    7. pushed straight FORWARD over a taped distance

HOW IT WORKS: an accelerometer at rest measures the push of the floor, 9.8 m/s^2 straight UP. In the IMU's own axes:
    flat           -> the direction of the car's UP
    front lifted   -> UP now leans a little towards the car's FRONT: the part that was added is the car's front axis
    left lifted    -> the same for the car's LEFT axis
Front and left are measured independently, so they check each other: they must be 90 deg apart, and front, left, up must
form a right-handed set (else a movement was done in another order). Result:
    imu_axes      which IMU axis is front / left / up (whole 90 deg steps)      -> car.yaml, esp section
    imu_yaw_deg   what is left over: the board sits a few degrees askew         -> car.yaml, vehicle section
"""
import argparse
import itertools
import math
import sys

import numpy as np

from apex_esp_bridge.core import BridgeCore
from apex_esp_bridge.raw_log import read_raw_log
from apex_esp_bridge.samples import ImuSample, parse_axes

DEG = 180.0 / math.pi
FLAT_DEG, MAX_TILT_DEG = 3.0, 50.0
MIN_STILL_S = 1.5


def load(path):
    """-> imu [n, 7] (t, gyro, accel in the IMU's OWN axes), wheel [m, 2] (t, speed), the core (for its counters)"""
    core = BridgeCore('x y z')
    imu, wheel = [], []
    for raw, diff, data in read_raw_log(path):
        for stamp, s in core.feed(data, raw, 0):
            t = stamp * 1e-9
            if isinstance(s, ImuSample):
                imu.append((t, *s.gyro, *s.accel))
            else:
                wheel.append((t, s.speed))
    return np.array(imu).reshape(-1, 7), np.array(wheel).reshape(-1, 2), core


def still_segments(imu, wheel, win=0.25):
    """[(t_start, t_end)] where neither the gyro, the accelerometer nor the wheel show any movement."""
    t = imu[:, 0]
    if len(t) < 50:
        return []
    edges = np.arange(t[0], t[-1], win)
    n = len(edges)
    k = np.clip(((t - t[0]) / win).astype(int), 0, n - 1)
    cnt = np.bincount(k, minlength=n)
    mean = np.stack([np.bincount(k, imu[:, i], n) / np.maximum(cnt, 1) for i in range(1, 7)], 1)
    var = np.stack([np.bincount(k, imu[:, i] ** 2, n) / np.maximum(cnt, 1) for i in range(1, 7)], 1) - mean ** 2
    sd = np.sqrt(np.maximum(var, 0))
    moved = np.zeros(n, bool)
    if len(wheel):
        kw = np.clip(((wheel[:, 0] - t[0]) / win).astype(int), 0, n - 1)
        moved = np.bincount(kw, np.abs(wheel[:, 1]) > 0.03, n) > 1
    calm = (cnt >= 5) & (sd[:, :3].max(1) < 0.02) & (sd[:, 3:].max(1) < 0.12) & ~moved
    rest = np.median(mean[calm, :3], 0) if calm.any() else np.zeros(3)
    calm &= np.abs(mean[:, :3] - rest).max(1) < 0.03       # a slow, even turn is calm too, but not at the bias
    out, s = [], None
    for i in range(n + 1):
        same = i < n and calm[i] and (s is None or np.linalg.norm(mean[i, 3:] - mean[s, 3:]) < 0.25)
        if same and s is None:
            s = i
        elif not same and s is not None:
            if (i - s) * win >= MIN_STILL_S:
                out.append((edges[s] + 0.1, edges[s] + (i - s) * win - 0.1))
            s = i if i < n and calm[i] else None
    return out


def unit(v):
    return v / np.linalg.norm(v)


def find_mounting(ups):
    """ups: unit vectors of UP in IMU axes, one per still segment, in order. -> dict or raises ValueError (why not)."""
    up = unit(np.asarray(ups[0]))
    tilt = [math.degrees(math.acos(np.clip(u @ up, -1, 1))) for u in ups]
    lean = [None if a < FLAT_DEG or a > MAX_TILT_DEG else unit(u - (u @ up) * up) for u, a in zip(ups, tilt)]
    first = next((i for i, v in enumerate(lean) if v is not None), None)
    if first is None:
        raise ValueError('the car was never tilted: lift the front, then the left side (3 to 50 degrees)')
    front = lean[first]
    second = next((i for i in range(first + 1, len(ups)) if lean[i] is not None
                   and abs(math.degrees(math.asin(np.clip(lean[i] @ front, -1, 1)))) < 45), None)
    if second is None:
        raise ValueError('only one lifted side found: lift the FRONT, put it down, then lift the LEFT side')
    left = lean[second]
    apart = math.degrees(math.acos(np.clip(front @ left, -1, 1)))
    if np.cross(front, left) @ up < 0:
        raise ValueError('front and left are swapped (mirror image): lift the FRONT first, then the LEFT side')
    x = unit(front + np.cross(left, up))                    # front from both measurements
    R = np.stack([x, np.cross(up, x), up])                  # rows: car front, left, up in IMU axes
    best = max(('%s%s %s%s %s%s' % (s[0], a[0], s[1], a[1], s[2], a[2])
                for a in itertools.permutations('xyz') for s in itertools.product(('', '-'), repeat=3)),
               key=lambda txt: _fit(txt, R))
    P = _matrix(best)
    rest = R @ P.T                                          # car axes = rest * axes after imu_axes: almost no turn
    # as ekf_node uses it: how far the IMU's x axis is turned to the LEFT of the car's front
    yaw = math.degrees(math.atan2(rest[1, 0] - rest[0, 1], rest[0, 0] + rest[1, 1]))
    return dict(imu_axes=best, imu_yaw_deg=yaw,
                board_tilt_deg=math.degrees(math.acos(np.clip(rest[2, 2], -1, 1))), apart_deg=apart, tilts=tilt,
                front_i=first, left_i=second)


def _matrix(txt):
    m = np.zeros((3, 3))
    for row, (i, s) in enumerate(parse_axes(txt)):
        m[row, i] = s
    return m


def _fit(txt, R):
    try:
        return float(np.sum(_matrix(txt) * R))
    except ValueError:                                      # mirror images
        return -9.0


def evaluate(imu, wheel, drive_m=None, turn_deg=None):
    """-> (lines of text, ok, result dict)"""
    out, ok = [], True
    seg = still_segments(imu, wheel)
    t0 = imu[0, 0] if len(imu) else 0.0
    if len(seg) < 3:
        return [f'only {len(seg)} calm stretches found: leave the car alone for >= 4 s after every movement'], False, {}
    k = [(imu[:, 0] >= a) & (imu[:, 0] <= b) for a, b in seg]
    acc = [imu[m, 4:7].mean(0) for m in k]
    bias = np.median(np.array([imu[m, 1:4].mean(0) for m in k]), 0)
    g = [float(np.linalg.norm(a)) for a in acc]
    try:
        r = find_mounting([unit(a) for a in acc])
    except ValueError as e:
        lines = [f'  {a - t0:5.1f} .. {b - t0:5.1f} s calm, UP = ' + ' '.join(f'{v:+.2f}' for v in x)
                 for (a, b), x in zip(seg, acc)]
        return [f'MOUNTING NOT FOUND: {e}'] + lines, False, {}
    out.append(f"imu_axes: '{r['imu_axes']}'      (front, left, up = these axes of the IMU)")
    out.append(f"imu_yaw_deg: {r['imu_yaw_deg']:+.1f}     (what is left over; lifting by hand is only good to ~2 deg)")
    good = abs(r['apart_deg'] - 90) < 15
    ok &= good
    out.append(f"  check: front and left {r['apart_deg']:.0f} deg apart (must be 90) {'ok' if good else 'NOT OK'};"
               f" front lifted {r['tilts'][r['front_i']]:.0f} deg, left side {r['tilts'][r['left_i']]:.0f} deg; "
               f"the board itself leans {r['board_tilt_deg']:.1f} deg")
    good = all(abs(v - 9.81) < 0.35 for v in g)
    ok &= good
    out.append(f"  check: size of the push of the floor {min(g):.2f} .. {max(g):.2f} m/s^2 (must be 9.8) "
               f"{'ok' if good else 'NOT OK'}")
    P = _matrix(r['imu_axes'])
    w = (imu[:, 1:4] - bias) @ P.T
    dt = np.diff(imu[:, 0], prepend=imu[0, 0])
    dt[dt > 0.1] = 0.0
    yaw = np.cumsum(w[:, 2] * dt) * DEG
    turns, drives = [], []
    for (a0, b0), (a1, b1) in zip(seg[:-1], seg[1:]):
        i0, i1 = np.searchsorted(imu[:, 0], (b0, a1))
        turns.append(float(yaw[min(i1, len(yaw) - 1)] - yaw[i0]))
        m = (wheel[:, 0] >= b0) & (wheel[:, 0] <= a1) if len(wheel) else np.zeros(0, bool)
        drives.append(float(np.sum(wheel[m, 1]) * np.median(np.diff(wheel[:, 0]))) if m.any() else 0.0)
    i = int(np.argmax(np.abs(turns)))
    r.update(turn_deg=turns[i], drive_m=drives[int(np.argmax(np.abs(drives)))], gyro_bias=(P @ bias),
             gyro_sd=np.median([imu[m, 1:4].std(0) for m in k], 0) @ np.abs(P.T),
             accel_sd=np.median([imu[m, 4:7].std(0) for m in k], 0) @ np.abs(P.T))
    if abs(turns[i]) < 30:
        out.append('  no turn found (biggest %.0f deg)' % turns[i])
    else:
        good = turns[i] > 0
        ok &= good
        text = 'to the LEFT ok' if good else 'to the RIGHT, it should have been to the left: NOT OK'
        out.append(f'  turned by hand: {turns[i]:+.1f} deg = {text}'
                   + (f'; true {turn_deg:g} deg -> the gyro shows {100 * (turns[i] / turn_deg - 1):+.1f} %'
                      if turn_deg else ''))
    if abs(r['drive_m']) < 0.2:
        out.append('  no push found (longest %.2f m)' % r['drive_m'])
    else:
        good = r['drive_m'] > 0
        ok &= good
        text = 'FORWARD ok' if good else 'BACKWARD, it should have been forward: NOT OK'
        out.append(f"  pushed: {r['drive_m']:+.3f} m = {text}"
                   + (f"; true {drive_m:g} m -> speed scale {drive_m / r['drive_m']:.4f}" if drive_m else ''))
    out.append(f"  gyro at rest: bias {' '.join(f'{v * DEG:+.2f}' for v in r['gyro_bias'])} deg/s, noise "
               f"{' '.join(f'{v:.4f}' for v in r['gyro_sd'])} rad/s; accelerometer noise "
               f"{' '.join(f'{v:.3f}' for v in r['accel_sd'])} m/s^2")
    return out, ok, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording')
    ap.add_argument('--drive', type=float, help='taped distance of the push, metres')
    ap.add_argument('--turn', type=float, help='true angle of the turn, degrees')
    a = ap.parse_args()
    imu, wheel, core = load(a.recording)
    print(f'{len(imu)} IMU and {len(wheel)} wheel samples; not used: '
          + (', '.join(f'{k} {v}x' for k, v in core.not_used().items()) or 'nothing'))
    lines, ok, _ = evaluate(imu, wheel, a.drive, a.turn)
    print('\n'.join(lines))
    print('RESULT', 'ALL OK' if ok else 'CHECK THE LINES ABOVE')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
