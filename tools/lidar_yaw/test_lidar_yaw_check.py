"""Tests for lidar_yaw_check.py (no ROS needed): python3 -m pytest test_lidar_yaw_check.py -q
Each test builds synthetic A1M8-like scans (1080 beams, 1 cm range noise) of a straight wall with a KNOWN LiDAR yaw
and car angle, and checks that the tool gets the yaw back."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lidar_yaw_check as ly  # noqa: E402

DEG = math.pi / 180.0


def measure(side, yaw_deg, car_deg=0.0, scans=30, box=None, wall_dist=0.6, seed=3):
    rng = np.random.default_rng(seed)
    fits = []
    for _ in range(scans):
        r, amin, inc = ly.synthetic_scan(side, wall_dist, yaw_deg * DEG, car_deg * DEG, 0.01, rng=rng, box=box)
        f, why = ly.fit_wall(r, amin, inc, side, rng=rng)
        assert f, why
        fits.append(f)
    return ly.combine(fits)


def test_wrap_line():
    assert ly.wrap_line(179 * DEG) == pytest.approx(-1 * DEG)
    assert ly.wrap_line(-91 * DEG) == pytest.approx(89 * DEG)
    assert ly.wrap_line(0.3) == pytest.approx(0.3)


@pytest.mark.parametrize('side,yaw', [('left', 1.5), ('right', -2.0), ('left', -0.3), ('right', 0.8)])
def test_yaw_recovered_parallel_car(side, yaw):
    res = measure(side, yaw)
    assert -res['theta'] / DEG == pytest.approx(yaw, abs=0.1)
    assert res['dist'] == pytest.approx(0.6, abs=0.01)          # LiDAR at the origin, wall 0.6 m away
    assert res['rejected'] == 0


@pytest.mark.parametrize('side', ['left', 'right'])
def test_parking_correction(side):
    """Car turned +1 deg against the wall, LiDAR yaw +0.5 deg: the tape numbers must take the 1 deg out."""
    yaw, car, base, w = 0.5, 1.0, 1.0, 0.40
    s = 1.0 if side == 'left' else -1.0
    front = w - s * (base / 2) * math.sin(car * DEG)              # see car_angle(): side points at x = +-base/2
    rear = w + s * (base / 2) * math.sin(car * DEG)
    assert ly.car_angle(side, front, rear, base) / DEG == pytest.approx(car, abs=1e-9)
    res = measure(side, yaw, car)
    got = -res['theta'] - ly.car_angle(side, front, rear, base)
    assert got / DEG == pytest.approx(yaw, abs=0.1)


def test_car_angle_refuses_impossible_numbers():
    with pytest.raises(ValueError):
        ly.car_angle('left', 0.1, 1.5, 1.0)


def test_bin_next_to_the_wall_is_ignored():
    """A 60 cm long object 10 cm in front of the wall must not tilt the line (RANSAC keeps the wall)."""
    clean = measure('left', 0.7)
    with_bin = measure('left', 0.7, box=(-0.3, 0.3, 0.10))
    assert -with_bin['theta'] / DEG == pytest.approx(0.7, abs=0.1)
    assert abs(with_bin['theta'] - clean['theta']) / DEG < 0.1


def test_no_wall_on_that_side():
    r, amin, inc = ly.synthetic_scan('left', 0.6)
    f, why = ly.fit_wall(r, amin, inc, 'right')
    assert f is None and 'points' in why


def test_combine_drops_a_bad_scan():
    good = [dict(theta=0.01 + 0.0005 * k, dist=0.6, n=200, length=1.5, rms=0.01) for k in range(10)]
    bad = dict(theta=5 * DEG, dist=0.6, n=200, length=1.5, rms=0.01)
    res = ly.combine(good + [bad])
    assert res['rejected'] == 1 and res['used'] == 10
    assert res['theta'] == pytest.approx(np.mean([g['theta'] for g in good]))


def test_report_warns_without_parking_numbers():
    text, yaw = ly.report(measure('left', 1.0), 'left', 30, 0.0, '')
    assert 'no parking correction' in text
    assert yaw / DEG == pytest.approx(1.0, abs=0.1)


def test_selftest_passes():
    assert ly.run_selftest()
