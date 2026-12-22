"""samples.py -- frames in arrival order -> NEW, usable IMU and wheel samples. No ROS.

WHY THIS IS NOT JUST "decode and publish" (all of it seen in the real recordings of 8 Dec 2026)
  1. Numbers and times come in two frames (data, timing). They belong together only if their sequence number is the
     same; a lone half is thrown away.
  2. When the IMU does not answer (loose wire: 8.6 s in recording 03) the ESP32 goes on sending the LAST values 100
     times a second. Only the sample's own time shows it: it stands still. A sample is new only if its time moved on.
     Passing on held values would tell the estimator "still turning at 0.8 rad/s" while nothing is measured.
  3. The firmware marks the IMU "valid" only after somebody confirmed its mounting axes, so today that bit is never set.
     We confirm the axes ourselves (imu_axes, measured with esp_axes): with accept_unconfirmed the sample is used if the
     firmware's 10 Hz diagnostic says "IMU healthy". If the firmware ever says its axes ARE confirmed, its numbers are
     already in car axes: then imu_axes must be 'x y z', otherwise they would be turned twice -> refused.
  4. After a (re)start the IMU settles: the firmware marks 2 s, they are not used.
  5. A frozen or sleeping IMU can deliver the SAME six numbers with new times (all zeros after a short power dip). The
     noise of a working one changes them every time: not a single repetition in 18 000 real samples, car standing
     still. The third equal sample in a row and all after it are refused.
  6. A restart of the ESP32 begins its clock at 0 again. Seen from the boot number or from the time jumping back.

Invalid is never turned into 0: a sample that must not be used is simply not there (the estimator has tested rules for
missing data, but no defence against a wrong 0).
"""
import collections
from typing import NamedTuple, Optional, Tuple

from apex_esp_bridge import frames as fr

HEALTH_AGE_US = 350_000        # the diagnostic comes every 100 ms; three missing ones = its "healthy" is too old
FROZEN_N = 3                   # this many equal IMU samples in a row = frozen


class ImuSample(NamedTuple):
    t_us: int
    gyro: Tuple[float, float, float]              # rad/s in the car's axes: x forward, y left, z up
    accel: Tuple[float, float, float]             # m/s^2 in the car's axes (standing still: z = +9.8)


class WheelSample(NamedTuple):
    t_us: int
    speed: float                                  # m/s, + = forward
    ticks: int
    steering: float                               # rad, + = left: the COMMANDED angle; 0 while nothing is commanded
    steering_valid: bool


class Pair(NamedTuple):
    report_us: int
    imu: Optional[ImuSample]
    wheel: Optional[WheelSample]


def parse_axes(text):
    """'x y z' -> ((0, 1.0), (1, 1.0), (2, 1.0)): which IMU axis points to the car's FRONT, LEFT and UP.
    '-y x z' = the car's front is the IMU's -y, its left the IMU's x. A mirrored set cannot be a real mounting."""
    t = str(text).split()
    names = [w.lstrip('+-') for w in t]
    if len(t) != 3 or sorted(names) != ['x', 'y', 'z']:
        raise ValueError(f"imu_axes {text!r}: need three different axes for front, left, up, e.g. 'x y z' or '-y x z'")
    out = tuple(('xyz'.index(n), -1.0 if w.startswith('-') else 1.0) for w, n in zip(t, names))
    (a, sa), (b, sb), (c, sc) = out
    even = (a, b, c) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    if sa * sb * sc * (1.0 if even else -1.0) < 0:
        raise ValueError(f'imu_axes {text!r} is a mirror image (left and right swapped): no real mounting gives it')
    return out


def turn(axes, v):
    return tuple(s * v[i] for i, s in axes)


class Samples:

    def __init__(self, imu_axes='x y z', accept_unconfirmed=True):
        self.axes = parse_axes(imu_axes)
        self.identity = self.axes == parse_axes('x y z')
        self.accept_unconfirmed = accept_unconfirmed
        self.count = collections.Counter()        # why something was not used, for the log
        self.boot = None
        self.status = self.diag = None
        self.restarts = 0
        self._forget()

    def _forget(self):
        self.data = None
        self.report_us = self.imu_us = self.wheel_us = -1
        self.seq = None
        self.diag = None
        self.imu_values, self.imu_equal = None, 1

    def _restart(self):
        self.restarts += 1
        self.boot = None                          # the next status frame brings the new number
        self._forget()

    def feed(self, m):
        """One decoded frame -> a Pair when a data frame and its timing frame are complete, else None."""
        if isinstance(m, fr.Data):
            if self.data is not None:
                self.count['data without its timing'] += 1
            self.data = m
            return None
        if isinstance(m, fr.Timing):
            return self._timing(m)
        if isinstance(m, fr.Status):
            if self.boot is not None and m.boot != self.boot:
                self._restart()
            self.boot, self.status = m.boot, m
        elif isinstance(m, fr.Diagnostic):
            self.diag = m
        return None

    def _timing(self, t):
        d, self.data = self.data, None
        if d is None or d.seq != t.seq:
            self.count['timing without its data'] += 1
            return None
        if t.report_us < self.report_us:          # the clock went back: the ESP32 has restarted
            self._restart()
        elif t.report_us == self.report_us:
            self.count['pair sent twice'] += 1
            return None
        if self.seq is not None:
            self.count['pairs lost on the way'] += (t.seq - self.seq - 1) % 65536
        self.seq, self.report_us = t.seq, t.report_us
        return Pair(t.report_us, self._imu(d, t), self._wheel(d, t))

    def _imu(self, d, t):
        if not t.present & fr.HAS_IMU:
            return None
        if t.imu_us <= self.imu_us:
            self.count['IMU: old value repeated'] += 1
            return None
        if t.imu_us > t.report_us or t.imu_us & 0xFFFFFFFF != d.t_imu32:
            self.count['IMU: impossible time'] += 1
            return None
        self.imu_us = t.imu_us
        values = d.gyro + d.accel
        self.imu_equal = self.imu_equal + 1 if values == self.imu_values else 1
        self.imu_values = values
        if self.imu_equal >= FROZEN_N:
            self.count['IMU: frozen (same numbers again)'] += 1
            return None
        if d.flags & fr.IMU_SETTLING:
            self.count['IMU: settling after its start'] += 1
            return None
        g = self.diag
        if g is not None and g.axes_confirmed and not self.identity:
            self.count['IMU: turned twice (imu_axes AND firmware)'] += 1
            return None
        if not d.flags & fr.IMU_VALID:
            if not self.accept_unconfirmed:
                self.count['IMU: not marked valid'] += 1
                return None
            if g is None or t.report_us - g.report_us > HEALTH_AGE_US or not g.flags & fr.DG_IMU_HEALTHY:
                self.count['IMU: not healthy'] += 1
                return None
        return ImuSample(t.imu_us, turn(self.axes, d.gyro), turn(self.axes, d.accel))

    def _wheel(self, d, t):
        if not t.present & fr.HAS_WHEEL or not d.flags & fr.WHEEL_VALID:
            self.count['wheel: not valid'] += 1
            return None
        if t.wheel_us <= self.wheel_us:
            self.count['wheel: old value repeated'] += 1
            return None
        if t.wheel_us > t.report_us:
            self.count['wheel: impossible time'] += 1
            return None
        self.wheel_us = t.wheel_us
        if t.diagnostics & fr.WHEEL_SUSPECT:
            self.count['wheel: marked suspect'] += 1
            return None
        ok = bool(d.flags & fr.STEERING_VALID)
        return WheelSample(t.wheel_us, d.speed, d.ticks, d.steering if ok else 0.0, ok)
