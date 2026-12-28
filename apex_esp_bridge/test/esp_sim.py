"""esp_sim.py -- the bytes an ESP32 with our firmware (manual V11) would send for a movement of the car. For tests."""
import math
import struct

import numpy as np

from apex_esp_bridge import frames as fr

G = 9.81


def hand_test(drive=2.0, turn_deg=360.0, front_deg=12.0, left_deg=10.0, dt=0.01):
    """The movements esp_axes asks for -> t, gyro [n, 3], accel [n, 3] in CAR axes, speed [n]"""
    parts = [(8.0, None), (2.0, 'front'), (5.0, None), (2.0, '-front'), (4.0, None), (2.0, 'left'), (5.0, None),
             (2.0, '-left'), (4.0, None), (6.0, 'turn'), (4.0, None), (4.0, 'push'), (4.5, None)]
    pitch, roll, yaw_rate, speed, p, r = [], [], [], [], 0.0, 0.0
    for dur, what in parts:
        n = int(round(dur / dt))
        s = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 1) / n)               # 0 -> 1 smoothly
        bump = 1 - np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)              # mean 1, starts and ends at 0
        dp = {'front': front_deg, '-front': -front_deg}.get(what, 0.0)
        dr = {'left': left_deg, '-left': -left_deg}.get(what, 0.0)
        pitch.append(p + dp * s)
        roll.append(r + dr * s)
        yaw_rate.append(bump * (math.radians(turn_deg) / dur if what == 'turn' else 0.0))
        speed.append(bump * (drive / dur if what == 'push' else 0.0))
        p, r = p + dp, r + dr
    pitch, roll = np.radians(np.concatenate(pitch)), np.radians(np.concatenate(roll))
    yaw_rate, speed = np.concatenate(yaw_rate), np.concatenate(speed)
    gyro = np.stack([np.gradient(roll, dt), -np.gradient(pitch, dt), yaw_rate], 1)
    up = np.stack([np.sin(pitch), np.sin(roll) * np.cos(pitch), np.cos(pitch) * np.cos(roll)], 1)
    accel = G * up
    accel[:, 0] += np.gradient(speed, dt)
    return np.arange(len(speed)) * dt, gyro, accel, speed


def esp_bytes(t, gyro, accel, speed, mount=np.eye(3), boot=0x1234ABCD, t0_us=20_200, settle=200, seed=0,
              noise=1.0, bias=(-0.06, -0.025, -0.017), steering=None, axes_confirmed=False, healthy=None, held=None,
              wheel_ok=None, output=None):
    """-> [bytes sent in step k]. mount: rows = the car's front, left, up in IMU axes (IMU = mount^T * car).
    held[k]: the IMU does not answer, its last values and time are repeated. healthy / wheel_ok [k]: the flags.
    output[k] = (flags, steering, accel): also send the output frame of firmware profile 12."""
    rng = np.random.default_rng(seed)
    g = gyro @ mount + np.asarray(bias) + noise * rng.normal(0, 0.0012, gyro.shape)
    a = accel @ mount + noise * rng.normal(0, 0.02, accel.shape)
    out, imu_us, last = [], 0, None
    dist = np.cumsum(speed) * (t[1] - t[0])
    for k in range(len(t)):
        rep = t0_us + int(round(t[k] * 1e6))
        if held is None or not held[k] or last is None:
            imu_us, last = rep - 520, (*g[k], *a[k])
        flags = (fr.WHEEL_VALID if wheel_ok is None or wheel_ok[k] else 0) | (fr.IMU_SETTLING if k < settle else 0) \
            | (fr.FIRST_AFTER_BOOT if k == 0 else 0)
        present, st = fr.HAS_IMU | fr.HAS_WHEEL, 0.0
        if steering is not None:
            flags, present, st = flags | fr.STEERING_VALID, present | fr.HAS_STEERING, float(steering[k])
        if axes_confirmed:
            flags |= fr.IMU_VALID
        ticks = int(dist[k] / 1.507085e-6)
        b = fr.make_frame(fr.DATA, 1, struct.pack('<BBHI6fifHfH', flags, 0, k & 0xFFFF, imu_us & 0xFFFFFFFF, *last,
                                                  ticks, speed[k], 330, st, 65535))
        b += fr.make_frame(fr.TIMING, 1, struct.pack('<HBB4Q', k & 0xFFFF, present, 0, rep, imu_us, rep - 330, 0))
        if k % 10 == 0:
            armed = fr.ST_ARMED if steering is not None else 0
            b += fr.make_frame(fr.STATUS, 1, struct.pack('<BBBB6I2Q2fHI', 0, fr.ST_PWM_ENABLED | armed, 0, 0, boot,
                                                         0, 0, 0, 0, 0, rep, 0, 0.0, 0.0, 0, 0))
            ok = (healthy is None or healthy[k]) and (held is None or not held[k])
            d = bytearray(122)
            struct.pack_into('<HBBIQ', d, 0, (fr.DG_IMU_HEALTHY | fr.DG_IMU_FRESH) if ok else 0, 0, 0, boot, rep)
            struct.pack_into('<3I4B', d, 88, 0, 0, 0, 4 if ok else 0, 0 if ok else 3, 0, int(axes_confirmed))
            struct.pack_into('<4I', d, 104, 0, 0, 0, 11)
            b += fr.make_frame(fr.DIAGNOSTIC, 1, bytes(d))
        if output is not None:
            f, st_out, a_out = output[k]
            b += fr.make_frame(fr.OUTPUT, 1, struct.pack('<4B5IQ2f', f, 0, 0, 0, boot, k + 1, 1, 1, 1, rep - 50,
                                                         st_out, a_out))
        if k % 100 == 0:
            b += fr.make_frame(fr.SYNC_TIME, 1, struct.pack('<Q', rep))
        out.append(b)
    return out


def arrivals(t, raw0_ns=5_000_000_000_000, drift_ppm=-31.0, seed=0, extra=None):
    """Arrival on the Pi's raw clock [ns]: 1.5 ms after sending + the jitter seen on 8 Dec (0.3 ms, rarely 3 ms)."""
    rng = np.random.default_rng(seed + 100)
    late = 1.5e-3 + rng.exponential(0.25e-3, len(t)) + (rng.random(len(t)) < 0.01) * 2e-3
    if extra is not None:
        late = late + extra
    a = t * (1 + drift_ppm * 1e-6) + late
    return [raw0_ns + int(x * 1e9) for x in np.maximum.accumulate(a)]
