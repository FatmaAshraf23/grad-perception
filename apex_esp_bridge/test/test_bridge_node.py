#!/usr/bin/env python3
"""The ROS node with a pretend ESP32 on a pseudo terminal, in real time (~25 s). Needs a sourced ROS 2; no hardware.
Run: python3 test/test_bridge_node.py   (or pytest)

What it checks: the two topics arrive at 100/s with increasing stamps that are a few ms old and the right numbers;
nothing arrives while the cable is out or the IMU is silent; everything comes back by itself; a restart is noticed."""
import json
import os
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import esp_sim as sim  # noqa: E402
from apex_esp_bridge.fake_esp import FakeEsp  # noqa: E402
from apex_esp_bridge.raw_log import read_raw_log  # noqa: E402

try:
    import rclpy
    from ackermann_msgs.msg import AckermannDriveStamped
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import Imu
    from std_msgs.msg import String
except ImportError:
    rclpy = None

if rclpy is not None:
    from apex_esp_bridge import bridge_node


def movement(seconds):
    """0.5 m/s forward and 0.4 rad/s to the left, the board turned by 90 deg; -> times, gyro, accel, speed"""
    n = int(seconds * 100)
    t = np.arange(n) * 0.01
    g, a = np.zeros((n, 3)), np.tile([0.3, 0.2, sim.G], (n, 1))
    g[:, 2] = 0.4
    return t, g, a, np.full(n, 0.5)


def test_node():
    if rclpy is None:
        print('    SKIP: no ROS 2')
        return
    os.environ.setdefault('ROS_DOMAIN_ID', '77')
    rclpy.init()
    link = os.path.join(tempfile.mkdtemp(), 'esp')
    record = link + '.raw'
    axes = '-y x z'                                # the board is turned 90 deg to the left
    mount = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    esp = FakeEsp(link)
    orig = bridge_node.EspBridge.declare_parameter
    given = {'port': link, 'imu_axes': axes, 'record': record}
    bridge_node.EspBridge.declare_parameter = lambda self, n, v=None, *a, **k: orig(self, n, given.get(n, v), *a, **k)
    try:
        node = bridge_node.EspBridge()
    finally:
        bridge_node.EspBridge.declare_parameter = orig
    assert node.get_parameter('port').type_ == Parameter.Type.STRING
    lines = []
    for sev in ('info', 'warn', 'error'):          # collect what it says (get_logger() gives a new object every time)
        f = getattr(rclpy.impl.rcutils_logger.RcutilsLogger, sev)

        def tap(self, msg, *a, _f=f, _s=sev, **k):
            lines.append((_s, msg))
            print(f'    [{_s}] {msg}')
        setattr(rclpy.impl.rcutils_logger.RcutilsLogger, sev, tap)

    class Ears(Node):
        def __init__(self):
            super().__init__('ears')
            self.imu, self.wheel, self.diag, self.latch = [], [], [], []
            now = time.time
            s = lambda m: m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec  # noqa: E731
            self.create_subscription(Imu, '/imu/data', lambda m: self.imu.append((now(), s(m), m)), 200)
            self.create_subscription(AckermannDriveStamped, '/vehicle/measured',
                                     lambda m: self.wheel.append((now(), s(m), m)), 200)
            self.create_subscription(DiagnosticArray, '/diagnostics', self.diag.append, 10)
            self.create_subscription(String, '/embedded/native_latch',
                                     lambda m: self.latch.append((now(), json.loads(m.data))), 200)

    ears = Ears()
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    ex.add_node(ears)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()
    time.sleep(1.5)

    def send(parts, t):
        start = time.monotonic()
        for b, x in zip(parts, t):
            time.sleep(max(0.0, start + x - time.monotonic()))
            esp.send(b)
    t, g, a, v = movement(8.0)
    held = (t > 5.0) & (t < 6.0)                   # the IMU does not answer for 1 s
    send(sim.esp_bytes(t, g, a, v, mount=mount, boot=1, held=held), t)
    t_out = time.time()
    esp.unplug()                                   # cable out for 2 s, then the ESP32 starts again
    time.sleep(2.0)
    esp.plug_in()
    t_in = time.time()
    time.sleep(1.2)
    t2, g2, a2, v2 = movement(5.0)
    send(sim.esp_bytes(t2, g2, a2, v2, mount=mount, boot=2, seed=1, steering=0 * t2 + 0.15,
                       output=[(3 if x < 4.0 else 2, 0.15, 0.5) for x in t2]), t2)
    time.sleep(1.2)
    ex.shutdown()
    node.close()

    # before the pull: IMU 800 - 200 settling - 100 not answering = 500, wheel 800 - 50 matching the clocks = 750
    for name, x, per in (('imu', ears.imu, 500), ('wheel', ears.wheel, 750)):
        rx, st = np.array([r for r, _, _ in x]), np.array([s for _, s, _ in x])
        first = rx < t_out
        assert abs(first.sum() - per) < 40, f'{name}: {first.sum()} before the pull'
        assert np.all(np.diff(st) > 0), f'{name}: stamps not increasing'
        age = (rx - st) * 1e3
        assert -1 < np.min(age) and np.median(age) < 10, f'{name}: age {np.min(age):.1f} / {np.median(age):.1f} ms'
        assert not np.any((rx > t_out + 0.2) & (rx < t_in)), f'{name}: messages without a cable'
        assert np.sum(rx > t_in) > 200, f'{name}: did not come back'
        print(f'    {name}: {len(x)} messages, age median {np.median(age):.2f} ms, 99 % {np.percentile(age, 99):.2f}')
    m = np.array([[k.angular_velocity.x, k.angular_velocity.y, k.angular_velocity.z, k.linear_acceleration.x,
                   k.linear_acceleration.y, k.linear_acceleration.z] for _, _, k in ears.imu]).mean(0)
    # car axes: bias (-0.06, -0.025, -0.017) of the board turned with it: (+0.025, -0.06, -0.017)
    assert np.allclose(m, (0.025, -0.06, 0.4 - 0.017, 0.3, 0.2, sim.G), atol=0.01), m
    assert ears.imu[0][2].header.frame_id == 'est/base_link' and ears.imu[0][2].orientation_covariance[0] == -1.0
    assert all(abs(k.drive.speed - 0.5) < 1e-6 for _, _, k in ears.wheel)
    assert ears.wheel[0][2].drive.steering_angle == 0.0 and abs(ears.wheel[-1][2].drive.steering_angle - 0.15) < 1e-6
    gap = np.diff([s for _, s, k in ears.imu if s < t_out - 0.05])
    assert 0.95 < gap.max() < 1.6, f'IMU gap {gap.max():.2f} s'
    # native_latch: only after the restart (the first ESP32 sends no output frame), 0.5 s clock, until disarmed at 4 s
    ls = ears.latch
    assert abs(len(ls) - 350) < 20 and all(j['epoch'] == '00000002' for _, j in ls), len(ls)
    assert all(b['sequence'] == a['sequence'] + 1 for (_, a), (_, b) in zip(ls, ls[1:]))
    assert abs(ls[0][1]['delta_rad'] - 0.15) < 1e-6 and ls[0][1]['a_cmd_mps2'] == 0.5
    assert all(-0.001 < rx - 1e-9 * j['stamp_ns'] < 0.05 for rx, j in ls)
    text = '\n'.join(msg for _, msg in lines)
    for want in ('ESP32 connected', 'ESP32 is running: boot number 00000001', 'NO IMU SAMPLES', 'IMU back',
                 'ESP32 LOST', 'ESP32 not connected', 'ESP32 RESTARTED: boot number 00000002', 'ARMED',
                 'ESP32: IMU ', 'ms old when published', 'not used: IMU: settling after its start 200x'):
        assert want in text, f'not in the log: {want}'
    lv = [d.status[0].level for d in ears.diag]
    assert b'\x00' in lv and b'\x02' in lv, lv     # OK while running, ERROR without the cable
    n = sum(len(b) for _, _, b in read_raw_log(record))
    assert n > 13 * 100 * 96, 'recording incomplete'
    node.destroy_node()
    ears.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    try:
        test_node()
    except Exception:                              # noqa: BLE001
        import traceback
        traceback.print_exc()
        print('RESULT 0 passed, 1 failed, 0 skipped')
        os._exit(1)
    print(f'RESULT {0 if rclpy is None else 1} passed, 0 failed, {1 if rclpy is None else 0} skipped')
    sys.stdout.flush()
    os._exit(0)
