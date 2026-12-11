#!/usr/bin/env python3
"""ROS-level test of FLAG_CRASH in StateEstimateNode (2026-12-09, planning's safety-supervisor request):
  - constants: FLAG_CRASH 4096 / FLAG_SPIN 8192 / FLAG_STALL 16384, no overlap with bits 0-11; schema 1.2
  - clean driving: bit 12 never set
  - crash_cb(t) -> the next message carries bit 12, held >= 0.5 s of stamps, contiguous, then 0
  - the MODE is never changed by it (OK stays OK; LOST stays LOST)
  - bits 13 / 14 are never set yet (steps B, C)
  - use_crash_flag false -> never set
Calls the node's callbacks directly, as state_pipeline does, with a FAKE clock (node.now_s replaced) so 200 Hz of
messages run in no time and every stamp is exact. Needs rclpy + the built workspace.
Run: python3 test_crash_flag_node.py"""
import math
import sys

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from apex_msgs.msg import StateEstimate as SE
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64

import state_estimation.state_estimate_node as sen
from state_estimation.state_estimate_node import StateEstimateNode

CRASH, SPIN, STALL = 4096, 8192, 16384
DT = 0.005                       # 200 Hz (real car IMU)
RESULTS = []


class Capture:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


def check(name, cond, info=''):
    RESULTS.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f'  ({info})' if info else ''))


def stamp_s(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def main():
    print(f'module under test: {sen.__file__}')
    rclpy.init()
    node = StateEstimateNode(own_inputs=False)
    cap = Capture()
    node.pub = cap
    clock = [1000.0]                                  # fake node clock = sensor clock (s)
    node.now_s = lambda: clock[0]

    def odom(v):
        o = Odometry()
        o.header.stamp = Time(nanoseconds=int(round((clock[0] - 0.002) * 1e9))).to_msg()  # valid 2 ms ago
        o.header.frame_id = 'map'
        o.pose.pose.orientation.w = 1.0
        o.twist.twist.linear.x = float(v)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.05 ** 2
        cov[35] = math.radians(0.5) ** 2
        o.pose.covariance = cov
        return o

    k = [0]

    def drive(seconds, v=2.0, wheel=True):
        """200 Hz: IMU every step, wheel every 2nd (100 Hz), an AMCL fix every 0.1 s; returns the new messages."""
        n0 = len(cap.msgs)
        for _ in range(int(round(seconds / DT))):
            clock[0] += DT
            k[0] += 1
            node.imu_cb(Imu())
            if wheel and k[0] % 2 == 0:
                node.wheel_cb(AckermannDriveStamped())
            if k[0] % 20 == 0:
                node.fix_cb(Float64(data=1.0))
            node.odom_cb(odom(v))
        return cap.msgs[n0:]

    def held(msgs):
        on = [stamp_s(m) for m in msgs if m.flags & CRASH]
        return on, (on[-1] - on[0] if on else 0.0)

    p = lambda n: node.get_parameter(n).value  # noqa: E731

    # --- constants + defaults
    old = [SE.FLAG_LIDAR_STALE, SE.FLAG_IMU_STALE, SE.FLAG_WHEEL_STALE, SE.FLAG_WHEEL_SLIP, SE.FLAG_VY_KINEMATIC,
           SE.FLAG_CORRECTION_STEP, SE.FLAG_OFF_TRACK, SE.FLAG_FILTER_RESET, SE.FLAG_PROJECTION_RESEEDED,
           SE.FLAG_NEAR_SINGULAR, SE.FLAG_MAP_MISMATCH, SE.FLAG_ESTIMATOR_LAG]
    check('constants: FLAG_CRASH 4096, FLAG_SPIN 8192, FLAG_STALL 16384',
          (SE.FLAG_CRASH, SE.FLAG_SPIN, SE.FLAG_STALL) == (CRASH, SPIN, STALL))
    check('bits 0-11 unchanged, 12-14 do not overlap them',
          sorted(old) == [1 << i for i in range(12)] and all((CRASH | SPIN | STALL) & f == 0 for f in old))
    check('defaults: use_crash_flag true, event_hold_s 0.5', p('use_crash_flag') is True and p('event_hold_s') == 0.5)

    # --- start + clean driving
    drive(0.5, v=0.0)
    clean = drive(2.0, v=2.0)
    check('schema_version apex-state-estimate/1.2', clean[-1].schema_version == 'apex-state-estimate/1.2',
          clean[-1].schema_version)
    check('clean driving 2 s: mode OK all the time', all(m.mode == SE.MODE_OK for m in clean),
          f'modes {sorted(set(m.mode for m in clean))}')
    check('clean driving 2 s: bits 12-14 never set', not any(m.flags & (CRASH | SPIN | STALL) for m in clean))
    base_flags = clean[-1].flags

    # --- a crash: the pipeline calls crash_cb with the stamp of the wheel sample that confirmed it
    node.crash_cb(clock[0])
    after = drive(1.5, v=0.0)                         # the car stands at the wall
    on, span = held(after)
    check('crash: the FIRST message after it carries bit 12', bool(after[0].flags & CRASH))
    check('crash: held >= 0.5 s of stamps', span >= 0.5 - 1e-6, f'{span:.3f} s, {len(on)} msgs')
    check('crash: not held much longer (<= 0.5 s + one message)', span <= 0.5 + DT + 1e-6, f'{span:.3f} s')
    first_off = next((i for i, m in enumerate(after) if not m.flags & CRASH), None)
    check('crash: contiguous, then 0 for the rest', first_off is not None
          and not any(m.flags & CRASH for m in after[first_off:]) and all(m.flags & CRASH for m in after[:first_off]))
    check('crash: mode stays OK in every message (event bits never change mode)',
          all(m.mode == SE.MODE_OK for m in after), f'modes {sorted(set(m.mode for m in after))}')
    check('crash: no other flag appears with it',
          all((m.flags & ~CRASH) == (base_flags & ~CRASH) for m in after[:first_off]),
          f'others {sorted(set(m.flags & ~CRASH for m in after[:first_off]))}')
    check('crash: bits 13 / 14 not set (steps B / C)', not any(m.flags & (SPIN | STALL) for m in after))
    # supervisor at 50 Hz, starting at any phase inside the first 20 ms: always >= 25 samples with the bit
    phases = [sum(1 for j in range(s, len(after), 4) if after[j].flags & CRASH) for s in range(4)]
    check('a 50 Hz reader sees it >= 25 times whatever its phase', min(phases) >= 25, f'{phases}')

    # --- crash confirmed with a stamp a little AFTER the next message's stamp (wheel stamp vs EKF stamp)
    node.crash_cb(clock[0] + 0.004)
    after = drive(1.0, v=0.0)
    on, span = held(after)
    check('stamp a little ahead: carried at once, still >= 0.5 s', bool(after[0].flags & CRASH) and span >= 0.5 - 1e-6,
          f'{span:.3f} s')

    # --- a crash while LOST (no wheel data for > 1 s): bit set, mode still LOST (independent both ways)
    drive(1.2, v=0.0, wheel=False)
    node.crash_cb(clock[0])
    lost = drive(0.6, v=0.0, wheel=False)
    check('while LOST: bit 12 set and mode stays LOST',
          bool(lost[0].flags & CRASH) and all(m.mode == SE.MODE_LOST for m in lost))
    drive(1.0, v=0.0)                                 # wheel data back

    # --- switch off
    node.set_parameters([Parameter('use_crash_flag', value=False)])
    node.crash_cb(clock[0])
    off = drive(1.0, v=0.0)
    check('use_crash_flag false: never set', not any(m.flags & CRASH for m in off))
    node.set_parameters([Parameter('use_crash_flag', value=True)])
    node.crash_cb(clock[0])
    back = drive(1.0, v=0.0)
    check('use_crash_flag true again: works', bool(back[0].flags & CRASH))
    check('crashes counted', node.crash_ev.count == 5, f'{node.crash_ev.count}')

    # --- the 5 s report line formats with the new counter
    try:
        node.report()
        check('report() formats with the CRASH counter', True)
    except Exception as e:                            # noqa: BLE001
        check('report() formats with the CRASH counter', False, repr(e))

    node.destroy_node()
    rclpy.try_shutdown()
    print(f'\n{sum(RESULTS)} of {len(RESULTS)} passed')
    return 0 if all(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
