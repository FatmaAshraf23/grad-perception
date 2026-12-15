#!/usr/bin/env python3
"""ROS-level test of FLAG_SPIN in StateEstimateNode (2026-12-14, planning's safety-supervisor request):
  - defaults (use_spin_flag, spin_r_thr 1.0, spin_t_s 0.1, spin_window_s 0.3, wheelbase = lf + lr)
  - clean driving, a kinematic corner, understeer, a corner exit with yaw lag, a short burst: bit 13 never set
  - oversteer and counter-steer spins: bit 13 from t_spin after the start, held while spinning and >= 0.5 s after,
    contiguous, a 50 Hz reader cannot miss it
  - spinning in place: set (documented); IMU dropout: no decision; use_spin_flag false: never set
  - event bits never change the mode (OK stays OK, LOST stays LOST); CRASH / STALL bits untouched
  - (2026-12-15) the steering is looked up at each state's stamp: a wheel-data dropout, an estimator lagging
    behind the wheel data, and a wheel bridge with a wrong clock give no false SPIN (job 400's faults)
Calls the node's callbacks directly, as state_pipeline does, with a FAKE clock (node.now_s replaced): 200 Hz in no
time, exact stamps. Steering calibration off and K = 0 (global --ros-args), so the files in ~/.ros do not matter.
Needs rclpy + the built workspace. Run: python3 test_spin_flag_node.py"""
import math
import sys

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from apex_msgs.msg import StateEstimate as SE
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64, Float64MultiArray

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
    rclpy.init(args=['--ros-args', '-p', 'steer_calib_file:=none', '-p', 'slip_k:=0.0'])
    node = StateEstimateNode(own_inputs=False)
    cap = Capture()
    node.pub = cap
    clock = [1000.0]                                  # fake node clock = sensor clock (s)
    node.now_s = lambda: clock[0]
    p = lambda n: node.get_parameter(n).value  # noqa: E731
    L = p('lf') + p('lr')

    def odom(v, r, std=0.05):
        o = Odometry()
        o.header.stamp = Time(nanoseconds=int(round((clock[0] - 0.002) * 1e9))).to_msg()  # valid 2 ms ago
        o.header.frame_id = 'map'
        o.pose.pose.orientation.w = 1.0
        o.twist.twist.linear.x = float(v)
        o.twist.twist.angular.z = float(r)
        cov = [0.0] * 36
        cov[0] = cov[7] = std ** 2
        cov[35] = math.radians(0.5) ** 2
        o.pose.covariance = cov
        return o

    k = [0]

    def drive(seconds, v=2.0, r=0.0, delta=0.0, wheel=True, wheel_lead=0.0, wheel_stamp=None, std=0.05):
        """200 Hz: IMU every step, wheel (with the steering) every 2nd, an AMCL fix every 0.1 s.
        r and delta may be functions of the time since the start of this call. The wheel message is stamped with the
        clock (+ wheel_lead: the wheel data runs AHEAD of the states, i.e. the estimator lags; its steering is then
        delta(t + wheel_lead)), or with wheel_stamp (s) if given (a broken bridge clock). Returns the new messages."""
        n0, t0 = len(cap.msgs), clock[0]
        for _ in range(int(round(seconds / DT))):
            clock[0] += DT
            k[0] += 1
            node.imu_cb(Imu())
            if wheel and k[0] % 2 == 0:
                w = AckermannDriveStamped()
                ts = clock[0] + wheel_lead if wheel_stamp is None else wheel_stamp
                w.header.stamp = Time(nanoseconds=int(round(ts * 1e9))).to_msg()
                w.drive.speed = float(v)
                w.drive.steering_angle = float(delta(clock[0] + wheel_lead - t0) if callable(delta) else delta)
                node.wheel_cb(w)
            if k[0] % 20 == 0:
                node.fix_cb(Float64(data=1.0))
            node.odom_cb(odom(v, r(clock[0] - t0) if callable(r) else r, std))
        return cap.msgs[n0:]

    def bits(msgs, b=SPIN):
        return [stamp_s(m) for m in msgs if m.flags & b]

    def contiguous(msgs, b=SPIN):
        on = [bool(m.flags & b) for m in msgs]
        if True not in on:
            return False
        i = on.index(True)
        j = len(on) - 1 - on[::-1].index(True)
        return all(on[i:j + 1])

    # --- defaults
    check('defaults: use_spin_flag true, r_thr 1.0, t 0.1 s, window 0.3 s, wheelbase 0 (= lf + lr)',
          p('use_spin_flag') is True and p('spin_r_thr') == 1.0 and p('spin_t_s') == 0.1
          and p('spin_window_s') == 0.3 and p('spin_wheelbase_m') == 0.0)
    check('the check uses L = lf + lr', abs(node.spin.L - L) < 1e-9, f'{node.spin.L:.4f} m')
    check('global overrides reached the node (steering calibration off, K = 0)',
          str(p('steer_calib_file')).lower() == 'none' and p('slip_k') == 0.0)

    # --- start + clean driving
    drive(0.5, v=0.0)
    clean = drive(2.0, v=2.0)
    check('clean straight 2 s: mode OK, bit 13 never', all(m.mode == SE.MODE_OK for m in clean)
          and not bits(clean), f'modes {sorted(set(m.mode for m in clean))}')
    base = clean[-1].flags

    # --- a corner on the kinematic yaw rate (r = v tan(delta) / L)
    corner = drive(2.0, v=2.0, r=2.0 * math.tan(0.3) / L, delta=0.3)
    check('kinematic corner (delta 0.3, r 1.87): never', not bits(corner), f'max excess {node.spin_peak:.2f}')

    # --- understeer: a fast corner, the car turns LESS than the steering asks
    us = drive(1.5, v=4.0, r=2.5, delta=0.4)
    check('understeer (4 m/s, delta 0.4: r_kin ~5, r 2.5): never', not bits(us), f'max excess {node.spin_peak:.2f}')

    # --- corner exit: steering straight at once, the yaw rate dies away with a 0.15 s lag
    drive(1.0, v=3.0, r=3.0 * math.tan(0.35) / L, delta=0.35)
    r0 = 3.0 * math.tan(0.35) / L
    ex = drive(1.0, v=3.0, r=lambda t: r0 * math.exp(-t / 0.15), delta=0.0)
    check('corner exit (r 3.3 -> 0 with 0.15 s lag, steering already 0): never', not bits(ex))

    # --- a short burst (< t_spin)
    drive(0.5, v=2.0)
    burst = drive(0.06, v=2.0, r=4.0) + drive(0.5, v=2.0)
    check('burst of 0.06 s at 4 rad/s: never', not bits(burst))

    # --- an oversteer spin: delta 0.15 (r_kin ~0.9), the car rotates at 3.5 rad/s for 0.6 s
    drive(1.0, v=2.0, r=2.0 * math.tan(0.15) / L, delta=0.15)
    t_start = clock[0] - 0.002 + DT                   # stamp of the first spinning message
    sp = drive(0.6, v=2.0, r=3.5, delta=0.15)
    t_end = stamp_s(sp[-1])
    after = drive(1.5, v=2.0, r=2.0 * math.tan(0.15) / L, delta=0.15)
    allm = sp + after
    on = bits(allm)
    check('oversteer spin: bit 13 set', bool(on))
    check('oversteer spin: first bit t_spin (0.1 s) after the spin began',
          on and abs(on[0] - t_start - 0.1) < DT + 1e-6,
          f'{(on[0] - t_start) if on else None:.3f} s')
    check('oversteer spin: held while spinning and >= 0.5 s after the last spinning message',
          on and on[-1] - t_end >= 0.5 - 1e-6 and on[-1] - t_end <= 0.5 + DT + 1e-6, f'{on[-1] - t_end:.3f} s after')
    check('oversteer spin: contiguous, then 0', contiguous(allm) and not after[-1].flags & SPIN)
    check('oversteer spin: mode stays OK (event bits never change mode)', all(m.mode == SE.MODE_OK for m in allm),
          f'modes {sorted(set(m.mode for m in allm))}')
    check('oversteer spin: CRASH / STALL bits not touched', not any(m.flags & (CRASH | STALL) for m in allm))
    i_on = [i for i, m in enumerate(allm) if m.flags & SPIN]
    phases = [sum(1 for j in range(i_on[0] + s, i_on[-1] + 1, 4) if allm[j].flags & SPIN) for s in range(4)]
    check('a 50 Hz reader sees it >= 25 times whatever its phase', min(phases) >= 25, f'{phases}')
    check('one spin counted', node.spin.episodes == 1, f'{node.spin.episodes}')
    check('the excess is computed from the PUBLISHED vx (vx * tan(delta) / L)',
          abs(node.spin.r_kin - after[-1].vx_mps * math.tan(0.15) / L) < 1e-6,
          f'vx {after[-1].vx_mps:.3f}, r_kin {node.spin.r_kin:.3f}')
    check('no other flag appears with it', all((m.flags & ~SPIN) == (base & ~SPIN) for m in allm),
          f'others {sorted(set(m.flags & ~SPIN for m in allm))}')

    # --- counter-steered spin: steering -0.3, the car rotates +2.0 rad/s
    drive(0.5, v=2.0, r=2.0 * math.tan(-0.3) / L, delta=-0.3)
    cs = drive(0.5, v=2.0, r=2.0, delta=-0.3) + drive(1.0, v=2.0, r=2.0 * math.tan(-0.3) / L, delta=-0.3)
    check('counter-steered spin (delta -0.3, r +2.0): set', bool(bits(cs)) and contiguous(cs))
    check('two spins counted', node.spin.episodes == 2, f'{node.spin.episodes}')

    # --- spinning in place (documented: a car turned by hand is a spin too)
    drive(0.5, v=0.0)
    ip = drive(0.4, v=0.0, r=3.0) + drive(1.0, v=0.0)
    check('spinning in place at 3 rad/s: set', bool(bits(ip)))

    # --- IMU dropout: the yaw rate is not measured -> no decision
    drive(1.0, v=2.0)
    node.imu_gap_cb(Float64MultiArray(data=[clock[0], 1.0, 0.02, 0.0]))
    gap = drive(0.5, v=2.0, r=4.0)
    node.imu_gap_cb(Float64MultiArray(data=[clock[0], 0.0, 0.0, 0.0]))
    check('IMU dropout with 4 rad/s on the odometry: no SPIN (no decision)', not bits(gap)
          and all(m.flags & SE.FLAG_IMU_STALE for m in gap), f'flags {sorted(set(m.flags for m in gap))}')
    drive(1.0, v=2.0)

    # --- event bits never change the mode, both ways: LOST (position uncertainty 0.4 m > std_lost_m) stays LOST
    #     (LOST because the WHEEL data is lost would not do: no wheel data = no steering = no SPIN decision)
    drive(0.2, v=2.0, std=0.4)
    lost = drive(0.5, v=2.0, r=4.0, std=0.4) + drive(0.3, v=2.0, std=0.4)
    check('while LOST (std_xy 0.4 m): bit 13 set and mode stays LOST', bool(bits(lost))
          and all(m.mode == SE.MODE_LOST for m in lost), f'modes {sorted(set(m.mode for m in lost))}')
    drive(1.5, v=2.0)                                 # good fixes again

    # --- STEERING AT THE STATE'S STAMP (2026-12-15, job 400)
    # (a) wheel-data dropout at a corner entry (F11): steering ~0 on the straight, then NO wheel data while the car
    #     turns at 2 rad/s -> the old node compared 2 rad/s with the frozen 0 = a false SPIN. Now: no decision.
    drive(1.0, v=2.0)
    n, sk = node.spin.episodes, node.spin.skipped
    drop = drive(1.0, v=2.0, r=2.0, wheel=False)
    check('wheel dropout at a corner entry (r 2.0, steering frozen at 0): no SPIN', not bits(drop)
          and node.spin.episodes == n, f'{node.spin.episodes - n} spins')
    check('... no decision once the newest steering is > 0.1 s old', node.spin.skipped - sk >= 170
          and node.spin_skips['steer'] >= 170,
          f"{node.spin.skipped - sk} msgs, report counter {node.spin_skips['steer']}")
    check('... while FLAG_WHEEL_STALE says why', all(m.flags & SE.FLAG_WHEEL_STALE for m in drop[20:]))
    back = drive(1.5, v=2.0, r=2.0, delta=math.atan(2.0 * L / 2.0))           # wheel data back, steering explains it
    check('wheel data back (steering explains the 2 rad/s): decides again, no SPIN', not bits(back)
          and abs(node.spin.r_kin - 2.0) < 0.1, f'r_kin {node.spin.r_kin:.2f}')
    drive(1.0, v=2.0)

    # (b) the estimator lags 0.4 s behind the wheel data (CPU-lag fault F07: up to ~0.4 s), corner exit at 3 m/s
    #     (steering 0.35 -> 0 at once, the yaw rate dies away with a 0.15 s lag): the newest steering received is
    #     already 0 while the state still turns at 3.3 rad/s = the old node's false SPIN (the 0.3 s window cannot
    #     cover a 0.4 s lag); the steering looked up at the state's stamp fits the yaw rate
    LEAD = 0.4
    r_c = 3.0 * math.tan(0.35) / L
    drive(1.0, v=3.0, r=r_c, delta=0.35, wheel_lead=LEAD)
    n = node.spin.episodes
    lagx = drive(1.5, v=3.0, r=lambda t: r_c if t < LEAD else r_c * math.exp(-(t - LEAD) / 0.15),
                 delta=lambda t: 0.35 if t < LEAD else 0.0, wheel_lead=LEAD)
    check('estimator 0.4 s behind the wheel data, corner exit: no SPIN (steering looked up at the state stamp)',
          not bits(lagx) and node.spin.episodes == n, f'{node.spin.episodes - n} spins')
    drive(1.0, v=2.0)

    # (c) a wheel bridge whose stamps are wrong (e.g. stamp 0 while the IMU uses the system clock): wheel data
    #     ARRIVES but no sample fits the states -> no decision, counted as 'stamp', the report warns
    node.spin_skips = {'gyro': 0, 'steer': 0, 'stamp': 0}
    n = node.spin.episodes
    bad = drive(0.6, v=2.0, r=4.0, wheel_stamp=5.0)
    check('wheel stamps from another clock: no decision (no SPIN), counted as a stamp problem', not bits(bad)
          and node.spin.episodes == n and node.spin_skips['stamp'] >= 100, f"{node.spin_skips}")
    node.report()                                     # must warn about the stamps (seen in the output)
    check('report() resets the counters', node.spin_skips == {'gyro': 0, 'steer': 0, 'stamp': 0})
    drive(1.0, v=2.0)

    # --- switch off: the check still runs (counted, logged) but the bit is never set
    node.set_parameters([Parameter('use_spin_flag', value=False)])
    n = node.spin.episodes
    off = drive(0.5, v=2.0, r=4.0) + drive(1.0, v=2.0)
    check('use_spin_flag false: never set, still counted', not bits(off) and node.spin.episodes == n + 1,
          f'{node.spin.episodes - n} counted')
    node.set_parameters([Parameter('use_spin_flag', value=True)])
    back = drive(0.5, v=2.0, r=4.0) + drive(1.0, v=2.0)
    check('use_spin_flag true again: set', bool(bits(back)))

    # --- a crash during a spin: both bits, independently
    node.crash_cb(clock[0])
    both = drive(0.5, v=2.0, r=4.0) + drive(1.0, v=0.0)
    check('crash during a spin: bits 12 and 13 both set', bool(bits(both, CRASH)) and bool(bits(both, SPIN)))
    check('STALL (bit 14) never set by anything here', not any(m.flags & STALL for m in cap.msgs))

    # --- the 5 s report line formats with the SPIN counter and the margin
    try:
        node.report()
        check('report() formats with the SPIN counter and max excess', True)
    except Exception as e:                            # noqa: BLE001
        check('report() formats with the SPIN counter and max excess', False, repr(e))

    node.destroy_node()
    rclpy.try_shutdown()
    print(f'\n{sum(RESULTS)} of {len(RESULTS)} passed')
    return 0 if all(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
