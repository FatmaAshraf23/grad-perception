#!/usr/bin/env python3
"""StateEstimate publisher (APEX Perception -> Control contract v0.3; v0.2 + two health flags, 2026-10-24).

Turns the global EKF output into the message control consumes:

    /odom/ekf (100 Hz, one per IMU sample) ─┐
    /vehicle/measured (steering) ───────────┼─> this node ─> /state_estimate
    /ekf/nis (one per ACCEPTED AMCL fix) ───┤                (apex_msgs/StateEstimate)
    /ekf/map_check (v0.3, map mismatch) ────┤
    /ekf/slip (Fix 3, wheel slip) ──────────┤
    /ekf/imu_gap (Fix 2, IMU dropout) ──────┤
    /imu/data, /initialpose (health only) ──┘
                                     + apex_track (s_abs, e_y, e_psi, kappa)

ONE OUTPUT PER /odom/ekf MESSAGE, SAME TIMESTAMP
    ekf_global publishes once per IMU sample, stamped with that sample's time =
    "the time the state is valid". We copy that stamp unchanged and do NOT
    predict forward (contract section 5: control owns latency compensation).
    publish_us - stamp_us is therefore the real estimator latency.

WHAT IS HONEST AND WHAT IS STILL A PLACEHOLDER (v0, 2026-10-02)
    real    x, y, psi, r, s_abs, s_track, lap, e_y, e_psi, std_xy, std_psi,
            std_e_y, std_e_psi (= sqrt(std_psi^2 + (kappa * std along track)^2)),
            mode, flags, timing fields
    model   vx = v cos(beta), vy = v sin(beta) with the SAME sideslip as the EKF
            (vehicle_model.py, parameters beta_model / slip_k / slip_file, 2026-10-18):
            'steer' = no-slip kinematic bicycle from the steering, beta = atan(lr/(lf+lr) tan(steering));
            'slip'  = from the gyro with rear-tyre slip, vy = r (lr - K vx^2).
            FLAG_VY_KINEMATIC is set while the model has no tyre slip ('steer', or K = 0).
    rough   std_vx, std_vy, std_r: simple parameter models until the EKF
            exports its own velocity uncertainty (racing-speed work)
    zero    ax, ay ("recommended" fields; not estimated yet)
    unset   FLAG_OFF_TRACK (needs track widths in apex_track)

REFERENCE POINT
    The EKF propagates position along yaw + beta (the CG velocity direction of
    the kinematic bicycle model), i.e. its point is the CG, like the gym's
    single-track model. `ref_to_cg_m` = distance from the EKF point forward to
    the CG: 0.0 here; on the real car set it if the EKF reference is the rear
    axle (then = lr). Checked against sim truth in the evaluation step.

MODES (contract section 6, thresholds provisional = parameters)
    INIT     until the first accepted AMCL correction and std_xy <= 0.15 m
    OK       std_xy <= 0.15 m and an accepted AMCL fix within the last 0.3 s of DRIVING (or the last 0.10 m, LOW SPEED below)
    DEGRADED std_xy 0.15-0.30 m, or 0.3-1.0 s of driving without an accepted fix,
             or (v0.3) FLAG_MAP_MISMATCH, or (v0.3) FLAG_ESTIMATOR_LAG, or (Fix 3) FLAG_WHEEL_SLIP
    LOST     std_xy > 0.30 m, or > 1.0 s of driving without an accepted fix
    Priority INIT (until the first good fix) > LOST > DEGRADED > OK: the v0.3 checks can only turn OK
    into DEGRADED, never LOST into DEGRADED; their flags are set in every mode.
    LiDAR staleness counts DRIVING time only: AMCL deliberately stops updating
    while the car stands still (update_min_d), which is not a fault -- and after
    a long wait at the start line the car must not be LOST the moment it sets off.
    LOW SPEED (2026-11-15, lidar_stale_m 0.10 m, ON by default; 0.0 = the time rule above only): AMCL also only updates after
    update_min_d of travel and then needs the next scan (7 Hz), so the time to the next fix is a whole
    number of scan periods: 1 above ~0.35 m/s, 2 (0.286 s, 14 ms under the limit) at 0.3 m/s, 3 (0.43 s)
    at 0.15 m/s -> "stale" although nothing is wrong (jobs 259-261, Simulation handoff APEX-LOC-2026-11-14).
    With lidar_stale_m > 0 the LiDAR is stale only when BOTH are true: driven time since the fix >
    lidar_stale_s AND driven distance since the fix > lidar_stale_m. Above lidar_stale_m / lidar_stale_s
    (0.33 m/s for 0.10 m) the distance is always reached first -> identical to the time rule (job 261:
    40 racing / fault bags, 7589 stale messages, none changed). LOST is unchanged (stale AND > lidar_lost_s).

HEALTH CHECKS NEW IN CONTRACT v0.3 (2026-10-24; offline evidence: control_data/v03_threshold_eval.py)
    FLAG_MAP_MISMATCH (1024): ekf_global's map check says the pose is wrong (map_check.MismatchAlarm:
        the LiDAR scan vs the map at the EKF pose; ON after 2 bad scans in a row, OFF after 4 clean
        scans in a row and >= 0.5 s; see ekf_node MAP CHECK). Delivered by state_pipeline
        (ekf_global.map_check_hooks -> map_check_cb) or, as separate nodes, on map_check_topic.
        It is in every message published after the scan that switched it was processed.
        use_map_check false = ignore it (shadow mode, e.g. before the real-track thresholds are fitted).
    FLAG_ESTIMATOR_LAG (2048): health.LagMonitor on the age of each estimate when it is published
        (now - stamp): ON after lag_k (2) messages in a row older than lag_on_ms (25 ms), OFF once
        every message is younger than lag_off_ms (10 ms) for lag_clear_s (1 s). lag_check false = off.
        A process that is completely stuck publishes nothing -> only control's own age check
        (now - stamp_us <= valid_for_ms) can notice that.
    FLAG_WHEEL_SLIP (8, defined since v0.2, ACTIVE since 2026-10-26, Fix 3): ekf_global's wheel-slip check
        (slip_check.SlipCheck: wheel speed vs the IMU's forward acceleration; ON after 2 wheel samples in a row
        that disagree by > 0.20 m/s + 0.03 s * |a|). While it is on the EKFs move the car with the IMU speed
        ("wheel de-weighted", as the contract says) and vx in this message is that speed. Delivered by
        state_pipeline (ekf_global.slip_hooks -> slip_cb) or, as separate nodes, on slip_topic.
        use_slip_check false = ignore it (shadow mode).
    IMU DROPOUT (Fix 2, 2026-10-27; contract Option A, approved by control for development + synthetic evaluation):
        with ekf_node imu_gap_predict true the EKFs keep predicting from wheel + steering while the IMU is silent and
        /odom/ekf arrives at the WHEEL rate, stamped with the wheel sample (stamp amendment pending with control).
        ekf_global's imu_gap state (gap_hooks -> imu_gap_cb, or imu_gap_topic): while not OK (GAP, or RECOVERING =
        the returning gyro not validated yet) FLAG_IMU_STALE (2) is set and the mode is at least DEGRADED; LOST once
        there has been no TRUSTED gyro sample for more than imu_gap_lost_s (control: 50 ms, provisional); after the
        recovery the mode stays DEGRADED until a fresh accepted AMCL fix (no automatic return to OK) -- if the car
        MOVED during the dropout. A parked car cannot drift (and AMCL does not update while it stands), so then the
        recovery is enough (job 207: otherwise a dropout on the start line blocked OK until the car drove).
        use_imu_gap false = ignore it.
    WHEEL DATA LOST (Fix 4, 2026-10-30; LOST limit = a proposal to control): FLAG_WHEEL_STALE (4) has always been set
        when no /vehicle/measured arrived for wheel_stale_s (50 ms) -- but it never changed the mode, so a dead wheel
        link gave mode OK while the EKFs drove on with a frozen speed (fault F11, job 221: up to 52 m off, OK for
        2.2 s). Now (use_wheel_stale true): FLAG_WHEEL_STALE -> at least DEGRADED; no wheel data for wheel_lost_s
        (1.0 s) -> LOST. Measured on this node's own clock (not ekf_global's), so it also works with ekf_node
        wheel_gap_predict false. Meanwhile the EKFs predict with the IMU speed and their std_xy grows honestly
        (ekf_node UPDATE 5); after the data is back the std thresholds (std_ok_m) keep the mode DEGRADED until AMCL
        fixes have shrunk it. Clean runs (18 recorded, incl. the CPU-lag fault F07): FLAG_WHEEL_STALE never set.
        use_wheel_stale false = the old behaviour (flag only).
    valid_for_ms 50 (v0.2: 30): control's age limit, as control proposed (2026-10-21); provisional
        until measured on the Pi.
    schema_version 'apex-state-estimate/1.1': same fields, two new flag bits (minor version).

EVENT BITS (2026-12-09, planning's safety-supervisor request; schema 'apex-state-estimate/1.2', minor version: same
fields, three new flag bits). The supervisor detects nothing itself: any of these bits -> SAFE_STOP (it brakes, the car
stays stopped until a person rearms it). An event bit is held 1 for >= event_hold_s (0.5 s) of message stamps from the
first message after the event (event_flags.HeldEvent), so a 50 Hz supervisor cannot miss it. Event bits NEVER change
mode (mode = localization quality; a car standing at the wall after a crash is still well localized).
    FLAG_CRASH (4096, bit 12): the estimator's crash decision (wheel_stuck.py CRASH / BOUNCE: the wheel stops or drops
        faster than braking allows AND the IMU felt a hit >= 15 m/s^2 above the braking with real speed lost) -- the
        same moment as the 'CRASH: ...' / 'CRASH: bounce ...' log lines. Delivered by state_pipeline (on_crash ->
        crash_cb, stamped with the wheel sample that confirmed it). Separate nodes (own_inputs=True) have no crash
        test, so the bit is only set in the merged pipeline (the default). use_crash_flag false = never set.
    FLAG_SPIN (8192, bit 13, 2026-12-14): the car rotates faster than its steering explains (spin_check.SpinCheck).
        r_kin = vx tan(steering) / L is the yaw rate of a car that does not slide. The yaw rates the steering of the
        last spin_window_s (0.3 s) explains form the band [min(0, all those r_kin), max(0, all those r_kin)] (the
        car follows a steering change late, so a corner exit is not a spin). SPIN = the yaw rate lies more than
        spin_r_thr (1.0 rad/s) outside that band in every message for spin_t_s (0.1 s). One-sided: understeer (r
        between 0 and r_kin, a fast corner) is never a spin; turning MORE than asked or AGAINST the steering is.
        L = spin_wheelbase_m, 0 = lf + lr (sim 0.33; must be 0.257 on the TT-02). The bit stays 1 while the car
        spins and >= event_hold_s after. No decision during an IMU dropout (the yaw rate is not measured then).
        STEERING AT THE STATE'S STAMP (2026-12-15): each yaw rate is compared with the steering valid at the state's
        own stamp (spin_check.SteerHistory: the newest /vehicle/measured sample stamped at or before it), not the
        newest steering received; if that sample is older than spin_steer_max_age_s (0.1 s) there is no decision
        (wheel data lost). Job 400 replayed the check on 464 recorded runs: all 30 false SPINs were wheel-fault
        runs -- the steering froze at ~0 during a wheel-data dropout while the car drove a corner (F11, 15 runs),
        or old code that set vx = 0 for a stuck wheel (F12d before the Nov-8 fix, 2 runs). The report counts the
        messages without a decision; it warns if wheel data arrives but its stamps never fit (bridge clock).
        Standing still: any yaw rate > spin_r_thr is a spin (also a car turned by hand). use_spin_flag false =
        the bit is never set (the check still runs, logs and reports its largest excess).
    FLAG_STALL (16384, bit 14): defined, NOT set. STALL compares the command with the motion, so (14 Dec) it is
        proposed to live in the supervisor, which owns the command, using vx_mps of this message.

MERGED PIPELINE (2026-10-03): state_pipeline.py runs this node in the same process
as both EKFs (own_inputs=False) and calls odom_cb / wheel_cb / imu_cb / fix_cb
directly -- one IMU and one wheel subscription for all three nodes.

Real car: identical node. Only the inputs change (STM32 bridge, MPU-6050
driver, rplidar), see the implementation guide.
"""
import math
import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from ament_index_python.packages import get_package_share_directory
from apex_msgs.msg import StateEstimate as SE
from apex_track import load_track, wrap
from state_estimation.calibration import load_steering
from state_estimation.vehicle_model import sideslip_from_params
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64, Float64MultiArray

from state_estimation.event_flags import HeldEvent
from state_estimation.health import LagMonitor
from state_estimation.spin_check import SpinCheck, SteerHistory

SCHEMA = 'apex-state-estimate/1.2'           # 1.1 = contract v0.3; 1.2 (2026-12-09) = + event bits 12-14 (minor version)


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def stamp_us(t):
    return int(t.nanoseconds // 1000)


class StateEstimateNode(Node):

    def __init__(self, own_inputs=True):
        # own_inputs=False: state_pipeline.py (same process as both EKFs) calls odom_cb,
        # wheel_cb, imu_cb and fix_cb directly instead of through subscriptions
        super().__init__('state_estimate')
        d = self.declare_parameter
        d('track_yaml', '')                    # '' = apex_track's tracks/<track>/track.yaml
        d('track', 'levine')
        d('lf', 0.15875); d('lr', 0.17145)     # same values as ekf_node (shared vehicle config later)
        d('beta_model', 'slip')                # same sideslip model as ekf_node (vehicle_model.py)
        d('slip_k', -1.0)
        d('slip_file', '~/.ros/vehicle_slip.yaml')
        d('ref_to_cg_m', 0.0)                  # EKF point -> CG along body x (see docstring)
        d('valid_for_ms', 50)                  # contract v0.3 (v0.2: 30): control uses a state until stamp + this
        # provisional thresholds (contract section 6)
        d('std_ok_m', 0.15)
        d('std_lost_m', 0.30)
        d('lidar_stale_s', 0.3)
        d('lidar_lost_s', 1.0)
        d('lidar_stale_m', 0.10)               # m driven since the fix that "stale" ALSO needs; 0 = time rule only (docstring LOW SPEED)
        d('moving_speed', 0.1)                 # m/s; below = standing still
        d('imu_stale_s', 0.025)                # sim IMU 100 Hz (real car 200 Hz -> 0.010)
        d('wheel_stale_s', 0.05)               # sim wheel 50 Hz (real car -> 0.030)
        d('use_wheel_stale', True)             # FLAG_WHEEL_STALE -> DEGRADED, LOST after wheel_lost_s (Fix 4)
        d('wheel_lost_s', 1.0)                 # s without wheel data -> LOST (proposal to control, Fix 4)
        d('correction_step_m', 0.05)
        d('near_singular', 0.3)                # flag when 1 - kappa*e_y < this
        # contract v0.3 health checks (docstring HEALTH CHECKS)
        d('use_map_check', True)               # FLAG_MAP_MISMATCH from ekf_global's map check -> DEGRADED
        d('map_check_topic', '/ekf/map_check') # separate nodes only (state_pipeline calls map_check_cb)
        d('lag_check', True)                   # FLAG_ESTIMATOR_LAG -> DEGRADED
        d('use_slip_check', True)              # FLAG_WHEEL_SLIP from ekf_global's slip check -> DEGRADED (Fix 3)
        d('use_imu_gap', True)                 # IMU dropout state from ekf_global -> FLAG_IMU_STALE, DEGRADED / LOST (Fix 2)
        d('imu_gap_topic', '/ekf/imu_gap')     # separate nodes only (state_pipeline calls imu_gap_cb)
        d('imu_gap_lost_s', 0.05)              # s without a trusted gyro -> LOST (control, provisional)
        # event bits for the safety supervisor (docstring EVENT BITS)
        d('use_crash_flag', True)              # FLAG_CRASH from state_pipeline's crash decision
        d('event_hold_s', 0.5)                 # each event bit stays 1 this long (supervisor: >= 0.5 s); read at start-up
        d('use_spin_flag', True)               # FLAG_SPIN from spin_check.SpinCheck (the check always runs)
        d('spin_r_thr', 1.0)                   # rad/s the yaw rate may lie outside what the steering explains ...
        d('spin_t_s', 0.1)                     # ... in every message for this long = a spin; read at start-up
        d('spin_window_s', 0.3)                # the steering of the last ... s explains the yaw rate (servo + car lag)
        d('spin_wheelbase_m', 0.0)             # L in r_kin = vx tan(steering) / L; 0 = lf + lr (TT-02: 0.257)
        d('spin_steer_max_age_s', 0.1)         # no SPIN decision if the steering valid at a state's stamp is older
        d('slip_topic', '/ekf/slip')           # separate nodes only (state_pipeline calls slip_cb)
        d('lag_on_ms', 25.0)                   # ON: estimate older than this when published ...
        d('lag_k', 2)                          #     ... in this many messages in a row
        d('lag_off_ms', 10.0)                  # OFF: every message younger than this ...
        d('lag_clear_s', 1.0)                  #      ... for this long
        d('start_zone_m', 2.0)                 # starting this far BEHIND the line -> lap -1
        # rough velocity uncertainty models (until the EKF exports them)
        d('std_vx_rel', 0.01); d('std_vx_min', 0.02)
        d('std_vy_rel', 0.05); d('std_vy_min', 0.02)
        d('std_r', 0.01)
        d('stats_every_s', 5.0)
        d('initialpose_topic', '/initialpose')  # a start pose = FLAG_FILTER_RESET (sim tests: /initialpose_est)
        # steering calibration (steer_calib) for beta -> vx, vy; 'none' = measured steering as it is
        d('steer_calib_file', '~/.ros/steering_calibration.yaml')
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        path = p('track_yaml') or (get_package_share_directory('apex_track')
                                   + f"/tracks/{p('track')}/track.yaml")
        self.track = load_track(path)
        self.get_logger().info(f'track {self.track.track_id}, hash {self.track.track_hash}, '
                               f'L = {self.track.L:.2f} m ({path})')
        self.steer_cal, problem = load_steering(p('steer_calib_file'))
        if problem:
            self.get_logger().warn(problem)
        else:
            self.get_logger().info(self.steer_cal.describe())
        self.sideslip, slip_msg, slip_warn = sideslip_from_params(
            str(p('beta_model')).strip().lower(), p('lf'), p('lr'), p('slip_k'), p('slip_file'))
        (self.get_logger().warn if slip_warn else self.get_logger().info)(slip_msg)

        self.seq = 0
        self.steer = 0.0
        self.last_wheel_t = None               # node clock (s) of the last /vehicle/measured
        self.last_imu_t = None
        self.last_fix_t = None                 # node clock (s) of the last ACCEPTED AMCL fix
        self.driven_since_fix = 0.0            # s of DRIVING since that fix (standing doesn't count)
        self.dist_since_fix = 0.0              # m driven since that fix (lidar_stale_m)
        self.prev = None                       # (t_s, x, y, v, psi) of the previous EKF message
        self.reset_pending = False
        self.mode = SE.MODE_INIT
        self.first = True
        self.lat_us, self.proc_us, self.mode_count = [], [], [0, 0, 0, 0]
        self.clock_steps = 0                   # messages published BEFORE their own stamp
        self.map_alarm = False                 # ekf_global's map-mismatch alarm (map_check_cb)
        self.map_checks = 0                    # map-check results received since the last report
        self.lag_mon = LagMonitor(p('lag_on_ms'), p('lag_k'), p('lag_off_ms'), p('lag_clear_s'))
        self.wheel_slip = False                # ekf_global's wheel-slip flag (slip_cb, Fix 3)
        self.imu_gap_state = 0                 # ekf_global's IMU-dropout state (imu_gap_cb, Fix 2): 0 OK 1 GAP 2 RECOVERING
        self.imu_gap_len = 0.0                 # s since its last trusted gyro sample
        self.gap_need_fix = False              # after a dropout: OK only after a fresh accepted AMCL fix ...
        self.gap_moved = False                 # ... if the car moved during the dropout / recovery
        # messages with each flag since the last report
        self.flag_msgs = {'map': 0, 'lag': 0, 'slip': 0, 'gap': 0, 'wheel': 0, 'crash': 0, 'spin': 0}
        self.crash_ev = HeldEvent(p('event_hold_s'))   # FLAG_CRASH (docstring EVENT BITS)
        wb = float(p('spin_wheelbase_m'))
        L_spin = wb if wb > 0.0 else float(p('lf')) + float(p('lr'))
        self.spin = SpinCheck(L_spin, float(p('spin_r_thr')), float(p('spin_t_s')), float(p('spin_window_s')))
        self.spin_ev = HeldEvent(p('event_hold_s'))    # FLAG_SPIN, held while spinning + event_hold_s
        self.spin_peak = 0.0                   # largest excess (rad/s) since the last report: the margin to a SPIN
        self.steer_hist = SteerHistory(2.0)    # steering by its own stamps: SPIN uses the steering AT the state's stamp
        self.spin_skips = {'gyro': 0, 'steer': 0, 'stamp': 0}   # msgs without a SPIN decision since the last report
        self.get_logger().info(
            f'FLAG_SPIN: yaw rate > {self.spin.r_thr:.2f} rad/s outside what the steering of the last '
            f'{self.spin.window:.2f} s explains, for {self.spin.t_spin:.2f} s; wheelbase {L_spin:.3f} m'
            + (' (lf + lr)' if wb <= 0.0 else '') + ('' if p('use_spin_flag') else ' -- use_spin_flag false: bit OFF'))

        self.pub = self.create_publisher(SE, '/state_estimate', 10)
        if own_inputs:
            self.create_subscription(Odometry, '/odom/ekf', self.odom_cb, 50)
            self.create_subscription(AckermannDriveStamped, '/vehicle/measured', self.wheel_cb, 50)
            self.create_subscription(Imu, '/imu/data', self.imu_cb, 100)
            self.create_subscription(Float64, '/ekf/nis', self.fix_cb, 10)
            self.create_subscription(Float64MultiArray, p('map_check_topic'), self.map_check_cb, 10)
            self.create_subscription(Float64MultiArray, p('slip_topic'), self.slip_cb, 50)
            self.create_subscription(Float64MultiArray, p('imu_gap_topic'), self.imu_gap_cb, 50)
        self.create_subscription(PoseWithCovarianceStamped, p('initialpose_topic'), self.reset_cb, 10)
        self.create_timer(p('stats_every_s'), self.report)

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # --- inputs used only for health ------------------------------------------------
    def wheel_cb(self, msg):
        self.steer = self.steer_cal.correct(msg.drive.steering_angle)
        self.last_wheel_t = self.now_s()
        st = msg.header.stamp
        self.steer_hist.add(st.sec + st.nanosec * 1e-9, self.steer)   # FLAG_SPIN: steering at each state's stamp

    def imu_cb(self, _msg):
        self.last_imu_t = self.now_s()

    def fix_cb(self, _msg):
        self.last_fix_t = self.now_s()
        self.driven_since_fix = 0.0
        self.dist_since_fix = 0.0
        if self.imu_gap_state == 0:            # a fresh fix after the dropout's recovery (Fix 2)
            self.gap_need_fix = False

    def map_check_cb(self, msg):
        """One map-check result of ekf_global (Float64MultiArray; field 6 = the alarm 0/1, see ekf_node)."""
        if len(msg.data) > 6:
            self.map_alarm = msg.data[6] > 0.5
            self.map_checks += 1

    def slip_cb(self, msg):
        """One decided wheel sample of ekf_global's slip check (Float64MultiArray; field 1 = slip 0/1, see ekf_node)."""
        if len(msg.data) > 1:
            self.wheel_slip = msg.data[1] > 0.5

    def imu_gap_cb(self, msg):
        """ekf_global's IMU-dropout state (Float64MultiArray [stamp, state, s since the last trusted gyro, r]; Fix 2)."""
        if len(msg.data) > 2:
            prev, self.imu_gap_state = self.imu_gap_state, int(round(msg.data[1]))
            self.imu_gap_len = float(msg.data[2])
            if prev == 0 and self.imu_gap_state != 0:         # a new dropout
                self.gap_need_fix, self.gap_moved = True, False
            elif self.imu_gap_state == 0 and not self.gap_moved:
                self.gap_need_fix = False                       # parked all along: nothing can have drifted

    def reset_cb(self, _msg):
        self.reset_pending = True

    def crash_cb(self, t_s):
        """state_pipeline's crash decision (CRASH or BOUNCE) at sensor time t_s -> FLAG_CRASH held (docstring EVENT BITS)."""
        self.crash_ev.trigger(t_s)
        if self.get_parameter('use_crash_flag').value:
            self.get_logger().warn(f'FLAG_CRASH set (crash #{self.crash_ev.count} at t = {t_s:.3f} s), held '
                                   f'{self.crash_ev.hold_s:.1f} s from the next message')

    # --- main: one StateEstimate per EKF message -----------------------------------
    def odom_cb(self, odom):
        t_wall0 = time.perf_counter()
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        now = self.now_s()
        t_valid = Time.from_msg(odom.header.stamp)

        x_r = odom.pose.pose.position.x
        y_r = odom.pose.pose.position.y
        psi = yaw_from_quat(odom.pose.pose.orientation)
        v = odom.twist.twist.linear.x          # EKF speed k*v_meas (along the CG velocity)
        r = odom.twist.twist.angular.z         # gyro, bias removed by the EKF

        # CG position (no-op in sim, ref_to_cg_m = 0)
        c, s = math.cos(psi), math.sin(psi)
        x = x_r + p('ref_to_cg_m') * c
        y = y_r + p('ref_to_cg_m') * s

        # body velocities at the CG, the EKF's sideslip model (vehicle_model)
        beta = self.sideslip.beta(v, r, self.steer)
        vx, vy = v * math.cos(beta), v * math.sin(beta)

        # Frenet (apex_track): continuous s_abs, lap counting, reseed detection
        s_abs, s_tr, e_y, e_psi, kappa = self.track.project(x, y, psi)
        if self.first and s_tr > self.track.L - p('start_zone_m'):
            self.track.lap = -1                # started just behind the line
            s_abs -= self.track.L
        lap = self.track.lap

        # uncertainty
        cov = np.array(odom.pose.covariance).reshape(6, 6)
        Pxy = cov[:2, :2]
        std_xy = math.sqrt(max(float(np.linalg.eigvalsh(Pxy).max()), 0.0))
        std_psi = math.sqrt(max(cov[5, 5], 0.0))
        th = psi - e_psi                       # centre-line tangent heading
        n = np.array([-math.sin(th), math.cos(th)])
        std_e_y = math.sqrt(max(float(n @ Pxy @ n), 0.0))
        # e_psi = psi - theta(s). An error ds in s reads the tangent at the wrong place, and in
        # a corner theta turns kappa rad per metre -> e_psi error ~ -kappa*ds. So sigma(e_psi)
        # also contains the position uncertainty ALONG the track (run se_b, 2026-10-02: 4-5 deg
        # e_psi spikes in Levine's corners while sigma(psi) was ~0.3 deg -> only 67 % in 2 sigma).
        tg = np.array([math.cos(th), math.sin(th)])
        var_s = max(float(tg @ Pxy @ tg), 0.0)
        std_e_psi = math.sqrt(std_psi ** 2 + kappa ** 2 * var_s)

        # health
        moving = abs(v) > p('moving_speed')
        # staleness = DRIVING time since the last accepted fix. AMCL deliberately pauses while
        # the car stands still, so standing time is not a fault (run se_c 2026-10-02: the car
        # waited 2.4 s after its first fix and was reported LOST for 0.26 s when it set off).
        if moving and self.prev is not None:
            dt_drive = (t_valid.nanoseconds * 1e-9) - self.prev[0]
            if 0.0 < dt_drive < 0.5:
                self.driven_since_fix += dt_drive
                self.dist_since_fix += abs(v) * dt_drive
        fix_age = None if self.last_fix_t is None else self.driven_since_fix
        # stale = too long without a fix AND (lidar_stale_m > 0) far enough for AMCL to owe one (docstring LOW SPEED)
        lidar_stale = moving and (fix_age is None or (fix_age > p('lidar_stale_s')
                                                      and self.dist_since_fix > p('lidar_stale_m')))
        flags = SE.FLAG_VY_KINEMATIC if self.sideslip.kinematic else 0
        if lidar_stale:
            flags |= SE.FLAG_LIDAR_STALE
        if self.last_imu_t is not None and now - self.last_imu_t > p('imu_stale_s'):
            flags |= SE.FLAG_IMU_STALE
        wheel_age = math.inf if self.last_wheel_t is None else now - self.last_wheel_t
        if wheel_age > p('wheel_stale_s'):
            flags |= SE.FLAG_WHEEL_STALE
        use_ws = bool(p('use_wheel_stale'))
        wheel_degraded = use_ws and wheel_age > p('wheel_stale_s')      # Fix 4 (docstring WHEEL DATA LOST)
        wheel_lost = use_ws and wheel_age > p('wheel_lost_s')
        if wheel_degraded:
            self.flag_msgs['wheel'] += 1
        if self.prev is not None:
            dt = (t_valid.nanoseconds * 1e-9) - self.prev[0]
            if 0.0 < dt < 0.5:                 # position jump beyond what the motion explains
                px = self.prev[1] + self.prev[3] * math.cos(self.prev[4]) * dt
                py = self.prev[2] + self.prev[3] * math.sin(self.prev[4]) * dt
                if math.hypot(x - px, y - py) > p('correction_step_m'):
                    flags |= SE.FLAG_CORRECTION_STEP
        if self.reset_pending:
            flags |= SE.FLAG_FILTER_RESET
            self.reset_pending = False
        if self.track.reseeded:
            flags |= SE.FLAG_PROJECTION_RESEEDED
        if 1.0 - kappa * e_y < p('near_singular'):
            flags |= SE.FLAG_NEAR_SINGULAR
        # contract v0.3 health checks (docstring HEALTH CHECKS)
        age_ms = (now - t_valid.nanoseconds * 1e-9) * 1000.0     # this estimate's age; publish follows at once
        lagging = self.lag_mon.update(age_ms, now) if p('lag_check') else False
        mismatch = self.map_alarm and bool(p('use_map_check'))
        if mismatch:
            flags |= SE.FLAG_MAP_MISMATCH
            self.flag_msgs['map'] += 1
        if lagging:
            flags |= SE.FLAG_ESTIMATOR_LAG
            self.flag_msgs['lag'] += 1
        slipping = self.wheel_slip and bool(p('use_slip_check'))
        if slipping:
            flags |= SE.FLAG_WHEEL_SLIP
            self.flag_msgs['slip'] += 1
        if self.imu_gap_state != 0 and moving:
            self.gap_moved = True
        use_gap = bool(p('use_imu_gap'))
        gap = use_gap and self.imu_gap_state != 0           # GAP or RECOVERING (Fix 2)
        gap_lost = gap and self.imu_gap_len > p('imu_gap_lost_s')
        gap_degraded = gap or (use_gap and self.gap_need_fix)
        if gap:
            flags |= SE.FLAG_IMU_STALE
            self.flag_msgs['gap'] += 1
        # event bits (docstring EVENT BITS): held >= event_hold_s, never part of the mode decision below
        crash_on = self.crash_ev.active(t_valid.nanoseconds * 1e-9)    # called every message: it runs the hold
        if crash_on and bool(p('use_crash_flag')):
            flags |= SE.FLAG_CRASH
            self.flag_msgs['crash'] += 1
        t_s = t_valid.nanoseconds * 1e-9
        steer_t = self.steer_hist.steer_for(t_s, p('spin_steer_max_age_s'))   # the steering valid at this stamp
        if gap:                                # IMU dropout: the yaw rate is not measured -> no SPIN decision
            self.spin.skip(t_s)
            self.spin_skips['gyro'] += 1
        elif steer_t is None:                  # no steering for this moment (wheel data lost) -> no decision either
            self.spin.skip(t_s)
            self.spin_skips['steer'] += 1
            if wheel_age <= p('wheel_stale_s'):
                self.spin_skips['stamp'] += 1  # ... although wheel data ARRIVES: its stamps do not fit the IMU's
        else:
            n_spins = self.spin.episodes
            if self.spin.update(t_s, r, vx, steer_t):
                self.spin_ev.trigger(t_s)      # held while it spins + event_hold_s after
                if self.spin.episodes != n_spins:
                    sc = self.spin
                    self.get_logger().warn(
                        f'FLAG_SPIN set (spin #{sc.episodes} at t = {t_s:.3f} s): yaw rate {r:+.2f} rad/s, the '
                        f'steering of the last {sc.window:.2f} s explains {sc.lo:+.2f} .. {sc.hi:+.2f}, excess '
                        f'{sc.excess:.2f} > {sc.r_thr:.2f} rad/s for {sc.t_spin:.2f} s (vx {vx:+.2f} m/s, steering '
                        f'{steer_t:+.3f} rad at this stamp)'
                        + ('' if p('use_spin_flag') else ' -- use_spin_flag false: bit NOT set'))
        self.spin_peak = max(self.spin_peak, self.spin.excess)
        if self.spin_ev.active(t_s) and bool(p('use_spin_flag')):    # active() every message: it runs the hold
            flags |= SE.FLAG_SPIN
            self.flag_msgs['spin'] += 1

        # mode
        if self.mode == SE.MODE_INIT and (self.last_fix_t is None or std_xy > p('std_ok_m')):
            mode = SE.MODE_INIT                # stays INIT until the first good fix
        elif std_xy > p('std_lost_m') or (lidar_stale and fix_age is not None
                                          and fix_age > p('lidar_lost_s')) or gap_lost or wheel_lost:
            mode = SE.MODE_LOST
        elif (std_xy > p('std_ok_m') or lidar_stale or mismatch or lagging or slipping or gap_degraded
              or wheel_degraded):
            mode = SE.MODE_DEGRADED
        else:
            mode = SE.MODE_OK
        if mode != self.mode:
            extra = (', MAP MISMATCH' if mismatch else '') + (f', ESTIMATOR LAG {age_ms:.0f} ms' if lagging else '') + (
                f', NO WHEEL DATA {1000 * wheel_age:.0f} ms' if wheel_degraded and math.isfinite(wheel_age) else
                (', NO WHEEL DATA yet' if wheel_degraded else '')) + (
                f', IMU DROPOUT {1000 * self.imu_gap_len:.0f} ms' if gap else (', after IMU dropout: waiting for a fix'
                                                                             if gap_degraded else ''))
            self.get_logger().info(f'mode {self.mode} -> {mode} (std_xy {std_xy*100:.1f} cm, '
                                   f'driven since fix {fix_age if fix_age is None else round(fix_age, 2)} s, '
                                   f'{self.dist_since_fix:.2f} m{extra})')
        self.mode = mode

        # message
        m = SE()
        m.header.stamp = odom.header.stamp     # valid time, unchanged
        m.header.frame_id = odom.header.frame_id or 'map'
        m.schema_version = SCHEMA
        m.sequence_id = self.seq
        m.stamp_us = stamp_us(t_valid)
        m.track_id, m.track_hash = self.track.track_id, self.track.track_hash
        m.x_m, m.y_m, m.psi_rad = x, y, wrap(psi)
        m.vx_mps, m.vy_mps, m.r_radps = vx, vy, r
        m.s_abs_m, m.e_y_m, m.e_psi_rad = s_abs, e_y, e_psi
        m.s_track_m, m.lap = s_tr, lap
        m.ax_mps2 = m.ay_mps2 = 0.0
        m.std_xy_m, m.std_psi_rad = std_xy, std_psi
        m.std_vx_mps = max(p('std_vx_min'), p('std_vx_rel') * abs(vx))
        m.std_vy_mps = max(p('std_vy_min'), p('std_vy_rel') * abs(vx))
        m.std_r_radps = p('std_r')
        m.std_e_y_m, m.std_e_psi_rad = std_e_y, std_e_psi
        m.mode, m.flags = mode, flags
        m.valid_for_ms = p('valid_for_ms')
        m.publish_us = stamp_us(self.get_clock().now())   # last thing before sending
        self.pub.publish(m)

        self.seq = (self.seq + 1) % (1 << 32)
        self.first = False
        self.prev = (t_valid.nanoseconds * 1e-9, x, y, v, psi + beta)
        lat = m.publish_us - m.stamp_us
        if lat < 0:
            # only possible if the system clock stepped BACKWARDS while this message was in
            # flight (WSL does this). Not estimator latency -> counted, kept out of the stats.
            self.clock_steps += 1
            if self.clock_steps == 1 or self.clock_steps % 10 == 0:
                self.get_logger().warn(f'published {-lat / 1000:.1f} ms BEFORE its stamp -- the '
                                       f'system clock stepped backwards ({self.clock_steps} so far). '
                                       'Real car: time sync must slew, not step.')
        else:
            self.lat_us.append(lat)
        self.proc_us.append((time.perf_counter() - t_wall0) * 1e6)
        self.mode_count[mode] += 1

    def report(self):
        if not self.lat_us:
            if self.seq == 0:
                self.get_logger().info('waiting for /odom/ekf ...')
            return
        lat, proc = np.array(self.lat_us) / 1000.0, np.array(self.proc_us)
        n = len(lat)
        names = ['INIT', 'OK', 'DEGRADED', 'LOST']
        modes = ' '.join(f'{names[i]} {c}' for i, c in enumerate(self.mode_count) if c)
        self.get_logger().info(
            f'{n} msgs ({n / self.get_parameter("stats_every_s").value:.0f} Hz) | latency stamp->publish '
            f'mean {lat.mean():.1f} p95 {np.percentile(lat, 95):.1f} max {lat.max():.1f} ms | '
            f'node work mean {proc.mean():.0f} us | modes: {modes} | lap {self.track.lap}'
            f" | v0.3: map checks {self.map_checks}{'' if self.get_parameter('use_map_check').value else ' (ignored)'}, "
            f"MAP MISMATCH msgs {self.flag_msgs['map']}, LAG msgs {self.flag_msgs['lag']}, "
            f"WHEEL SLIP msgs {self.flag_msgs['slip']}{'' if self.get_parameter('use_slip_check').value else ' (ignored)'}, "
            f"IMU DROPOUT msgs {self.flag_msgs['gap']}, NO WHEEL DATA msgs {self.flag_msgs['wheel']}"
            f"{'' if self.get_parameter('use_wheel_stale').value else ' (ignored)'}, "
            f"CRASH msgs {self.flag_msgs['crash']}{'' if self.get_parameter('use_crash_flag').value else ' (off)'}, "
            f"SPIN msgs {self.flag_msgs['spin']}{'' if self.get_parameter('use_spin_flag').value else ' (off)'} "
            f'(max excess {self.spin_peak:.2f} of {self.spin.r_thr:.2f} rad/s; no decision: IMU dropout '
            f"{self.spin_skips['gyro']}, no steering at the stamp {self.spin_skips['steer']}) "
            f'(lag episodes so far {self.lag_mon.episodes}, crashes so far {self.crash_ev.count}, '
            f'spins so far {self.spin.episodes})'
            + (f' | clock steps so far: {self.clock_steps}' if self.clock_steps else ''))
        self.lat_us, self.proc_us, self.mode_count = [], [], [0, 0, 0, 0]
        self.map_checks = 0
        self.flag_msgs = {'map': 0, 'lag': 0, 'slip': 0, 'gap': 0, 'wheel': 0, 'crash': 0, 'spin': 0}
        self.spin_peak = 0.0
        if self.spin_skips['stamp']:
            self.get_logger().warn(
                f"FLAG_SPIN could not decide in {self.spin_skips['stamp']} msgs although wheel data arrives: no "
                '/vehicle/measured sample is stamped within spin_steer_max_age_s before the states -- check the '
                'time stamps of the wheel bridge (they must use the same clock as the IMU)')
        self.spin_skips = {'gyro': 0, 'steer': 0, 'stamp': 0}


def main():
    rclpy.init()
    node = StateEstimateNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
