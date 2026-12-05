"""wheel_stuck.py -- F12 "wheel stuck at 0 while driving": a DEAD encoder's readings are treated as MISSING wheel data
(2026-11-08, decision Fatma). numpy-free, no ROS; tests: test/test_wheel_stuck.py.

WHY (job 252, BEFORE): a dead encoder (loose magnet, broken wire) keeps SENDING wheel messages that read 0 while the car
drives. The slip check (slip_check.py) catches it after ~0.1 s (2 samples compared 30 ms later) -- but at 6 m/s that is
~36 cm lost at once, its IMU speed then ran ~0.23 m/s low, and after max_on (3 s) it gives up and re-syncs to the wheel
(= 0) -> wheel 0 for 0.3 s = "PARKED" -> ZUPTs while driving: 16 m off in the 10-s case. Results: 1 s 55 cm, 3 s 96 cm,
10 s 16 m, all with the uncertainty claiming 2-4 cm.

WHAT: a stuck reading is not a measurement, so it is DROPPED before the EKFs / state_estimate see it. Then Fix 4's tested
path for missing wheel data (wheel_gap.py, F11) takes over: the IMU speed, never "parked", the along-track uncertainty
grows honestly, FLAG_WHEEL_STALE -> DEGRADED -> LOST after wheel_lost_s (contract v0.4: wheel data missing 1 s -> LOST).
  STUCK  on the FIRST sample with |v| < v_zero while the last good wheel speed or the IMU speed is > v_min: going from
         0.5 m/s to 0 within one wheel period (20 ms) would take 25 m/s^2 ~ 2.5 g -- this car cannot brake like that, so
         such a 0 is a dead sensor (or wheels locked in a skid: also not a speed to trust). Nothing is lost: the bad
         sample never reaches the EKF.
  STAYS  while the wheel reads ~0 -- even if the car then really stops (a dead sensor must not produce ZUPTs).
  BACK   after k_back samples in a row reading |v| >= v_zero with physically possible changes between them
         (|dv| <= a_max * dt + dv_tol); the k_back-th is delivered, the EKF re-syncs as after a dropout.
  A real stop is never "stuck": the wheel slows down through v_min (the last good speed is small) and the IMU speed with it.
Inputs in the wheel message's raw units (true = k * raw, k ~ 0.97: the thresholds are coarse on purpose).
REAL CAR: the ESP32's wheel rate decides the "one period" argument (100 Hz: even more margin); embedded item B
(flag zero counts while the ESC is driven) would confirm it directly.

CRASH (2026-12-04, option B, decision Fatma): a CRASH also stops the wheel within one period -- and then the 0 is TRUE.
  Simulator, job 371 (car stopped dead at 1.2 m/s, encoder exactly 0, as a real one against a wall): STUCK fired, the zeros
  were dropped -> DEGRADED after 0.04 s, LOST after 1 s, LOST the whole time at the wall and ~0.7 s into the recovery
  reverse; the estimate itself only 6-7 cm off, its 2 sigma 1.8 m (3 s) / 5.3 m (6 s). A dead encoder and a crash differ in
  ONE thing: in a crash the car itself decelerates, and the IMU feels it.
  imu(t, a_fwd) keeps the last 0.5 s of the IMU's forward acceleration (base_link x, + = speeding up forwards).
  At the drop (the sample that would make it STUCK) the IMU samples within +-crash_window (0.1 s) of the drop are tested,
  decelerations measured AGAINST the direction of travel (the sign of the speed before; a crash while reversing pushes
  a_fwd positive) and ABOVE the car's own deceleration just before (mean over the 0.2 s before the window, >= 0): the
  hit has to stand out from braking, because hard braking alone loses ~1.9 m/s in the 0.2-s window (mutation check,
  4 Dec: without this, braking + a vibration could pass as a crash):
    1. a HARD HIT: >= crash_n (2) samples >= crash_a (15 m/s^2 = 1.5 g) above that level. This car brakes at ~1 g at
       most (tyres; the simulator 9.5 m/s^2); one vibration spike is not enough either.
    2. REAL SPEED LOST: that excess deceleration integrated over the window (net, so a bump's +/- ringing cancels) >=
       min(crash_dv_frac * |v before| (0.3), crash_dv_max (0.5 m/s)). Capped because the MPU-6050 is set to +-4 g
       (39 m/s^2): a hard hit clips and loses part of its integral (1 m/s in 20 ms = 50 m/s^2 -> only 0.78 m/s seen).
       FULL THROTTLE (2026-12-05): window samples BEFORE the first hard one count only as >= 0 -- the car's own
       acceleration just before a hit is not taken away from it. Found with the bounce model: 9.5 m/s^2 for the 0.1 s
       before a clipped hit took away ~0.67 m/s of the ~0.8 m/s it shows -> 3 of 6 crashes at full throttle (2, 2.5,
       4 m/s; 20 ms hit, 5 ms IMU filter) were missed and ended STUCK, 3-7 m "through the wall".
  Both true -> CRASH: the zero is delivered (not stuck), and from then on every ~0 is delivered too (the car stands at the
  wall: ZUPTs, mode stays OK) until the wheel turns again (|v| >= v_zero), then the normal checks are back.
  The IMU may show the hit a little AFTER the wheel's first zero (filter delay, message order): the first zero is dropped
  as STUCK, and if the evidence arrives within crash_window of the drop the stuck state is released as a CRASH
  ('crash' event with the number of zeros dropped meanwhile; > 0.1 s later = no crash, normal STUCK).
  The caller (state_pipeline) must also hold the slip check's IMU speed at the wheel's 0 after a crash
  (SlipCheck.crash_hold): the rest of the pulse and a clipped accelerometer would otherwise leave a false speed behind.
  Without IMU samples (imu() never called) or with crash=False: exactly the F12 behaviour above.
  KNOWN LIMITS: a soft hit (< 1.5 g, e.g. a slow push into a wall) is still treated as STUCK (the old behaviour: LOST after
  1 s while it stands); a crash below v_min was never stuck anyway. An encoder that dies AT the moment of a crash stays
  'crashed' (zeros delivered) -- if the car then moves, the slip check catches it (wheel 0 vs the IMU speed).
  The thresholds are simulator values: check them against real crashes / bumps on the car (pulse height and length with
  DLPF 42 Hz, track bumps in the forward axis).

BOUNCE (2026-12-05, decision Fatma): after a crash the encoder does not always read exactly 0 -- the car bounces back off
  the wall (or glances off and rolls on), the wheel reads a small speed, and the 0-test above never runs. Then the slip
  check sees "wheel slow, IMU speed still high" (the IMU missed part of the hit: smoothed in the simulator, clipped at
  +-4 g on the car) and drives the estimate on with the IMU speed. Simulator crash1 (jobs 370/384, model v3 reads
  +0.18 / -0.09 m/s right after the stop): WHEEL SLIP + DEGRADED ~0.2 s, ~3 cm. Offline model of the car
  (test_slip_check.pipeline_crash: a 3 m/s hit, clipped, bounce back at -0.4 m/s): 1.7-7.4 m "through the wall"
  (IMU filter 40 ... 5 ms), and when the bounce ends at 0 the 0-test sees "IMU speed 2 m/s, no hit" -> STUCK -> LOST.
  324 modelled crashes (bounce_update/analysis/compare_old_new.py; 1-4 m/s, cruising or accelerating, IMU filter
  5-40 ms, 20/40 ms hits, bounce back / dead stop / rolling on): 4 Dec code 111 > 0.5 m off, 81 STUCK; with this
  (+ the full-throttle fix above + no slip decisions inside the hold) 3 and 2 -- the same as before in those 5, never
  worse in any.
  SHARP DROP: in ONE step the wheel loses more speed than braking can (against the direction of travel, from > v_min):
      (v_last - v) * sign(v_last) > a_max * dt + dv_tol        (12 m/s^2 * 20 ms + 0.3 = 0.54 m/s at 50 Hz; the same
                                                               "physically possible" bound the BACK test uses)
  -> the same IMU test as above, at the drop, now or on the next samples within crash_window (the IMU may be a little
  late). Both true -> 'crash' event with the wheel's reading -> state_pipeline holds the slip observers at THAT reading
  for 0.3 s (SlipCheck.crash_hold). The sample is DELIVERED either way: a drop is not a dead encoder (a dead one reads 0
  and goes the 0-test's way); without a hit the slip check judges it as before.
  ONE CRASH = ONE EVENT: no new drop test within crash_window after a confirmed crash, and the wheel reaching ~0 within
  crash_window after it is the same crash (the car came to rest: 'crashed' as above, no second test).
  NOT a crash (nothing changes): braking (never faster than a_max), a wheel locking while braking (no hit above the
  braking), an encoder glitch or a bump/landing (the +- ringing loses no net speed) -- only a 'drop' event for the log
  (how often the test starts and what the IMU showed: the data to check the thresholds on the car).
  bounce=False: the 0-test only.
  KNOWN LIMITS: a speed that the encoder electronics smooth over several samples can fall slower than a_max per step at
  low speed -> no test, the old slip-check behaviour (ask embedded how the speed is computed). An encoder that dies within
  crash_window of a confirmed crash looks like the car coming to rest ('crashed'; if the car then moves, the slip check
  sees wheel 0 vs the IMU speed).
"""
from collections import deque


class StuckWheel:

    def __init__(self, v_zero=0.05, v_min=0.5, k_back=3, a_max=12.0, dv_tol=0.3,
                 crash=True, crash_a=15.0, crash_n=2, crash_window=0.1, crash_dv_frac=0.3, crash_dv_max=0.5,
                 bounce=True):
        if not (0.0 < v_zero < v_min) or k_back < 1 or a_max <= 0.0 or dv_tol < 0.0:
            raise ValueError('StuckWheel needs 0 < v_zero < v_min, k_back >= 1, a_max > 0, dv_tol >= 0')
        if crash_a <= 0.0 or crash_n < 1 or crash_window <= 0.0 or not (0.0 < crash_dv_frac <= 1.0) or crash_dv_max <= 0.0:
            raise ValueError('StuckWheel needs crash_a > 0, crash_n >= 1, crash_window > 0, 0 < crash_dv_frac <= 1, '
                             'crash_dv_max > 0')
        self.v_zero, self.v_min, self.k_back = float(v_zero), float(v_min), int(k_back)
        self.a_max, self.dv_tol = float(a_max), float(dv_tol)
        self.crash_on = bool(crash)
        self.bounce_on = bool(crash) and bool(bounce)  # the drop test needs the crash test
        self.crash_a, self.crash_n, self.crash_window = float(crash_a), int(crash_n), float(crash_window)
        self.crash_dv_frac, self.crash_dv_max = float(crash_dv_frac), float(crash_dv_max)
        self.stuck = False
        self.last_good = None          # (t, v) of the newest delivered sample
        self.t_start = None
        self.back = []                 # [(t, v)] candidate samples of a return
        self.events = []               # ('stuck', t, last_good_v, v_imu) | ('back', t, duration_s, n_dropped)
        #                                | ('crash', t_drop, v_before, peak_m_s2, dv_m_s, n_dropped_before, v_drop)
        #                                  v_drop = the wheel's reading at the drop: ~0 = stopped dead, else a BOUNCE
        #                                | ('drop', t_drop, v_before, v_drop, peak_m_s2, dv_m_s): a bounce test that
        #                                  found no hit (nothing changed; for the log)
        self.n_dropped = 0
        self.dropped_total = 0
        self.acc = deque()             # (t, a_fwd) of the last 0.5 s of IMU samples (crash test only)
        self.v_before = None           # signed speed before the drop (direction of travel)
        self.crashed = False           # after a confirmed crash: ~0 readings are real until the wheel turns again
        self.crashes = 0
        self.v_drop = None             # the wheel's reading at the drop (event field)
        self.t_crash = None            # when the last crash was confirmed (one crash = one event)
        self.drop = None               # BOUNCE: (t, v_before, v) of a sharp drop waiting for the IMU (crash_window)
        self.drop_seen = (0.0, 0.0)    # (peak, lost) of its last IMU test
        self.drops = 0                 # sharp drops seen (= IMU tests started by the bounce test)

    def imu(self, t, a_fwd):
        """One IMU sample: time [s], forward acceleration [m/s^2] (base_link x, + = speeding up forwards).
        Kept only for the crash test; never changes a decision by itself."""
        t = float(t)
        self.acc.append((t, float(a_fwd)))
        while self.acc and self.acc[0][0] < t - 0.5:
            self.acc.popleft()

    def crash_evidence(self, t_drop, v_before):
        """(crash?, peak [m/s^2], speed lost [m/s]) from the IMU samples within +-crash_window of t_drop. Decelerations
        are measured against the direction of travel (the sign of v_before) and ABOVE what the car was already doing:
        the mean deceleration over the 0.2 s before the window (braking, >= 0) is subtracted first -- hard braking
        alone loses ~1.9 m/s in the 0.2 s window, so without this only the 1.5 g test would separate a dead encoder
        while braking (+ a vibration) from a crash."""
        if not self.crash_on or v_before is None or v_before == 0.0:
            return False, 0.0, 0.0
        s = 1.0 if v_before > 0.0 else -1.0
        base = [-s * a for ti, a in self.acc if t_drop - self.crash_window - 0.2 <= ti < t_drop - self.crash_window]
        d0 = max(0.0, sum(base) / len(base)) if base else 0.0
        win = [(ti, -s * a - d0) for ti, a in self.acc
               if t_drop - self.crash_window <= ti <= t_drop + self.crash_window]
        if not win:
            return False, 0.0, 0.0
        peak = max(d for _, d in win)
        n_hard = sum(1 for _, d in win if d >= self.crash_a)
        i_hit = next((i for i, (_, d) in enumerate(win) if d >= self.crash_a), None)
        if i_hit:                                      # the car's own ACCELERATION before the hit is not taken away from
            win = [(ti, max(d, 0.0) if i < i_hit else d) for i, (ti, d) in enumerate(win)]   # it (docstring: full throttle)
        lost = sum(0.5 * (da + db) * (tb - ta) for (ta, da), (tb, db) in zip(win, win[1:]))   # net: +/- cancels
        need = min(self.crash_dv_frac * abs(v_before), self.crash_dv_max)
        return (n_hard >= self.crash_n and lost >= need), peak, lost

    def _crash(self, t, v, peak, lost):
        self.events.append(('crash', self.t_start, self.v_before, peak, lost, self.n_dropped if self.stuck else 0,
                            self.v_drop))
        self.stuck, self.crashed, self.back, self.drop = False, True, [], None
        self.crashes += 1
        self.t_crash = t
        self.last_good = (t, v)

    def _recent_crash(self, t):
        """True within crash_window after a confirmed crash (it is still the same crash)."""
        return self.t_crash is not None and 0.0 <= t - self.t_crash <= self.crash_window + 1e-9

    def _bounce(self, t, v):
        """BOUNCE (docstring): a drop faster than braking -> the IMU test, now or on the next samples within
        crash_window (one test at a time; it runs its whole window, also across a short STUCK in between -- it is
        only checked on delivered samples). Only adds a 'crash' event; never changes whether a sample is delivered."""
        if self.drop is None and self.last_good is not None and not self._recent_crash(t):
            tp, vp = self.last_good
            s = 1.0 if vp > 0.0 else -1.0
            if abs(vp) > self.v_min and s * (vp - v) > self.a_max * max(t - tp, 0.0) + self.dv_tol:
                self.drop = (t, vp, v)
                self.drops += 1
        if self.drop is None:
            return
        t_d, vp, v_d = self.drop
        if t - t_d > self.crash_window + 1e-9:         # no hit within the window: not a crash (the slip check's case);
            self.events.append(('drop', t_d, vp, v_d) + self.drop_seen)   # logged: how often this happens on the car
            self.drop = None
            return
        hit, peak, lost = self.crash_evidence(t_d, vp)
        self.drop_seen = (peak, lost)
        if hit:                                        # the car hit something: the wheel's reading is the truth
            self.events.append(('crash', t_d, vp, peak, lost, 0, v_d))
            self.crashes += 1
            self.t_crash, self.drop = t, None

    def check(self, t, v, v_imu=None):
        """a wheel sample (stamp t [s], speed v); v_imu = the IMU (observer) speed or None.
        -> True = DROP it (the wheel is stuck), False = deliver it"""
        t, v = float(t), float(v)
        av = abs(v)
        if self.crashed:                               # standing at the wall after a crash: a ~0 is real
            if av < self.v_zero:
                self.last_good = (t, v)
                return False
            self.crashed = False                       # the wheel turns again: the normal checks are back
        if not self.stuck:
            ref = max(abs(self.last_good[1]) if self.last_good else 0.0, abs(v_imu) if v_imu is not None else 0.0)
            if av < self.v_zero and ref > self.v_min:
                if self.bounce_on and self._recent_crash(t):   # ~0 right after a confirmed crash: the SAME crash, the car
                    self.crashed = True                # came to rest -- no second event, no new test
                    self.last_good = (t, v)
                    return False
                cands = [x for x in ((self.last_good[1] if self.last_good else None), v_imu) if x is not None]
                self.v_before = max(cands, key=abs)
                self.t_start = t
                self.v_drop = v
                hit, peak, lost = self.crash_evidence(t, self.v_before)
                if hit:                                # the IMU already felt the hit: a crash, the 0 is true
                    self._crash(t, v, peak, lost)
                    return False
                self.stuck, self.back, self.n_dropped = True, [], 1
                self.dropped_total += 1
                self.events.append(('stuck', t, self.last_good[1] if self.last_good else None, v_imu))
                return True
            if self.bounce_on:                         # BOUNCE: compares with last_good, so before it is replaced
                self._bounce(t, v)
            self.last_good = (t, v)
            return False
        if av < self.v_zero and self.crash_on and t - self.t_start <= self.crash_window + 1e-9:
            hit, peak, lost = self.crash_evidence(self.t_start, self.v_before)
            if hit:                                    # the hit arrived after the first zero: release as a crash
                self._crash(t, v, peak, lost)
                return False
        if av >= self.v_zero:
            if self.back:
                tp, vp = self.back[-1]
                if abs(v - vp) > self.a_max * max(t - tp, 0.0) + self.dv_tol:
                    self.back = []                     # a jump: not a working encoder yet
            self.back.append((t, v))
            if len(self.back) >= self.k_back:
                self.stuck = False
                self.events.append(('back', t, t - self.t_start, self.n_dropped))
                self.last_good, self.back = (t, v), []
                return False
        else:
            self.back = []
        self.n_dropped += 1
        self.dropped_total += 1
        return True

    def pop_events(self):
        ev, self.events = self.events, []
        return ev
