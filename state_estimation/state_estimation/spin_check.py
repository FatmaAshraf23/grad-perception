#!/usr/bin/env python3
"""spin_check.py -- the FLAG_SPIN decision (bit 13 of /state_estimate) for planning's safety supervisor (2026-12-14).
No ROS, no numpy: unit-tested in test/test_spin_check.py.

WHAT A SPIN IS
    The car ROTATES FASTER THAN ITS STEERING EXPLAINS. A car that rolls without sliding turns at the kinematic
    yaw rate
        r_kin = vx * tan(delta) / L        (vx forward speed, delta front-wheel angle, L wheelbase)
    Tyres always slip a little, so the real yaw rate r is near r_kin but never exactly on it:
      - UNDERSTEER (a fast corner, the front tyres cannot follow): r lies BETWEEN 0 and r_kin -- the car turns
        less than asked. Not a spin, never flagged. (Planning's first proposal |r - r_kin| > r_thr is two-sided and
        would stop the car in every hard corner: 4 m/s, delta 0.3 rad on the TT-02 -> r_kin 4.8 rad/s while the
        tyres allow ~2.5 rad/s.)
      - OVERSTEER / SPIN: the car turns MORE than asked, or AGAINST the steering (when the tail comes round, a
        controller counter-steers, so delta gets the OTHER sign than r).
    So the yaw rates the steering explains form the band [lo, hi] = [min(0, r_kin), max(0, r_kin)], and
        excess = how far r lies outside the band = max(r - hi, lo - r, 0)
    SPIN = excess > r_thr (1.0 rad/s) in every message for t_spin (0.1 s) of stamp time.

THE STEERING LEADS THE CAR (steer_window_s)
    delta comes from /vehicle/measured. On the TT-02 that is the COMMANDED angle (the servo has no position
    feedback), and the yaw rate follows a steering change only after the servo has moved and the car has turned in
    or out (~0.1-0.3 s). At a corner exit the command is already straight while the car still rotates, so a band
    from the newest delta alone would call every corner exit a spin for a moment. Therefore the band is built from
    ALL r_kin values of the last steer_window_s (0.3 s): the yaw rate counts as explained if ANY recent steering
    explains it. A real spin lasts much longer than that; it is found at most steer_window_s later.

STANDING STILL: vx = 0 -> r_kin = 0 -> any |r| > r_thr for t_spin is a spin. A car spinning in place after a hit is
    one; a car picked up and turned by hand is one too (the supervisor may ignore SPIN in STANDBY).
TIME: message stamps (s, the sensor clock). A gap > max_gap_s between two messages restarts the t_spin timer (no
    decision across a silence); a stamp going back (simulator restart, a bag in a loop) clears everything.
    skip(t) = "no decision for this message" (the node calls it while the gyro is not trusted (IMU dropout) and while
    there is no steering for the message's time, see SteerHistory).

THE STEERING AT THE STATE'S TIME (SteerHistory, 2026-12-15, job 400: 30 false SPINs in 464 recorded runs, all in
wheel-fault runs)
    Each yaw rate is compared with the steering that was valid at ITS OWN stamp: the newest /vehicle/measured sample
    whose stamp is <= the state's stamp -- not simply the newest steering received. And if that sample is older than
    max_age_s (0.1 s), there is no steering for that moment and no decision is made:
      - wheel-data dropout (F11, 15 runs): the newest steering stayed frozen at ~0 while the car drove a corner at
        ~2 rad/s -> "rotating without steering" = a false SPIN in every such run. Now: no decision after 0.1 s.
      - a lagging estimator (CPU-lag fault F07): the states arrive up to ~0.3 s late, so the newest steering belongs
        to a LATER moment than the yaw rate it is compared with (excess up to 1.17 rad/s in the replay). The stamp
        lookup pairs the right moments again. (state_pipeline's input order already holds a wheel message back until
        the IMU has reached its stamp; the lookup makes the check right in any order, and makes the bag replay exact.)
"""
import math
from collections import deque


class SteerHistory:
    """Steering samples by their own stamps; at(t) = the steering valid at time t."""

    def __init__(self, keep_s=2.0):
        if not keep_s > 0.0:
            raise ValueError('SteerHistory needs keep_s > 0')
        self.keep = float(keep_s)
        self.t, self.d = deque(), deque()

    def add(self, t, delta):
        """A steering sample with its stamp t (s). Samples normally come in stamp order; one stamped more than 1 s
        before the newest = the clock went back -> start again."""
        t, delta = float(t), float(delta)
        if not (math.isfinite(t) and math.isfinite(delta)):
            return
        if self.t and t < self.t[-1] - 1.0:
            self.t.clear()
            self.d.clear()
        if self.t and t < self.t[-1]:                  # slightly out of order: keep the stamps sorted
            i = len(self.t)
            while i > 0 and self.t[i - 1] > t:
                i -= 1
            self.t.insert(i, t)
            self.d.insert(i, delta)
        else:
            self.t.append(t)
            self.d.append(delta)
        while len(self.t) > 1 and self.t[0] < self.t[-1] - self.keep:
            self.t.popleft()
            self.d.popleft()

    def at(self, t):
        """(stamp, delta) of the newest sample with stamp <= t, or None (no sample that old yet)."""
        for i in range(len(self.t) - 1, -1, -1):
            if self.t[i] <= t + 1e-9:
                return self.t[i], self.d[i]
        return None

    def steer_for(self, t, max_age_s):
        """The steering valid at t, or None if the newest sample at or before t is older than max_age_s."""
        s = self.at(t)
        if s is None or t - s[0] > max_age_s + 1e-9:
            return None
        return s[1]


class SpinCheck:
    def __init__(self, wheelbase_m, r_thr=1.0, t_spin=0.1, steer_window_s=0.3, max_gap_s=0.05):
        vals = (wheelbase_m, r_thr, t_spin, steer_window_s, max_gap_s)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
            raise ValueError(f'SpinCheck needs finite numbers, got {vals}')
        if not wheelbase_m > 0.0 or not r_thr > 0.0 or not max_gap_s > 0.0:
            raise ValueError('SpinCheck needs wheelbase_m > 0, r_thr > 0 and max_gap_s > 0')
        if t_spin < 0.0 or steer_window_s < 0.0:
            raise ValueError('SpinCheck needs t_spin >= 0 and steer_window_s >= 0')
        self.L, self.r_thr, self.t_spin = float(wheelbase_m), float(r_thr), float(t_spin)
        self.window, self.max_gap = float(steer_window_s), float(max_gap_s)
        self.hist = deque()        # (stamp, r_kin) of the last steer_window_s, oldest first
        self.t_prev = None         # stamp of the previous message
        self.t_over = None         # stamp where the current stretch of excess > r_thr began
        self.spinning = False
        self.episodes = 0          # spins so far (each start counted once)
        self.skipped = 0           # messages without a decision (skip(), or bad input)
        self.r_kin = 0.0           # of the newest message (for logs)
        self.lo = self.hi = 0.0    # band of the newest message
        self.excess = 0.0          # excess of the newest message (rad/s)

    def update(self, t, r, vx, delta):
        """One message: stamp t (s), yaw rate r (rad/s), forward speed vx (m/s), front-wheel angle delta (rad).
        Returns True while the car spins (excess > r_thr without a break for >= t_spin)."""
        t = float(t)
        self._time(t)
        if not all(math.isfinite(v) for v in (r, vx, delta)) or abs(delta) >= 1.5:   # no decision on bad input
            return self._no_decision()
        self.r_kin = vx * math.tan(delta) / self.L
        self.hist.append((t, self.r_kin))
        while self.hist[0][0] < t - self.window - 1e-9:
            self.hist.popleft()
        self.lo = min(0.0, min(k for _, k in self.hist))
        self.hi = max(0.0, max(k for _, k in self.hist))
        self.excess = max(r - self.hi, self.lo - r, 0.0)
        if self.excess > self.r_thr:
            if self.t_over is None:
                self.t_over = t
            if not self.spinning and t - self.t_over >= self.t_spin - 1e-9:
                self.spinning = True
                self.episodes += 1
        else:
            self.t_over = None
            self.spinning = False
        return self.spinning

    def skip(self, t):
        """No decision for the message at t (e.g. the gyro is not trusted): the t_spin timer restarts."""
        self._time(float(t))
        return self._no_decision()

    def _time(self, t):
        if self.t_prev is not None:
            if t < self.t_prev - 1e-9:                 # the clock went back
                self.reset()
            elif t - self.t_prev > self.max_gap:       # a silence: restart the timer (history pruned by time)
                self.t_over = None
                self.spinning = False
        self.t_prev = t

    def _no_decision(self):
        self.skipped += 1
        self.t_over = None
        self.spinning = False
        self.excess = 0.0
        return False

    def reset(self):
        self.hist.clear()
        self.t_prev = self.t_over = None
        self.spinning = False
        self.excess = 0.0
