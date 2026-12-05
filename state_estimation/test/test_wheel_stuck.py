#!/usr/bin/env python3
"""Tests for wheel_stuck.py (F12 "wheel stuck at 0 while driving", 2026-11-08). No ROS.
Run: python3 test_wheel_stuck.py

The streams are 50 Hz wheel samples (the simulator's rate) with noise like fake_vehicle_sensors (sigma 0.02 m/s);
v_imu is the IMU (observer) speed = the true speed + a small error, as the slip check gives it.
"""
import random
import sys

try:
    from state_estimation.wheel_stuck import StuckWheel
except ImportError:                                    # run from the staging folder
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    from wheel_stuck import StuckWheel

RESULTS = []
DT = 0.02


def check(name, cond, info=''):
    RESULTS.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f'   [{info}]' if info else ''))


def raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


def run(sw, profile, n, stuck_from=None, stuck_to=None, noise=0.02, imu_err=0.1, seed=1):
    """feed n samples of profile(t); the wheel reads EXACTLY 0 in [stuck_from, stuck_to) (as the fixed
    fake_vehicle_sensors does). -> list of (t, true v, wheel v, dropped)"""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        t = i * DT
        v = profile(t)
        stuck = stuck_from is not None and stuck_from <= t < (stuck_to if stuck_to is not None else 1e9)
        w = 0.0 if stuck else (v + rnd.gauss(0.0, noise) if v != 0.0 else 0.0)
        out.append((t, v, w, sw.check(t, w, v + imu_err)))
    return out


def racing(t):
    """6 m/s, brake at 8 m/s^2 to 2, accelerate at 4 m/s^2 back, period 3 s"""
    p = t % 3.0
    if p < 1.0:
        return 6.0
    if p < 1.5:
        return 6.0 - 8.0 * (p - 1.0)
    if p < 2.0:
        return 2.0
    return min(6.0, 2.0 + 4.0 * (p - 2.0))


def stop_and_go(t):
    """4 m/s, brake hard (10 m/s^2 = more than this car can do) to 0, parked 2 s, launch at 4 m/s^2"""
    if t < 1.0:
        return 4.0
    if t < 1.4:
        return max(0.0, 4.0 - 10.0 * (t - 1.0))
    if t < 3.4:
        return 0.0
    return min(4.0, 4.0 * (t - 3.4))


def main():
    # 1. normal racing (10 s), noise: never stuck
    sw = StuckWheel()
    r = run(sw, racing, 500)
    check('racing 10 s (6 <-> 2 m/s, braking 8 m/s^2): nothing dropped', sw.dropped_total == 0 and not sw.events,
          f'dropped {sw.dropped_total}')

    # 2. a REAL stop (even harder braking than the car can do), parked, launch: never stuck, ZUPT stays possible
    sw = StuckWheel()
    r = run(sw, stop_and_go, 300, imu_err=0.05)
    check('real stop at 10 m/s^2 + 2 s parked + launch: nothing dropped (the wheel slows THROUGH v_min)',
          sw.dropped_total == 0, f'dropped {sw.dropped_total}')
    sw = StuckWheel()
    r = run(sw, stop_and_go, 300, imu_err=0.3)
    check('... also when the IMU speed reads 0.3 m/s high while parked', sw.dropped_total == 0,
          f'dropped {sw.dropped_total}')

    # 3. stuck at 6 m/s for 1 s, then back
    sw = StuckWheel()
    r = run(sw, lambda t: 6.0, 150, stuck_from=1.0, stuck_to=2.0)
    first = next(i for i, x in enumerate(r) if x[0] >= 1.0)
    in_fault = [x for x in r if 1.0 <= x[0] < 2.0]
    check('stuck at 6 m/s: the FIRST zero is dropped (nothing reaches the EKF)', r[first][3])
    check('stuck: every zero during the fault is dropped', all(x[3] for x in in_fault), f'{len(in_fault)} samples')
    ev = sw.pop_events()
    check("events: 'stuck' at ON with the last good speed, then 'back'",
          len(ev) == 2 and ev[0][0] == 'stuck' and abs(ev[0][1] - 1.0) < 1e-9 and abs(ev[0][2] - 6.0) < 0.1
          and ev[1][0] == 'back', str([(e[0], round(e[1], 2)) for e in ev]))
    back = [x for x in r if x[0] >= 2.0 - 1e-9]
    check('back: the first 2 good samples are dropped, the 3rd (t = OFF + 40 ms) is delivered',
          back[0][3] and back[1][3] and not back[2][3] and not any(x[3] for x in back[2:]),
          f'back event at {ev[1][1]:.2f} s, stuck for {ev[1][2]:.2f} s, {ev[1][3]} dropped')
    check('pop_events empties the list', sw.pop_events() == [])
    check('counters: dropped = fault samples + 2', sw.dropped_total == len(in_fault) + 2,
          f'{sw.dropped_total} vs {len(in_fault)} + 2')

    # 4. stays stuck while the car REALLY stops (a dead sensor must not produce "parked")
    sw = StuckWheel()
    r = run(sw, stop_and_go, 300, stuck_from=0.5)
    check('stuck at 4 m/s, then the car really stops and launches: stays stuck (all dropped, no wrong ZUPT)',
          sw.stuck and all(x[3] for x in r if x[0] >= 0.5))

    # 5. a single spike while stuck does not end it; nor does an implausible sequence
    sw = StuckWheel()
    sw.check(0.0, 6.0, 6.0)
    seq = [0.0, 0.0, 3.0, 0.0, 0.0, 3.0, 3.1, 0.0]
    d = [sw.check(DT * (i + 1), v, 6.0) for i, v in enumerate(seq)]
    check('single good-looking readings between zeros do not end it', all(d) and sw.stuck)
    sw = StuckWheel()
    sw.check(0.0, 6.0, 6.0)
    seq = [0.0] + [6.0, 1.0] * 10
    d = [sw.check(DT * (i + 1), v, 6.0) for i, v in enumerate(seq)]
    check('jumping readings (6, 1, 6, 1 ... = a broken signal, |dv| > a_max dt + tol) never end it', all(d) and sw.stuck)

    # 6. dead from the start: no good wheel sample yet, the IMU speed says the car moves
    sw = StuckWheel()
    d = [sw.check(DT * i, 0.0, 3.0) for i in range(20)]
    check('dead encoder from the start (only the IMU says 3 m/s): stuck on the first sample', all(d) and sw.stuck)
    sw = StuckWheel()
    d = [sw.check(DT * i, 0.0, None) for i in range(20)]
    check('no IMU speed (observer not synced) and no good sample: never stuck (no evidence)', not any(d))

    # 7. reverse driving
    sw = StuckWheel()
    r = run(sw, lambda t: -1.5, 100, stuck_from=1.0, imu_err=0.0)
    check('reversing at -1.5 m/s, then stuck: detected (|v| is used)', sw.stuck and r[50][3] and not r[49][3])

    # 8. the documented limit: stuck at a crawl (below v_min) is NOT caught here (the 1-s wheel-lost rule cannot
    #    fire either: the samples look like a real stop -> the old behaviour, small at that speed)
    sw = StuckWheel()
    run(sw, lambda t: 0.3, 100, stuck_from=1.0, imu_err=0.0)
    check('LIMIT: stuck at 0.3 m/s (< v_min 0.5) is not detected', not sw.stuck)

    # 9. parameters
    check('bad parameters raise', raises(lambda: StuckWheel(v_zero=0.6, v_min=0.5)) and raises(lambda: StuckWheel(k_back=0))
          and raises(lambda: StuckWheel(a_max=0.0)) and raises(lambda: StuckWheel(dv_tol=-1.0)))
    sw = StuckWheel(k_back=1)
    sw.check(0.0, 6.0, 6.0)
    sw.check(0.02, 0.0, 6.0)
    check('k_back 1: the first good sample is delivered', sw.check(0.04, 6.0, 6.0) is False and not sw.stuck)

    crash_tests()
    bounce_tests()
    print(f'\n{sum(RESULTS)} of {len(RESULTS)} passed')
    return 0 if all(RESULTS) else 1


# ---------------------------------------------------------------- CRASH (2026-12-04, option B)
def feed(sw, T, wheel, imu=None, vimu=None, imu_delay=0.0):
    """10 ms steps: first the IMU (100 Hz; its sample for time ti is handed over at ti + imu_delay), then the wheel
    (50 Hz) -- the order state_pipeline uses. wheel(t) -> reading; imu(t) -> forward acceleration; vimu(t) -> IMU
    (observer) speed. -> [(t, wheel, dropped)]"""
    out, pending = [], []
    for i in range(int(round(T / 0.01)) + 1):
        t = round(i * 0.01, 6)
        if imu is not None:
            pending.append((t, imu(t)))
            while pending and pending[0][0] + imu_delay <= t + 1e-9:
                ti, a = pending.pop(0)
                sw.imu(ti, a)
        if i % 2 == 0:
            w = wheel(t)
            out.append((t, w, sw.check(t, w, vimu(t) if vimu else None)))
    return out


def noise(seed, sd):
    rnd = random.Random(seed)
    return lambda: rnd.gauss(0.0, sd)


def sim_hit(t_hit, v0, sd=0.05, seed=3):
    """forward acceleration of the simulator's crash: v0 -> 0 in one 10 ms step, through fake_imu's smoothing
    (0.2 per sample) -> -24, -19, -15, -12 ... m/s^2 at 1.2 m/s; the integral is the whole v0"""
    n_ = noise(seed, sd)

    def a(t):
        if t < t_hit - 1e-9:
            return n_()
        return -(v0 / 0.01) * 0.2 * 0.8 ** int(round((t - t_hit) / 0.01)) + n_()
    return a


def pulse(samples, sd=0.05, seed=4):
    """forward acceleration: {t: value} at given IMU times, noise elsewhere"""
    n_ = noise(seed, sd)
    return lambda t: samples.get(round(t, 2), 0.0) + n_()


def step_wheel(v0, t_zero, after=0.0, sd=0.02, seed=5):
    """wheel reading: v0 + noise before t_zero, `after` (exactly) from t_zero"""
    n_ = noise(seed, sd)
    return lambda t: (v0 + n_()) if t < t_zero - 1e-9 else after


def crash_tests():
    kinds = lambda sw: [e[0] for e in sw.pop_events()]   # noqa: E731
    CR0 = ('crash', 0.0, 0.0, 0.0, 0.0, 99)
    crash_ev = lambda ev: next((e for e in ev if e[0] == 'crash'), CR0)   # noqa: E731  (CR0: no crash event)

    # 10. the simulator's crash (job 371: 1.2 m/s, encoder exactly 0 at once): recognised, the zeros are delivered
    sw = StuckWheel()
    vimu = lambda t: 1.2 if t < 1.0 else 1.2 * 0.8 ** (int(round((t - 1.0) / 0.01)) + 1)   # noqa: E731
    r = feed(sw, 4.0, step_wheel(1.2, 1.0), sim_hit(1.0, 1.2), vimu)
    ev = sw.events[:]
    k = kinds(sw)
    after = [x for x in r if x[0] >= 1.03]
    c = crash_ev(ev)
    check('crash (simulator, 1.2 m/s, wheel exactly 0): stuck at the first zero, released as a CRASH 20 ms later',
          k == ['stuck', 'crash'] and c[5] == 1, f'events {k}, zeros dropped before the release {c[5]}')
    check('... the crash event: speed before ~1.2 m/s, peak >= 15 m/s^2, >= 0.36 m/s lost',
          abs(c[2] - 1.2) < 0.1 and c[3] >= 15.0 and c[4] >= 0.36,
          f'v_before {c[2]:.2f}, peak {c[3]:.1f}, lost {c[4]:.2f}')
    check('... every zero after the release is delivered (the car stands at the wall: ZUPTs, no LOST)',
          not any(x[2] for x in after) and sw.dropped_total == 1 and sw.crashed,
          f'dropped in total {sw.dropped_total}')

    # 11. a REAL hard hit with the MPU-6050 at +-4 g: 3 m/s, clipped at 39 m/s^2 for 20 ms (only 0.78 m/s of 3 seen),
    #     the IMU speed keeps 2.2 m/s -> still a crash, at the first zero
    sw = StuckWheel()
    imu = pulse({0.99: -39.2, 1.0: -39.2, 1.01: 6.0, 1.02: -4.0, 1.03: 2.0})
    r = feed(sw, 2.0, step_wheel(3.0, 1.0), imu, lambda t: 3.0 if t < 0.99 else 2.22)
    ev = sw.events[:]
    c = crash_ev(ev)
    check('real hard hit, clipped at 4 g (3 m/s, IMU speed stays 2.2 m/s): CRASH at the first zero, nothing dropped',
          kinds(sw) == ['crash'] and sw.dropped_total == 0, f'lost {c[4]:.2f} m/s (needs 0.5), peak {c[3]:.1f}')

    # 12. dead encoders must stay STUCK (no hit felt)
    sw = StuckWheel()
    feed(sw, 2.0, step_wheel(6.0, 1.0), pulse({}, sd=0.3), lambda t: 6.0)
    check('dead encoder at 6 m/s (IMU quiet): STUCK, no crash', kinds(sw) == ['stuck'] and sw.stuck)
    sw = StuckWheel()
    brake = lambda t: 6.0 - 9.5 * max(0.0, t - 0.5)   # noqa: E731
    n_b = noise(6, 0.5)
    feed(sw, 1.2, lambda t: brake(t) if t < 0.8 else 0.0, lambda t: (-9.5 if t >= 0.5 else 0.0) + n_b(), brake)
    check('dead encoder while braking at 9.5 m/s^2 (the car\'s limit): STUCK, no crash', kinds(sw) == ['stuck'])
    sw = StuckWheel()
    feed(sw, 2.0, step_wheel(4.0, 1.0), pulse({1.0: -30.0}), lambda t: 4.0)
    check('dead encoder + ONE vibration spike of 3 g at the same moment: STUCK (needs 2 hard samples)',
          kinds(sw) == ['stuck'])
    sw = StuckWheel()
    feed(sw, 1.15, step_wheel(4.0, 1.0), pulse({0.98: -25.0, 0.99: 25.0, 1.0: -25.0, 1.01: 25.0}), lambda t: 4.0)
    ok, peak, lost = sw.crash_evidence(1.0, 4.0)                 # evaluated right after the window (history 0.5 s)
    check('dead encoder during bump ringing (+-25 m/s^2): STUCK -- 2 hard samples, but no net speed lost',
          kinds(sw) == ['stuck'] and not ok and peak >= 15.0 and abs(lost) < 0.2, f'peak {peak:.1f}, net {lost:+.2f} m/s')

    # 12b. what the car already does must not count: braking at 9.5 m/s^2 (its limit) + vibration +-8 m/s^2 -> raw
    #      peaks 17.5 m/s^2 (> 1.5 g) and ~1.9 m/s lost in the window, but nothing stands out from the braking
    sw = StuckWheel()
    vib = lambda t: 8.0 if int(round(t * 100)) % 2 else -8.0                       # noqa: E731
    feed(sw, 0.95, lambda t: brake(t) if t < 0.8 else 0.0, lambda t: (-9.5 if t >= 0.5 else 0.0) + vib(t), brake)
    ok, peak, lost = sw.crash_evidence(0.8, brake(0.78))
    check('dead encoder while braking at 9.5 m/s^2 + vibration +-8 (raw peaks 17.5): STUCK -- relative to the braking',
          kinds(sw) == ['stuck'] and not ok and peak < 15.0, f'excess peak {peak:.1f}, excess lost {lost:+.2f} m/s')
    # 12c. a crash WHILE braking (braking at 6 m/s^2, then the car stops dead at 3 m/s): still a crash
    sw = StuckWheel()
    v_b = lambda t: 6.0 - 6.0 * max(0.0, t - 0.5)                                 # noqa: E731
    hit = sim_hit(1.0, v_b(1.0))
    feed(sw, 2.0, lambda t: v_b(t) if t < 1.0 else 0.0,
         lambda t: (-6.0 if 0.5 <= t < 1.0 else 0.0) + (hit(t) if t >= 1.0 else 0.0), lambda t: v_b(min(t, 1.0)))
    check('crash while braking (6 m/s^2, stops dead at 3 m/s): CRASH', kinds(sw)[-1:] == ['crash'] and sw.crashed)
    # 12d. a soft hit: 8 m/s^2 above cruise for 80 ms with ONE 25 m/s^2 spike -> not hard enough: STUCK (the known limit)
    sw = StuckWheel()
    soft = {0.96: -8.0, 0.97: -8.0, 0.98: -8.0, 0.99: -25.0, 1.0: -8.0, 1.01: -8.0, 1.02: -8.0, 1.03: -8.0}
    feed(sw, 1.15, step_wheel(3.0, 1.0), pulse(soft), lambda t: 3.0)
    ok, peak, lost = sw.crash_evidence(1.0, 3.0)
    check('soft hit (8 m/s^2 for 80 ms, one 25 m/s^2 spike, 0.8 m/s lost): STUCK -- one hard sample is not a crash',
          kinds(sw) == ['stuck'] and not ok and lost >= 0.5, f'lost {lost:.2f} m/s, peak {peak:.1f}')

    # 13. reversing: a crash pushes a_fwd POSITIVE; the same pulse the other way is not a crash
    sw = StuckWheel()
    feed(sw, 2.0, step_wheel(-1.5, 1.0), pulse({0.99: 30.0, 1.0: 30.0, 1.01: 30.0}), lambda t: -1.5)
    ev = sw.events[:]
    k = kinds(sw)
    c = crash_ev(ev)
    check('crash while reversing at -1.5 m/s (a_fwd +30): CRASH (at the first zero or one sample later)',
          k in (['crash'], ['stuck', 'crash']) and sw.crashed and c[2] < 0.0 and c[5] <= 1,
          f'events {k}, v_before {c[2]:+.2f}, lost {c[4]:.2f} m/s')
    sw = StuckWheel()
    feed(sw, 2.0, step_wheel(-1.5, 1.0), pulse({0.99: -30.0, 1.0: -30.0, 1.01: -30.0}), lambda t: -1.5)
    check('reversing, pulse in the driving direction (a_fwd -30): not a crash -> STUCK', kinds(sw) == ['stuck'])

    # 14. the IMU shows the hit late
    sw = StuckWheel()
    r = feed(sw, 2.0, step_wheel(1.2, 1.0), sim_hit(1.0, 1.2), lambda t: 1.2, imu_delay=0.04)
    ev = sw.events[:]
    c = crash_ev(ev)
    check('IMU evidence 40 ms late: the first zeros are dropped, then released as a CRASH within the window',
          kinds(sw) == ['stuck', 'crash'] and 1 <= c[5] <= 4 and sw.crashed, f'dropped before the release {c[5]}')
    sw = StuckWheel()
    feed(sw, 2.0, step_wheel(1.2, 1.0), sim_hit(1.0, 1.2), lambda t: 1.2, imu_delay=0.2)
    check('IMU evidence 0.2 s late (outside +-0.1 s): no crash, stays STUCK', kinds(sw) == ['stuck'] and sw.stuck)

    # 15. after a crash: stands at the wall (even with an IMU speed that kept a residual), then the normal checks return
    sw = StuckWheel()
    def wheel_j(t):
        if t < 1.0:
            return 1.2
        if t < 4.0:
            return 0.0
        if t < 5.0:
            return -0.3                                # recovery reverse
        if t < 6.0:
            return 2.0
        return 0.0                                     # then the encoder dies while driving (no hit)
    r = feed(sw, 7.0, wheel_j, sim_hit(1.0, 1.2), lambda t: 0.6 if 1.0 <= t < 4.0 else (2.0 if t >= 5.0 else 0.3))
    pin = [x for x in r if 1.03 <= x[0] < 4.0]
    k = kinds(sw)
    check('after the crash: every zero at the wall delivered for 3 s, even with the IMU speed stuck at 0.6 m/s',
          not any(x[2] for x in pin) and k[:2] == ['stuck', 'crash'], f'events {k}')
    check('... the recovery reverse ends the crash state; a later dead encoder (no hit) is STUCK again',
          k == ['stuck', 'crash', 'stuck'] and sw.stuck and not sw.crashed and sw.crashes == 1, f'events {k}')

    # 16. crash=False = the F12 behaviour exactly
    sw = StuckWheel(crash=False)
    feed(sw, 2.0, step_wheel(1.2, 1.0), sim_hit(1.0, 1.2), lambda t: 1.2)
    check('crash=False: the simulator crash stays STUCK (old behaviour)', kinds(sw) == ['stuck'] and sw.stuck)

    # 17. parameters
    check('bad crash parameters raise', raises(lambda: StuckWheel(crash_a=0.0)) and raises(lambda: StuckWheel(crash_n=0))
          and raises(lambda: StuckWheel(crash_window=0.0)) and raises(lambda: StuckWheel(crash_dv_frac=1.5))
          and raises(lambda: StuckWheel(crash_dv_max=0.0)))


# ---------------------------------------------------------------- BOUNCE (2026-12-05)
def drop_wheel(v0, t_drop, after, sd=0.02, seed=5):
    """wheel reading: v0 + noise before t_drop, after(t - t_drop) (exact) from t_drop"""
    n_ = noise(seed, sd)
    return lambda t: (v0 + n_()) if t < t_drop - 1e-9 else after(t - t_drop)


def rebound(v_b, settle):
    """the bounce: v_b at the drop, linearly to exactly 0 after `settle` s (the car rolls back and stops)"""
    return lambda s: v_b * max(0.0, 1.0 - s / settle)


CLIPPED = {0.99: -39.2, 1.0: -39.2, 1.01: 6.0, 1.02: -4.0, 1.03: 2.0}   # a 3 m/s hit, MPU-6050 at +-4 g (test 11)


def bounce_tests():
    kinds = lambda sw: [e[0] for e in sw.pop_events()]   # noqa: E731
    CR0 = ('crash', 0.0, 0.0, 0.0, 0.0, 99, 0.0)
    crash_ev = lambda ev: next((e for e in ev if e[0] == 'crash'), CR0)   # noqa: E731  (CR0: no crash event)

    # 18. the simulator's crash1 (jobs 370/384): fake wheel v3 reads +0.18 right after the stop, then creeps down -- the
    #     0-test never runs; the drop (1.2 -> 0.18 in 20 ms) + the smoothed pulse = a crash, nothing dropped
    sw = StuckWheel()
    whl = drop_wheel(1.2, 1.0, lambda s: max(0.03, 0.18 - 0.75 * s))
    feed(sw, 2.0, whl, sim_hit(1.0, 1.2), lambda t: 1.2 if t < 1.0 else 0.1)
    ev = sw.events[:]
    c = crash_ev(ev)
    check('bounce (simulator crash1: 1.2 -> +0.18 m/s): CRASH, nothing dropped',
          kinds(sw) == ['crash'] and sw.dropped_total == 0 and sw.crashes == 1 and sw.drops == 1,
          f'events {[e[0] for e in ev]}, dropped {sw.dropped_total}, drops seen {sw.drops}')
    check('... the event: drop at 1.00 s from ~1.2 to +0.18 m/s, confirmed at once or one sample later (pulse smoothed)',
          abs(c[1] - 1.0) < 1e-9 and abs(c[2] - 1.2) < 0.1 and abs(c[6] - 0.18) < 1e-6 and c[5] == 0
          and 1.0 - 1e-9 <= sw.t_crash <= 1.02 + 1e-9,
          f'v_before {c[2]:.2f}, v_drop {c[6]:+.2f}, confirmed {sw.t_crash:.2f} s')
    check('... not "crashed" (the wheel never read ~0, so no zero gets trusted on that basis)', not sw.crashed)

    # 19. the real car: a 3 m/s hit, accelerometer clipped at 4 g, the car bounces back at -0.4 m/s and stops after
    #     0.3 s; the IMU speed follows the wheel (the pipeline's hold) -> one CRASH, the rest at the wall is delivered
    sw = StuckWheel()
    whl = drop_wheel(3.0, 1.0, rebound(-0.4, 0.3))
    r = feed(sw, 2.5, whl, pulse(CLIPPED), lambda t: 3.0 if t < 0.99 else whl(t))
    ev = sw.events[:]
    c = crash_ev(ev)
    check('bounce, real hit clipped at 4 g (3 -> -0.4 m/s, rests after 0.3 s): ONE crash at the drop, nothing dropped',
          kinds(sw) == ['crash'] and sw.dropped_total == 0 and abs(sw.t_crash - 1.0) < 1e-9,
          f'events {[e[0] for e in ev]}, v_drop {c[6]:+.2f}, lost {c[4]:.2f} m/s')
    check('... every sample delivered, also the zeros at rest', not any(x[2] for x in r))
    # the same WITHOUT the bounce test (the code of 4 Dec): the observer keeps 2.2 m/s (clipped, nothing holds it) ->
    # when the rebound ends at 0 the 0-test sees "IMU 2.2 m/s, wheel 0, no hit in the window" -> STUCK (LOST after 1 s)
    sw = StuckWheel(bounce=False)
    r = feed(sw, 2.5, whl, pulse(CLIPPED), lambda t: 3.0 if t < 0.99 else 2.22)
    check('BEFORE (bounce=False, IMU speed left at 2.2 m/s): the rest after the rebound becomes STUCK',
          kinds(sw) == ['stuck'] and sw.stuck and sw.crashes == 0)

    # 20. a GLANCING hit: 3 -> 1.5 m/s, the car rolls on. A crash (hold), but not "crashed": the F12 protection stays --
    #     the encoder dies 0.6 s later (no hit) -> STUCK
    sw = StuckWheel()
    n_ = noise(8, 0.02)
    whl = lambda t: (3.0 if t < 1.0 else (1.5 if t < 1.6 else 0.0)) + (n_() if t < 1.6 else 0.0)   # noqa: E731
    feed(sw, 2.5, whl, pulse({0.99: -39.2, 1.0: -39.2, 1.01: -10.0}), lambda t: 3.0 if t < 0.99 else 1.5)
    ev = sw.events[:]
    c = crash_ev(ev)
    check('glancing hit (3 -> 1.5 m/s, rolls on): CRASH (v_drop ~1.5), then a dead encoder is STUCK as before',
          kinds(sw) == ['crash', 'stuck'] and abs(c[6] - 1.5) < 0.1 and sw.stuck, f'events {[e[0] for e in ev]}')

    # 21. a two-step stop (the encoder's speed lags one sample): 3 -> 0.6 -> 0 -> ONE crash; the 0 20 ms later is the
    #     same crash (the car came to rest): delivered, 'crashed', no second test
    sw = StuckWheel()
    whl = drop_wheel(3.0, 1.0, lambda s: 0.6 if s < 0.01 else 0.0)
    r = feed(sw, 2.0, whl, pulse(CLIPPED), lambda t: 3.0 if t < 0.99 else 0.6)
    check('two-step stop (3 -> 0.6 -> 0): ONE crash event, the zeros delivered, crashed',
          kinds(sw) == ['crash'] and not any(x[2] for x in r) and sw.crashed and sw.crashes == 1)

    # 22. sharp drops WITHOUT a hit change nothing
    sw = StuckWheel()
    n_ = noise(9, 0.02)
    whl = lambda t: (0.8 if abs(t - 1.0) < 1e-6 else 3.0) + n_()   # noqa: E731  (one bad sample)
    r = feed(sw, 2.0, whl, pulse({}, sd=0.3), lambda t: 3.0)
    ev = sw.events[:]
    check("encoder glitch (3 -> 0.8 -> 3, IMU quiet): an IMU test, no crash, nothing dropped; ONE 'drop' event (log)",
          sw.drops == 1 and sw.crashes == 0 and [e[0] for e in ev] == ['drop'] and not any(x[2] for x in r)
          and abs(ev[0][1] - 1.0) < 1e-9 and abs(ev[0][2] - 3.0) < 0.1 and abs(ev[0][3] - 0.8) < 0.1 and ev[0][4] < 15.0,
          str([(e[0],) + tuple(round(x, 2) for x in e[1:]) for e in ev]))
    sw = StuckWheel()
    brake = lambda t: 6.0 - 9.5 * max(0.0, t - 0.5)   # noqa: E731
    n_b = noise(10, 0.5)
    whl = lambda t: brake(t) if t < 0.7 else 0.45 * brake(t)       # noqa: E731  (the wheel locks half while braking)
    feed(sw, 1.0, whl, lambda t: (-9.5 if t >= 0.5 else 0.0) + n_b(), brake)
    check('wheel half-locks while braking at 9.5 m/s^2 (4.1 -> 1.8 m/s): an IMU test, no crash (nothing above braking)',
          sw.drops == 1 and sw.crashes == 0 and [e[0] for e in sw.events] == ['drop'])
    sw = StuckWheel()
    whl = drop_wheel(4.0, 1.0, lambda s: 3.2)      # unloaded over a kerb, spins down on landing
    feed(sw, 1.3, whl, pulse({0.98: -25.0, 0.99: 25.0, 1.0: -25.0, 1.01: 25.0}), lambda t: 4.0)
    ev = sw.events[:]
    check('landing after a kerb (4 -> 3.2 m/s) with +-25 m/s^2 ringing: no crash (no net speed lost); the log shows why',
          sw.drops == 1 and sw.crashes == 0 and [e[0] for e in ev] == ['drop'] and ev[0][4] >= 15.0
          and abs(ev[0][5]) < 0.2, str([(e[0],) + tuple(round(x, 2) for x in e[1:]) for e in ev]))

    # 23. normal driving never even starts the bounce test
    sw = StuckWheel()
    run(sw, racing, 500)
    sw2 = StuckWheel()
    run(sw2, stop_and_go, 300, imu_err=0.05)
    check('racing (braking 8 m/s^2) and a stop at 10 m/s^2: no drop test started', sw.drops == 0 and sw2.drops == 0,
          f'drops {sw.drops} / {sw2.drops}')

    # 23b. what does NOT start the bounce test (each would start one if its part of the rule were missing)
    sw = StuckWheel()
    brk = lambda t: 6.0 - 9.5 * max(0.0, t - 0.5)   # noqa: E731
    gap = lambda t: 0.70 <= t < 0.90                 # noqa: E731  (no wheel message for 0.2 s)
    out = []
    for i in range(60):
        t = round(i * DT, 6)
        if not gap(t):
            out.append(sw.check(t, brk(t), brk(t)))
    check('a 0.2 s wheel dropout while braking at 9.5 m/s^2 (1.9 m/s less after it): no drop test -- fits the time',
          sw.drops == 0 and not any(out), f'drops {sw.drops}')
    sw = StuckWheel()
    feed(sw, 1.5, lambda t: 2.0 if t < 1.0 else 3.0, pulse({}), lambda t: 2.0)
    check('wheelspin (2 -> 3 m/s in one sample): no drop test -- a rise is not a drop', sw.drops == 0)
    sw = StuckWheel()
    feed(sw, 1.5, drop_wheel(-0.45, 1.0, lambda s: 0.15), pulse({0.99: 30.0, 1.0: 30.0}), lambda t: -0.45)
    check('a knock while reversing slowly (-0.45 -> +0.15, below v_min 0.5): no drop test (as the 0-test)',
          sw.drops == 0 and sw.crashes == 0)
    # a waiting test runs its whole window, also across a short STUCK in between (IMU 50 ms late: the 0 after the
    # drop finds no hit yet -> STUCK; the wheel is back 60 ms later; then the hit shows -> confirmed, late)
    sw = StuckWheel()
    seq = {0: 0.3, 1: 0.0, 2: 0.2, 3: 0.2, 4: 0.2}  # drop at 1.00, a 0 at 1.02, back with 0.2 from 1.04
    whl = lambda t: 3.0 if t < 1.0 - 1e-9 else seq.get(int(round((t - 1.0) / 0.02)), 0.2)   # noqa: E731
    feed(sw, 1.15, whl, pulse(CLIPPED), lambda t: 3.0, imu_delay=0.05)
    check('a waiting bounce test survives a short STUCK and confirms within its window: stuck, back, crash',
          kinds(sw) == ['stuck', 'back', 'crash'])

    # 24. the IMU shows the hit late
    sw = StuckWheel()
    whl = drop_wheel(1.2, 1.0, lambda s: max(0.03, 0.18 - 0.75 * s))
    feed(sw, 2.0, whl, sim_hit(1.0, 1.2), lambda t: 1.2 if t < 1.0 else 0.1, imu_delay=0.04)
    ev = sw.events[:]
    check('bounce, IMU 40 ms late: confirmed later within the window, ONE event, nothing dropped',
          kinds(sw) == ['crash'] and 1.04 - 1e-9 <= sw.t_crash <= 1.1 + 1e-9 and sw.dropped_total == 0,
          f'confirmed {sw.t_crash:.2f} s')
    sw = StuckWheel()
    feed(sw, 2.0, whl, sim_hit(1.0, 1.2), lambda t: 1.2 if t < 1.0 else 0.1, imu_delay=0.2)
    check('bounce, IMU 0.2 s late (outside +-0.1 s): no crash, the test expires, nothing dropped',
          sw.drops == 1 and sw.crashes == 0 and sw.drop is None and sw.dropped_total == 0
          and [e[0] for e in sw.events] == ['drop'])

    # 25. reversing: the hit pushes a_fwd POSITIVE, the car bounces forwards
    sw = StuckWheel()
    whl = drop_wheel(-1.5, 1.0, rebound(0.3, 0.2))
    feed(sw, 2.0, whl, pulse({0.99: 30.0, 1.0: 30.0, 1.01: 30.0}), lambda t: -1.5 if t < 0.99 else whl(t))
    ev = sw.events[:]
    c = crash_ev(ev)
    check('bounce while reversing (-1.5 -> +0.3 m/s, a_fwd +30): CRASH', kinds(sw) == ['crash'] and c[2] < 0 < c[6],
          f'v_before {c[2]:+.2f}, v_drop {c[6]:+.2f}')
    sw = StuckWheel()
    feed(sw, 2.0, whl, pulse({0.99: -30.0, 1.0: -30.0, 1.01: -30.0}), lambda t: -1.5 if t < 0.99 else whl(t))
    check('... the same drop with the pulse in the driving direction (a_fwd -30): no crash', sw.crashes == 0)

    # 26. one crash = one event, and a later crash is a new one
    sw = StuckWheel()
    steps = {0: 1.5, 1: 0.6, 2: 0.2}               # 3 -> 1.5 -> 0.6 -> 0.2 -> 0: every step "faster than braking"
    whl = lambda t: 3.0 if t < 1.0 else (steps.get(int(round((t - 1.0) / 0.02)), 0.0) if t < 2.0 else 3.0)   # noqa: E731
    second = {2.99: -39.2, 3.0: -39.2, 3.01: 6.0}
    imu = pulse({**CLIPPED, **second})
    feed(sw, 4.0, lambda t: whl(t) if t < 3.0 else 0.4, imu, lambda t: max(0.6, abs(whl(t))))
    k = kinds(sw)
    check('a crash in steps (3 -> 1.5 -> 0.6 -> 0.2 -> 0): ONE event; driving again, a second crash: a second event',
          k == ['crash', 'crash'] and sw.crashes == 2, f'events {k}, drops seen {sw.drops}')

    # 27. FULL THROTTLE: accelerating at 9.5 m/s^2 right up to a clipped hit (2 m/s -> -0.4, 20 ms). The 9 samples of
    #     acceleration in the window before the hit (-0.86 m/s) must not cancel the hit's speed loss
    sw = StuckWheel()
    acc = {round(0.90 + 0.01 * k, 2): 9.5 for k in range(10)}             # 0.90 ... 0.99: still at full throttle
    acc.update({1.0: -39.2, 1.01: -39.2, 1.02: -20.0, 1.03: 1.3, 1.04: 1.3})
    whl = drop_wheel(2.0, 1.02, rebound(-0.4, 0.3))
    feed(sw, 1.15, whl, pulse(acc), lambda t: 2.0 if t < 1.0 else whl(t))   # (stops right after the window: the
    ok, peak, lost = sw.crash_evidence(1.02, 2.0)                           # IMU history keeps only 0.5 s)
    check('crash right after full throttle (9.5 m/s^2 up to a clipped hit at 2 m/s): CRASH -- the acceleration before '
          'the hit does not count against it', kinds(sw) == ['crash'] and ok and lost >= 0.5, f'lost {lost:.2f} m/s')
    pre = [(ti, a) for ti, a in sw.acc if 0.92 <= ti < 1.0]
    raw = sum(0.5 * (-a - b) * 0.01 for (_, a), (_, b) in zip(pre, pre[1:]))
    check('... (the acceleration in the window before the hit alone would subtract ~0.7 m/s)', raw < -0.6,
          f'{raw:+.2f} m/s')

    # 28. switches
    sw = StuckWheel(bounce=False)
    whl = drop_wheel(1.2, 1.0, lambda s: max(0.03, 0.18 - 0.75 * s))
    feed(sw, 2.0, whl, sim_hit(1.0, 1.2), lambda t: 1.2 if t < 1.0 else 0.1)
    sw2 = StuckWheel(crash=False)
    feed(sw2, 2.0, whl, sim_hit(1.0, 1.2), lambda t: 1.2 if t < 1.0 else 0.1)
    check('bounce=False / crash=False: no bounce test at all (the 4 Dec / F12 behaviour)',
          not sw.events and sw.drops == 0 and not sw.bounce_on and not sw2.events and sw2.drops == 0 and not sw2.bounce_on)


if __name__ == '__main__':
    sys.exit(main())
