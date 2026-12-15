#!/usr/bin/env python3
"""Unit tests of spin_check.SpinCheck (no ROS). Run: python3 test_spin_check.py"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'state_estimation'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
try:
    from state_estimation.spin_check import SpinCheck, SteerHistory
except ImportError:                                 # staging layout: module next to test/
    from spin_check import SpinCheck, SteerHistory

RESULTS = []
DT = 0.005                                          # 200 Hz messages (the real car's IMU rate)
L_CAR = 0.257                                       # TT-02 wheelbase (m)


def check(name, cond, info=''):
    RESULTS.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f'  ({info})' if info else ''))


def feed(sc, t0, dur, fn, dt=DT):
    """Messages at t0, t0+dt, ... < t0+dur; fn(t) -> (r, vx, delta). Returns [(t, spinning)]."""
    out, n = [], 0
    while True:
        t = t0 + n * dt
        if t >= t0 + dur - 1e-9:
            return out
        out.append((t, sc.update(t, *fn(t))))
        n += 1


def first_on(res):
    return next((t for t, s in res if s), None)


def any_on(res):
    return any(s for _, s in res)


def kin(v, d, L=L_CAR):
    return v * math.tan(d) / L


def lag_run(sc, t0, dur, r_start, target, tau, v, delta_fn, dt=DT):
    """The car's yaw rate follows target(t) with a first-order lag tau (the steering leads the car)."""
    st = {'r': r_start}

    def fn(t):
        st['r'] += (target(t) - st['r']) * (1.0 - math.exp(-dt / tau))
        return st['r'], v, delta_fn(t)
    return feed(sc, t0, dur, fn, dt)


def main():
    # 1. parameters
    for bad in [dict(wheelbase_m=0.0), dict(wheelbase_m=0.257, r_thr=0.0), dict(wheelbase_m=0.257, t_spin=-0.1),
                dict(wheelbase_m=0.257, steer_window_s=-1.0), dict(wheelbase_m=float('nan')),
                dict(wheelbase_m=0.257, max_gap_s=0.0)]:
        try:
            SpinCheck(**bad)
            check(f'bad parameters rejected {bad}', False)
        except ValueError:
            check(f'bad parameters rejected {bad}', True)

    # 2. straight driving with gyro noise
    rnd = random.Random(1)
    sc = SpinCheck(L_CAR)
    res = feed(sc, 0.0, 5.0, lambda t: (rnd.gauss(0.0, 0.05), 2.0, rnd.gauss(0.0, 0.005)))
    check('straight, noisy gyro: never', not any_on(res) and sc.episodes == 0)

    # 3. steady corner exactly on the kinematic yaw rate
    sc = SpinCheck(L_CAR)
    res = feed(sc, 0.0, 3.0, lambda t: (kin(2.0, 0.3), 2.0, 0.3))
    check('steady corner r = r_kin: never, excess 0', not any_on(res) and sc.excess == 0.0, f'excess {sc.excess}')

    # 4. understeer: the car turns LESS than the steering asks -> never (two-sided rule would fire)
    sc = SpinCheck(L_CAR)
    res = feed(sc, 0.0, 3.0, lambda t: (2.5, 4.0, 0.3))
    two_sided = abs(2.5 - kin(4.0, 0.3)) > 1.0
    check('understeer 4 m/s, delta 0.3, r 2.5 (r_kin 4.81): never', not any_on(res) and sc.excess == 0.0,
          f'r_kin {sc.r_kin:.2f}, two-sided rule would fire: {two_sided}')
    check('understeer to the right as well (negative steering): never',
          not any_on(feed(SpinCheck(L_CAR), 0.0, 3.0, lambda t: (-2.5, 4.0, -0.3)))),

    # 5. oversteer in the steering direction: spin after exactly t_spin
    sc = SpinCheck(L_CAR)
    feed(sc, 0.0, 1.0, lambda t: (kin(2.0, 0.2), 2.0, 0.2))
    res = feed(sc, 1.0, 1.0, lambda t: (3.0, 2.0, 0.2))      # r_kin 1.58 -> excess 1.42
    t_on = first_on(res)
    check('oversteer (excess 1.42): spin', t_on is not None, f'first at {t_on}')
    check('oversteer: declared exactly t_spin after the excess began', t_on is not None and abs(t_on - 1.1) < 1e-6,
          f'{t_on}')
    check('oversteer: stays on while it lasts, one episode', all(s for t, s in res if t >= 1.1 - 1e-9)
          and sc.episodes == 1, f'episodes {sc.episodes}')
    res = feed(sc, 2.0, 0.5, lambda t: (kin(2.0, 0.2), 2.0, 0.2))
    check('oversteer: off at once when the yaw rate is explained again', not any_on(res))

    # 6. counter-steer: the car rotates AGAINST the steering
    sc = SpinCheck(L_CAR)
    feed(sc, 0.0, 0.5, lambda t: (0.0, 2.0, -0.3))
    res = feed(sc, 0.5, 0.5, lambda t: (2.0, 2.0, -0.3))      # band [r_kin -2.42, 0] -> excess 2.0
    check('counter-steer (r +2.0, steering explains -2.42..0): spin', any_on(res), f'excess {sc.excess:.2f}')
    sc = SpinCheck(L_CAR)
    feed(sc, 0.0, 0.5, lambda t: (0.0, 3.0, -0.35))
    res = feed(sc, 0.5, 0.5, lambda t: (3.0, 3.0, -0.35))     # the old magnitude rule: 3.0 < |r_kin| 4.26 + 1
    check('counter-steer at 3 m/s (the old |r| > |r_kin| + thr rule misses it): spin', any_on(res))

    # 7. standing still
    sc = SpinCheck(L_CAR)
    check('spin in place (v 0, r 3): spin', any_on(feed(sc, 0.0, 0.5, lambda t: (3.0, 0.0, 0.0))))
    sc = SpinCheck(L_CAR)
    check('turning slowly in place (v 0, r 0.9): never', not any_on(feed(sc, 0.0, 2.0, lambda t: (0.9, 0.0, 0.3))))

    # 8. threshold edges
    sc = SpinCheck(L_CAR)
    check('excess 0.99 rad/s for 2 s: never', not any_on(feed(sc, 0.0, 2.0, lambda t: (0.99, 0.0, 0.0))))
    sc = SpinCheck(L_CAR)
    check('excess 1.01 rad/s: spin', any_on(feed(sc, 0.0, 0.5, lambda t: (1.01, 0.0, 0.0))))

    # 9. duration edges (t_spin 0.1 s, 200 Hz)
    sc = SpinCheck(L_CAR)
    check('burst 0.095 s: never', not any_on(feed(sc, 0.0, 0.0951, lambda t: (4.0, 2.0, 0.0)))
          and not any_on(feed(sc, 0.0951, 1.0, lambda t: (0.0, 2.0, 0.0))))
    sc = SpinCheck(L_CAR)
    res = feed(sc, 0.0, 0.1026, lambda t: (4.0, 2.0, 0.0))  # stamps 0.000 ... 0.100
    check('burst 0.100 s (21 messages): spin in its last message', len(res) == 21 and res[-1][1]
          and sum(s for _, s in res) == 1, f'{len(res)} msgs')
    sc = SpinCheck(L_CAR)
    res = feed(sc, 0.0, 1.0, lambda t: (4.0 if int(t / 0.08) % 2 == 0 else 0.0, 2.0, 0.0))
    check('bursts of 0.08 s with breaks: never (each break restarts the timer)', not any_on(res))
    sc = SpinCheck(L_CAR, t_spin=0.0)
    check('t_spin 0: the first message with excess', feed(sc, 0.0, 0.01, lambda t: (4.0, 2.0, 0.0))[0][1])

    # 10. silence and clock
    sc = SpinCheck(L_CAR)
    res = feed(sc, 0.0, 0.08, lambda t: (4.0, 2.0, 0.0)) + feed(sc, 0.2, 0.3, lambda t: (4.0, 2.0, 0.0))
    t_on = first_on(res)
    check('gap 0.12 s inside the excess: timer restarts after it', t_on is not None and abs(t_on - 0.3) < 1e-6,
          f'first at {t_on}')
    check('messages 40 ms apart are not gaps (max_gap 0.05): spin still found',
          any_on(feed(SpinCheck(L_CAR), 0.0, 0.3, lambda t: (4.0, 2.0, 0.0), dt=0.04)))
    sc = SpinCheck(L_CAR)
    feed(sc, 100.0, 0.5, lambda t: (4.0, 2.0, 0.0))
    s_before = sc.spinning
    res = feed(sc, 5.0, 0.05, lambda t: (4.0, 2.0, 0.0))
    check('clock goes back: everything cleared, decided again from scratch', s_before and not any_on(res)
          and len(sc.hist) <= 11, f'hist {len(sc.hist)}')

    # 11. bad input, skip()
    sc = SpinCheck(L_CAR)
    res = feed(sc, 0.0, 0.08, lambda t: (4.0, 2.0, 0.0))
    sc.update(0.08, float('nan'), 2.0, 0.0)
    res = feed(sc, 0.085, 0.08, lambda t: (4.0, 2.0, 0.0))
    check('NaN yaw rate: no decision, timer restarts', not any_on(res))
    # a NaN steering / speed must not enter the 0.3 s history: once the history holds only NaN, min()/max() squeeze
    # the band to [0, 0] and a normal corner (r = r_kin = 1.58 rad/s) looks like a spin (a broken sensor that keeps
    # sending NaN). Bad input = no decision (blind for that time, but never a false stop).
    for bad in ((kin(2.0, 0.2), 2.0, float('nan')), (kin(2.0, 0.2), float('nan'), 0.2), (kin(2.0, 0.2), 2.0, 1.6)):
        sc = SpinCheck(L_CAR)
        feed(sc, 0.0, 0.5, lambda t: (kin(2.0, 0.2), 2.0, 0.2))
        res = feed(sc, 0.5, 0.6, lambda t, bad=bad: bad)              # 0.6 s of bad input
        res += feed(sc, 1.1, 0.6, lambda t: (kin(2.0, 0.2), 2.0, 0.2))
        check(f'corner, 0.6 s of bad input {bad[1:]}: no decision, no false SPIN', not any_on(res)
              and all(k == k for _, k in sc.hist), f'history entries {len(sc.hist)}')
    sc = SpinCheck(L_CAR)
    feed(sc, 0.0, 0.5, lambda t: (4.0, 2.0, 0.0))
    s_before = sc.spinning
    sc.skip(0.5)
    res = feed(sc, 0.505, 0.08, lambda t: (4.0, 2.0, 0.0))
    check('skip() (gyro not trusted): off, timer restarts', s_before and not sc.spinning and not any_on(res))

    # 12. reversing
    sc = SpinCheck(L_CAR)
    check('reversing on the kinematic yaw rate: never',
          not any_on(feed(sc, 0.0, 2.0, lambda t: (kin(-0.4, 0.3), -0.4, 0.3))), f'r_kin {kin(-0.4, 0.3):.2f}')
    sc = SpinCheck(L_CAR)
    check('reversing, rotating the other way at 1.5 rad/s: spin',
          any_on(feed(sc, 0.0, 0.5, lambda t: (1.5, -0.4, 0.3))))

    # 13. the steering leads the car: corner exit, yaw lag tau 0.15 s (sim car: L 0.33)
    #     r = 3.31 e^(-t/0.15) stays > 1 rad/s for 0.18 s > t_spin after the steering is already straight
    for window, expect in ((0.3, False), (0.0, True)):
        sc = SpinCheck(0.33, steer_window_s=window)
        feed(sc, 0.0, 1.0, lambda t: (kin(3.0, 0.35, 0.33), 3.0, 0.35))
        res = lag_run(sc, 1.0, 1.0, kin(3.0, 0.35, 0.33), lambda t: 0.0, 0.15, 3.0, lambda t: 0.0)
        check(f'corner exit (r 3.31 -> 0, lag 0.15 s), window {window} s: '
              + ('never' if not expect else 'spin -- why the window is needed'), any_on(res) == expect)
    # S-bend: r crosses 0 on its way from +3.31 to -3.31, so it is "too positive" only ~0.06 s (< t_spin);
    # with a slow car (lag 0.3 s) that becomes 0.13 s -> the window matters there too
    for tau, window, expect in ((0.15, 0.3, False), (0.3, 0.3, False), (0.3, 0.0, True)):
        sc = SpinCheck(0.33, steer_window_s=window)
        feed(sc, 0.0, 1.0, lambda t: (kin(3.0, 0.35, 0.33), 3.0, 0.35))
        res = lag_run(sc, 1.0, 1.0, kin(3.0, 0.35, 0.33), lambda t: kin(3.0, -0.35, 0.33), tau, 3.0,
                      lambda t: -0.35)
        check(f'S-bend (+0.35 -> -0.35 rad, lag {tau} s), window {window} s: '
              + ('never' if not expect else 'spin -- why the window is needed'), any_on(res) == expect)

    # 14. two separate spins -> two episodes; the window does not delay a spin that starts on steady steering
    sc = SpinCheck(L_CAR)
    feed(sc, 0.0, 1.0, lambda t: (kin(2.0, 0.2), 2.0, 0.2))
    a = first_on(feed(sc, 1.0, 0.5, lambda t: (3.5, 2.0, 0.2)))
    feed(sc, 1.5, 1.0, lambda t: (kin(2.0, 0.2), 2.0, 0.2))
    b = first_on(feed(sc, 2.5, 0.5, lambda t: (3.5, 2.0, 0.2)))
    check('two spins: two episodes, each found t_spin after it began', sc.episodes == 2 and a is not None
          and b is not None and abs(a - 1.1) < 1e-6 and abs(b - 2.6) < 1e-6, f'{sc.episodes}, {a}, {b}')

    # 15. random clean driving: steering steps, speed changes, grip limit (understeer), yaw lag up to 0.2 s,
    #     gyro noise -> NO spin; then the same drive with a real spin injected -> found every time
    rnd = random.Random(7)
    false_runs, missed, delays = 0, 0, []
    for run in range(300):
        tau = rnd.uniform(0.05, 0.2)
        a_grip = rnd.uniform(5.0, 9.0)                      # m/s^2 the tyres allow
        steps, t = [], 0.0
        while t < 8.0:                                      # (start time, delta, v) of each steering step
            steps.append((t, rnd.uniform(-0.42, 0.42), rnd.uniform(0.5, 4.0)))
            t += rnd.uniform(0.2, 1.5)

        def plan(tt, steps=steps):
            k = max(i for i, s in enumerate(steps) if s[0] <= tt)
            return steps[k][1], steps[k][2]

        def target(tt, a_grip=a_grip, plan=plan):
            d, v = plan(tt)
            rk = kin(v, d)
            lim = a_grip / max(v, 0.1)                       # grip limit: the car turns less (understeer)
            return max(-lim, min(lim, rk))

        spin_at = rnd.uniform(2.0, 6.0)
        spin_sign = rnd.choice((-1.0, 1.0))
        for inject in (False, True):
            sc = SpinCheck(L_CAR)
            st = {'r': 0.0}

            def fn(tt, inject=inject, tau=tau, target=target, plan=plan, st=st, spin_at=spin_at,
                   spin_sign=spin_sign):
                goal = target(tt)
                d, v = plan(tt)
                if inject and spin_at <= tt < spin_at + 0.8:
                    # the tail comes round: the car rotates 3 rad/s BEYOND what the steering asks, either in the
                    # steering's direction (oversteer) or against it (counter-steered spin)
                    rk = kin(v, d)
                    goal = max(0.0, rk) + 3.0 if spin_sign > 0 else min(0.0, rk) - 3.0
                st['r'] += (goal - st['r']) * (1.0 - math.exp(-DT / tau))
                return st['r'] + rnd.gauss(0.0, 0.03), v, d + rnd.gauss(0.0, 0.005)
            res = feed(sc, 0.0, 8.0, fn)
            if not inject:
                false_runs += any_on(res)
            else:
                t_on = next((tt for tt, s in res if s and tt >= spin_at), None)
                if t_on is None or t_on > spin_at + 0.8:
                    missed += 1
                else:
                    delays.append(t_on - spin_at)
    check('300 random clean drives (yaw lag 0.05-0.2 s, grip limit, noise): no false SPIN', false_runs == 0,
          f'{false_runs} runs with a false SPIN')
    check('the same 300 drives with a spin (3 rad/s beyond the steering for 0.8 s): found in every one',
          missed == 0,
          f'missed {missed}, delay mean {sum(delays) / max(len(delays), 1):.3f} s, max {max(delays or [0]):.3f} s')
    check('... found within 0.7 s (car turning in + window after a steering change + t_spin)',
          delays and max(delays) <= 0.7, f'max {max(delays or [0]):.3f} s')

    # 16. SteerHistory: the steering valid at a state's own stamp (2026-12-15, job 400)
    h = SteerHistory()
    check('history empty: no steering', h.at(1.0) is None and h.steer_for(1.0, 0.1) is None)
    for t, d in ((0.00, 0.1), (0.02, 0.2), (0.04, 0.3)):
        h.add(t, d)
    check('at(t) = the newest sample with stamp <= t', h.at(0.03) == (0.02, 0.2) and h.at(0.04) == (0.04, 0.3)
          and h.at(0.019) == (0.0, 0.1) and h.at(-0.01) is None, f'{h.at(0.03)} {h.at(0.04)} {h.at(0.019)}')
    check('steer_for: up to max_age old is fine, older = None', h.steer_for(0.14, 0.1) == 0.3
          and h.steer_for(0.141, 0.1) is None)
    h.add(0.06, 0.4)
    h.add(0.05, 0.35)                                   # one sample a little out of order
    check('a sample slightly out of order is sorted in', list(h.t) == [0.0, 0.02, 0.04, 0.05, 0.06]
          and h.at(0.055) == (0.05, 0.35), f'{list(h.t)}')
    h.add(float('nan'), 0.1)
    h.add(0.08, float('inf'))
    check('NaN / inf samples ignored', len(h.t) == 5)
    h.add(-5.0, 0.0)
    check('a stamp > 1 s before the newest = the clock went back: start again', list(h.t) == [-5.0])
    h = SteerHistory(keep_s=2.0)
    for i in range(201):
        h.add(i * 0.02, 0.0)
    check('only the last keep_s (2 s) kept', abs(h.t[0] - (4.0 - 2.0)) < 1e-9 and len(h.t) == 101,
          f'oldest {h.t[0]:.2f}, {len(h.t)} samples')
    try:
        SteerHistory(keep_s=0.0)
        check('keep_s 0 rejected', False)
    except ValueError:
        check('keep_s 0 rejected', True)

    def drive_with_history(states, steer_samples, lead_s, max_age=0.1, aligned=True):
        """states: [(t, r, vx)] in time order; steer_samples: [(t, delta)]. A state stamped t is decided when the
        steering samples up to t + lead_s have arrived (lead_s > 0 = the estimator lags behind the wheel data).
        aligned: the node's lookup (steering at the state's stamp, None if older than max_age); else the old way
        (the newest steering received). Returns the number of SPIN episodes."""
        sc, hh, k, newest = SpinCheck(L_CAR), SteerHistory(), 0, None
        for t, r, vx in states:
            while k < len(steer_samples) and steer_samples[k][0] <= t + lead_s + 1e-9:
                hh.add(*steer_samples[k])
                newest = steer_samples[k][1]
                k += 1
            d = hh.steer_for(t, max_age) if aligned else newest
            if d is None:
                sc.skip(t)
            else:
                sc.update(t, r, vx, d)
        return sc.episodes, sc.skipped

    # 17. wheel-data dropout in a corner (F11): the steering stops at the corner entry (~0) while the car turns
    states = [(i * DT, 0.0 if i * DT < 1.0 else kin(3.0, 0.2), 3.0) for i in range(int(2.5 / DT))]
    samples = [(i * 0.02, 0.0 if i * 0.02 < 1.0 else 0.2) for i in range(int(2.5 / 0.02)) if i * 0.02 < 0.99]
    old, _ = drive_with_history(states, samples, 0.0, aligned=False)
    new, skipped = drive_with_history(states, samples, 0.0, aligned=True)
    check('wheel dropout at a corner entry, old way (newest steering = 0): a false SPIN -- job 400', old >= 1,
          f'{old} episodes')
    check('wheel dropout at a corner entry, steering at the state time: no decision after 0.1 s, no SPIN',
          new == 0 and skipped > 250, f'{new} episodes, {skipped} msgs without a decision')
    samples_back = samples + [(1.5 + i * 0.02, 0.2) for i in range(50)]       # the wheel data comes back at 1.5 s
    sc_eps, skipped = drive_with_history(states, samples_back, 0.0)
    check('... and the check decides again when the wheel data comes back (no decision only 1.08 .. 1.5 s)',
          sc_eps == 0 and 80 <= skipped <= 86, f'{skipped} msgs without a decision (last sample 0.98 s + 0.1 s)')

    # 18. a lagging estimator (F07): states are decided 0.25 s after their stamp, at a corner exit (yaw lag 0.15 s)
    def corner_exit(lag_tau=0.15, v=3.0, d0=0.3, t_exit=1.0):
        st, r = [], kin(v, d0)
        for i in range(int(2.0 / DT)):
            t = i * DT
            target = kin(v, d0) if t < t_exit else 0.0
            r += (target - r) * (1.0 - math.exp(-DT / lag_tau))
            st.append((t, r, v))
        return st, [(i * 0.02, d0 if i * 0.02 < t_exit else 0.0) for i in range(int(2.0 / 0.02))]
    states, samples = corner_exit()
    old, _ = drive_with_history(states, samples, 0.25, aligned=False)
    new, _ = drive_with_history(states, samples, 0.25, aligned=True)
    check('estimator 0.25 s behind, corner exit, old way (newest steering): a false SPIN (F07 in job 400)',
          old >= 1, f'{old} episodes')
    check('estimator 0.25 s behind, corner exit, steering at the state time: no SPIN', new == 0, f'{new} episodes')
    new0, _ = drive_with_history(states, samples, 0.0, aligned=True)
    check('... same as without any lag', new0 == 0)

    n_ok = sum(RESULTS)
    print(f'{n_ok} of {len(RESULTS)} passed')
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
