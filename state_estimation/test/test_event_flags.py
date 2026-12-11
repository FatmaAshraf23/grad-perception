#!/usr/bin/env python3
"""Unit tests of event_flags.HeldEvent (no ROS). Run: python3 test_event_flags.py"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'state_estimation'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
try:
    from state_estimation.event_flags import HeldEvent
except ImportError:                                 # staging layout: module next to test/
    from event_flags import HeldEvent

RESULTS = []
DT = 0.005                                          # 200 Hz messages (the real car's IMU rate)


def check(name, cond, info=''):
    RESULTS.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f'  ({info})' if info else ''))


def run(ev, t0, t1, dt=DT):
    """Publish messages at t0, t0+dt, ... < t1; return the stamps whose bit was 1."""
    on, n = [], 0
    while True:
        t = t0 + n * dt
        if t >= t1 - 1e-12:
            return on
        if ev.active(t):
            on.append(t)
        n += 1


def span(on):
    return (on[-1] - on[0]) if on else 0.0


def main():
    # 1. nothing happened -> never set
    ev = HeldEvent(0.5)
    check('no trigger: bit never 1', run(ev, 0.0, 3.0) == [])

    # 2. one event: 1 from the first message after it, for >= 0.5 s, then 0 for good
    ev = HeldEvent(0.5)
    run(ev, 0.0, 1.0)
    ev.trigger(1.0)
    on = run(ev, 1.0, 3.0)
    check('one event: first message carries it', on and abs(on[0] - 1.0) < 1e-9, f'first {on[0] if on else None}')
    check('one event: held >= 0.5 s of stamps', span(on) >= 0.5 - 1e-9, f'{span(on):.3f} s, {len(on)} msgs')
    check('one event: not much longer than 0.5 s', span(on) <= 0.5 + DT, f'{span(on):.3f} s')
    check('one event: contiguous', all(abs(b - a - DT) < 1e-9 for a, b in zip(on, on[1:])))
    check('one event: off afterwards, hold released', not ev.held and ev.active(5.0) is False)
    check('one event: counted once', ev.count == 1 and ev.msgs == len(on), f'count {ev.count}, msgs {ev.msgs}')

    # 3. supervisor at 50 Hz (20 ms) cannot miss it: every 20 ms grid inside the first 0.5 s sees a 1
    ev = HeldEvent(0.5)
    ev.trigger(2.0031)
    on = set(round(t, 6) for t in run(ev, 2.0, 3.0))
    first = min(on)
    sup = [first + k * 0.02 for k in range(25)]       # the supervisor's samples during the hold
    check('50 Hz supervisor sees it 25 times in a row', all(any(abs(s - t) < DT for t in on) for s in sup))

    # 4. late confirmation: trigger stamp lies in the past of the next message (e.g. the bounce confirmed later)
    ev = HeldEvent(0.5)
    ev.trigger(1.00)
    on = run(ev, 1.60, 3.0)                            # first message only at 1.60 s (> 1.00 + 0.5)
    check('late: first message still carries it', on and abs(on[0] - 1.60) < 1e-9)
    check('late: still held 0.5 s from that message', span(on) >= 0.5 - 1e-9, f'{span(on):.3f} s')

    # 5. message stamps a little BEFORE the trigger (EKF output lags the wheel sample by one IMU period)
    ev = HeldEvent(0.5)
    ev.trigger(1.004)
    on = run(ev, 1.000, 3.0)
    check('stamp slightly before the trigger: carried at once', on and abs(on[0] - 1.000) < 1e-9)
    check('stamp slightly before the trigger: still >= 0.5 s', span(on) >= 0.5 - 1e-9, f'{span(on):.3f} s')

    # 6. a second event during the hold extends it
    ev = HeldEvent(0.5)
    ev.trigger(1.0)
    on1 = run(ev, 1.0, 1.3)
    ev.trigger(1.3)
    on2 = run(ev, 1.3, 3.0)
    check('second event extends: contiguous', abs(on2[0] - on1[-1] - DT) < 1e-9)
    check('second event extends: until >= 1.8 s', on2 and on2[-1] >= 1.8 - 1e-9, f'last {on2[-1] if on2 else None}')
    check('second event counted', ev.count == 2)

    # 7. an EARLIER-ending trigger never shortens a running hold
    ev = HeldEvent(0.5)
    ev.trigger(2.0)
    ev.active(2.0)                                     # until = 2.5
    ev.trigger(1.9)                                    # stamp out of order (within back_s): ends 2.4 < 2.5
    on = run(ev, 2.005, 3.0)
    check('out-of-order trigger does not shorten', on and on[-1] >= 2.5 - 1e-9, f'last {on[-1] if on else None}')
    ev = HeldEvent(0.5)                                # two triggers before any message, the 2nd with an older stamp
    ev.trigger(2.0)
    ev.trigger(1.95)
    on = run(ev, 1.9, 3.0)
    check('2nd trigger with an older stamp does not shorten', on and on[-1] >= 2.5 - 1e-9,
          f'last {on[-1] if on else None}')

    # 8. two separate events -> two separate holds, bit 0 in between
    ev = HeldEvent(0.5)
    ev.trigger(1.0)
    a = run(ev, 1.0, 2.0)
    ev.trigger(2.0)
    b = run(ev, 2.0, 3.0)
    check('two events: two holds, 0 between', a and b and a[-1] < 1.6 and b[0] >= 2.0 and span(b) >= 0.5 - 1e-9)

    # 9. clock goes back (simulator restart / bag loop): the hold is dropped
    ev = HeldEvent(0.5)
    ev.trigger(100.0)
    ev.active(100.0)
    check('clock back: dropped', ev.active(3.0) is False and not ev.held)
    check('clock back: works again afterwards', (ev.trigger(3.1), ev.active(3.1))[1] is True)

    # 10. a slower message rate (100 Hz simulator) and a gap in the messages
    ev = HeldEvent(0.5)
    ev.trigger(1.0)
    on = run(ev, 1.0, 1.2, dt=0.01) + run(ev, 1.4, 3.0, dt=0.01)   # no messages 1.2-1.4 s
    check('100 Hz with a gap: held >= 0.5 s', span(on) >= 0.5 - 1e-9 and on[-1] <= 1.5 + 1e-9, f'{span(on):.3f} s')

    # 10b. JITTERED stamps (job 396: simulator stamps 9.4-10.6 ms apart gave 0.490 s with the old rule)

    worst_lo, worst_hi = 9.0, 0.0
    for seed in range(200):
        rnd = random.Random(seed)
        ev = HeldEvent(0.5)
        t = 10.0 + rnd.uniform(0, 0.01)
        ev.trigger(t)
        on = []
        while t < 12.0:
            if ev.active(t):
                on.append(t)
            t += rnd.uniform(0.0094, 0.0106)
        worst_lo, worst_hi = min(worst_lo, span(on)), max(worst_hi, span(on))
    check('jittered 100 Hz stamps (200 runs): always >= 0.5 s', worst_lo >= 0.5, f'shortest {worst_lo:.4f} s')
    check('jittered 100 Hz stamps: at most one message more', worst_hi <= 0.5 + 0.0106 + 1e-9,
          f'longest {worst_hi:.4f} s')
    # the exact case of job 396 crash1 #1: first 15.85, last inside +0.5 at 16.3407, next 16.3501
    ev = HeldEvent(0.5)
    ev.trigger(15.85)
    stamps = [15.85 + 0.0098 * k for k in range(50)] + [16.3407, 16.3501, 16.3600, 16.3700]
    on = [s for s in stamps if ev.active(s)]
    check('job 396 stamps: 16.3501 now carries it, 16.36 not', on[-1] == 16.3501 and span(on) >= 0.5,
          f'last {on[-1]}, {span(on):.4f} s')
    # a long silence right at the end: the hold ends, no stray bit when messages come back
    ev = HeldEvent(0.5)
    ev.trigger(1.0)
    on = run(ev, 1.0, 1.45, dt=0.01) + run(ev, 1.80, 2.5, dt=0.01)
    check('silence at the end: no stray bit after it', on[-1] < 1.5 and not ev.held, f'last {on[-1]:.2f}')

    # 11. other hold times + bad parameter
    ev = HeldEvent(1.0)
    ev.trigger(0.0)
    check('hold_s 1.0', abs(span(run(ev, 0.0, 3.0)) - 1.0) < DT)
    try:
        HeldEvent(0.0)
        check('hold_s 0 rejected', False)
    except ValueError:
        check('hold_s 0 rejected', True)

    n_ok = sum(RESULTS)
    print(f'{n_ok} of {len(RESULTS)} passed')
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
