#!/usr/bin/env python3
"""spin_replay.py -- FLAG_SPIN (step C, 2026-12-14) offline on recorded bags: would the new SPIN check have fired?
    python3 spin_replay.py <bag> [<bag> ...] [--L 0.3302] [--steer-calib ~/.ros/steering_calibration.yaml]
                           [--json out.json] [--details 8]
Per bag, in recorded (receive) order -- the same inputs the node uses:
  /vehicle/measured -> steering samples WITH THEIR STAMPS, corrected with the estimator's steering calibration (as
                       wheel_cb does); each state uses the steering valid at its own stamp (SteerHistory), and no
                       decision when that sample is older than --max-age (0.1 s) -- exactly the node (2026-12-15).
                       --newest = the old way (the newest steering received), for comparison.
  /ekf/imu_gap      -> IMU-dropout state (no decision while != 0, as the node), if recorded
  /ego_racecar/odom -> simulator TRUTH (yaw rate, speed), if recorded: the same check on the true motion tells
                       whether the simulated car really rotated beyond its steering (real oversteer) or whether
                       only the estimate did (estimator artefact)
  /state_estimate   -> SpinCheck.update(stamp, r_radps, vx_mps, steering)
Prints per bag: duration, top speed, largest excess (and where), messages with excess > 0.5 / 0.75 / 1.0 rad/s,
SPIN episodes at the defaults (window 0.3 s) and without the window, episodes of the truth check, bit 13 as RECORDED
(rec13 stretches; only bags of the new node have it), messages without a decision (gap = IMU dropout, nostr = no
steering at the stamp), and bit 13 REBUILT message by message with the node's own hold (event_flags.HeldEvent):
emu13 = messages with it, diff = messages where it differs from the recorded bit (a bag of the new node: must be 0
-- the replay IS the node); then every default episode with its context; then a small threshold grid over all bags.
Reads bags only; changes nothing. Exit 0 (a bag that cannot be read is reported and skipped).
"""
import argparse
import json
import os
import sys
import time

try:                                                    # the installed package (state_estimation/tools)
    from state_estimation.spin_check import SpinCheck, SteerHistory
except ImportError:                                     # staging: spin_check.py next to this file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from spin_check import SpinCheck, SteerHistory
try:                                     # the node's hold of the bit: bit 13 rebuilt message by message
    from state_estimation.event_flags import HeldEvent
except ImportError:
    try:
        from event_flags import HeldEvent
    except ImportError:
        HeldEvent = None

SPIN_BIT = 8192
MODES = {0: 'INIT', 1: 'OK', 2: 'DEGRADED', 3: 'LOST'}
FLAGS = {1: 'LIDAR_STALE', 2: 'IMU_STALE', 4: 'WHEEL_STALE', 8: 'WHEEL_SLIP', 32: 'CORRECTION_STEP',
         128: 'FILTER_RESET', 1024: 'MAP_MISMATCH', 2048: 'ESTIMATOR_LAG', 4096: 'CRASH', 8192: 'SPIN'}
GRID = [(r, t, w) for r in (0.75, 1.0, 1.5) for t in (0.05, 0.1, 0.2) for w in (0.0, 0.3)] + \
       [(1.0, 0.1, 0.15), (1.0, 0.1, 0.5)]


def flag_names(f):
    return '+'.join(n for b, n in FLAGS.items() if f & b) or '-'


def read_bag(bag):
    """-> list of events in receive order, or a string (why not)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    meta = open(os.path.join(bag, 'metadata.yaml')).read()
    storage = 'mcap' if 'storage_identifier: mcap' in meta else 'sqlite3'
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=storage), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    want = [t for t in ('/state_estimate', '/vehicle/measured', '/ekf/imu_gap', '/ego_racecar/odom') if t in types]
    if '/state_estimate' not in want or '/vehicle/measured' not in want:
        return 'no /state_estimate or no /vehicle/measured'
    cls = {t: get_message(types[t]) for t in want}
    reader.set_filter(rosbag2_py.StorageFilter(topics=want))
    ev = []
    while reader.has_next():
        topic, data, _t = reader.read_next()
        m = deserialize_message(data, cls[topic])
        if topic == '/state_estimate':
            ev.append(('se', m.stamp_us * 1e-6, m.r_radps, m.vx_mps, int(m.flags), int(m.mode)))
        elif topic == '/vehicle/measured':
            ev.append(('wh', m.drive.steering_angle, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))
        elif topic == '/ekf/imu_gap':
            ev.append(('gap', int(round(m.data[1])) if len(m.data) > 1 else 0))
        else:
            ev.append(('tru', m.twist.twist.angular.z, m.twist.twist.linear.x))
    return ev


def replay(ev, L, cal, r_thr=1.0, t_spin=0.1, window=0.3, detail=False, max_age=0.1, newest=False):
    sc = SpinCheck(L, r_thr, t_spin, window)
    tc = SpinCheck(L, r_thr, t_spin, window)          # the same check on the simulator's true motion
    hist = SteerHistory(2.0)
    held = HeldEvent(0.5) if HeldEvent is not None else None     # bit 13 as the node would set it (event_hold_s 0.5)
    steer, gap, tru, t0 = 0.0, 0, None, None
    out = dict(n=0, gap_msgs=0, nosteer_msgs=0, max_ex=0.0, at=None, over=[0, 0, 0], episodes=[], true_eps=0,
               true_max=0.0, v_max=0.0, rec_stretches=0, rec_msgs=0, has_truth=False, emu_msgs=0, diff_msgs=0)
    cur, rec_on = None, False
    for e in ev:
        k = e[0]
        if k == 'wh':
            steer = cal.correct(e[1]) if cal is not None else e[1]
            hist.add(e[2], steer)
            continue
        if k == 'gap':
            gap = e[1]
            continue
        if k == 'tru':
            tru = (e[1], e[2])
            out['has_truth'] = True
            continue
        _, t, r, vx, flags, mode = e
        t0 = t if t0 is None else t0
        out['n'] += 1
        out['v_max'] = max(out['v_max'], abs(vx))
        if flags & SPIN_BIT:                            # bit 13 as recorded (new node only)
            out['rec_msgs'] += 1
            if not rec_on:
                out['rec_stretches'] += 1
        rec_on = bool(flags & SPIN_BIT)
        steer_t = steer if newest else hist.steer_for(t, max_age)
        if gap:
            sc.skip(t)
            out['gap_msgs'] += 1
            spinning = False
        elif steer_t is None:                           # no steering valid at this stamp (wheel data lost)
            sc.skip(t)
            out['nosteer_msgs'] += 1
            spinning = False
        else:
            n0 = sc.episodes
            spinning = sc.update(t, r, vx, steer_t)
            if sc.episodes != n0 and detail:
                cur = dict(t=round(t - t0, 3), r=round(r, 2), lo=round(sc.lo, 2), hi=round(sc.hi, 2), vx=round(vx, 2),
                           steer=round(steer_t, 3), flags=flag_names(flags), mode=MODES.get(mode, mode),
                           peak=sc.excess, dur=0.0, t_start=t, true_ex=None, true_spin=False)
                out['episodes'].append(cur)
            elif sc.episodes != n0:
                out['episodes'].append(None)
        if held is not None:                            # the node: trigger while spinning, active() every message
            if spinning:
                held.trigger(t)
            emu = held.active(t)
            out['emu_msgs'] += emu
            out['diff_msgs'] += emu != bool(flags & SPIN_BIT)
        ex = sc.excess
        if ex > out['max_ex']:
            out['max_ex'], out['at'] = ex, dict(t=round(t - t0, 3), r=round(r, 2), vx=round(vx, 2),
                                                steer=round(steer_t, 3), lo=round(sc.lo, 2), hi=round(sc.hi, 2),
                                                flags=flag_names(flags))
        for i, thr in enumerate((0.5, 0.75, 1.0)):
            out['over'][i] += ex > thr
        if tru is not None and steer_t is not None and not gap:
            n0 = tc.episodes
            tc.update(t, tru[0], tru[1], steer_t)
            out['true_eps'] += tc.episodes != n0
            out['true_max'] = max(out['true_max'], tc.excess)
        if detail and cur is not None:
            if spinning:
                cur['peak'] = max(cur['peak'], ex)
                cur['dur'] = t - cur['t_start']
                if tru is not None:
                    cur['true_ex'] = max(cur['true_ex'] or 0.0, tc.excess)
                    cur['true_spin'] = cur['true_spin'] or tc.spinning
            else:
                cur = None
    out['dur'] = 0.0 if t0 is None else t - t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--L', type=float, default=0.15875 + 0.17145, help='wheelbase (m); sim = lf + lr = 0.3302')
    ap.add_argument('--steer-calib', default='~/.ros/steering_calibration.yaml')
    ap.add_argument('--json', default='')
    ap.add_argument('--details', type=int, default=8, help='episodes listed per bag')
    ap.add_argument('--max-age', type=float, default=0.1, help='s; the node parameter spin_steer_max_age_s')
    ap.add_argument('--newest', action='store_true', help='the old way: the newest steering received (comparison)')
    a = ap.parse_args()
    try:
        from state_estimation.calibration import load_steering
        cal, problem = load_steering(a.steer_calib)
        print(cal.describe() if problem is None else problem)
    except Exception as e:                              # noqa: BLE001
        cal = None
        print(f'steering calibration module not importable ({e!r}) -> steering as measured')
    print(f'SpinCheck defaults: r_thr 1.0 rad/s, t_spin 0.1 s, window 0.3 s, L {a.L:.4f} m; steering: '
          + ('the NEWEST received (old way)' if a.newest else f'valid at each state stamp, max age {a.max_age:.2f} s'))
    res, grid_tot = {}, {g: [0, 0] for g in GRID}         # grid: [episodes in all bags, bags with >= 1]
    t_start = time.time()
    print(f"\n{'bag':44s} {'dur s':>6s} {'v max':>5s} {'max ex':>6s} {'>0.5':>5s} {'>0.75':>5s} {'>1.0':>5s} "
          f"{'SPIN':>4s} {'w=0':>4s} {'truth':>5s} {'rec13':>5s} {'gap':>5s} {'nostr':>5s} {'emu13':>5s} {'diff':>5s}")
    for bag in a.bags:
        name = os.path.basename(os.path.normpath(bag))
        parent = os.path.basename(os.path.dirname(os.path.normpath(bag)))
        label = f'{parent}/{name}'[-44:]
        try:
            ev = read_bag(bag)
        except Exception as e:                          # noqa: BLE001
            print(f'{label:44s} UNREADABLE: {e!r}'[:200])
            continue
        if isinstance(ev, str):
            print(f'{label:44s} skipped: {ev}')
            continue
        kw = dict(max_age=a.max_age, newest=a.newest)
        d = replay(ev, a.L, cal, detail=True, **kw)
        w0 = replay(ev, a.L, cal, window=0.0, **kw)
        for g in GRID:
            n = len(replay(ev, a.L, cal, *g, **kw)['episodes'])
            grid_tot[g][0] += n
            grid_tot[g][1] += n > 0
        truth = str(d['true_eps']) if d['has_truth'] else '-'
        print(f"{label:44s} {d['dur']:6.0f} {d['v_max']:5.1f} {d['max_ex']:6.2f} {d['over'][0]:5d} {d['over'][1]:5d} "
              f"{d['over'][2]:5d} {len(d['episodes']):4d} {len(w0['episodes']):4d} {truth:>5s} "
              f"{d['rec_stretches']:5d} {d['gap_msgs']:5d} {d['nosteer_msgs']:5d} {d['emu_msgs']:5d} "
              f"{d['diff_msgs']:5d}")
        res[label] = dict(dur=d['dur'], v_max=d['v_max'], max_ex=d['max_ex'], at=d['at'], over=d['over'],
                          spin=len(d['episodes']), spin_w0=len(w0['episodes']), true_eps=d['true_eps'],
                          has_truth=d['has_truth'], true_max=d['true_max'], rec_stretches=d['rec_stretches'],
                          rec_msgs=d['rec_msgs'], gap_msgs=d['gap_msgs'], nosteer_msgs=d['nosteer_msgs'],
                          emu_msgs=d['emu_msgs'], diff_msgs=d['diff_msgs'],
                          max_ex_w0=w0['max_ex'],
                          episodes=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in ep.items()
                                     if k != 't_start'} for ep in d['episodes']])
    print(f'\n({len(res)} bags read in {time.time() - t_start:.0f} s)')

    print('\n== largest excess per bag (default check) and where')
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]['max_ex'])[:15]:
        print(f"  {k:44s} {v['max_ex']:5.2f} rad/s (no window: {v['max_ex_w0']:5.2f}) at {v['at']}")
    print('\n== SPIN episodes at the defaults (est = the estimate; truth = the same check on the simulator motion)')
    any_ep = False
    for k, v in res.items():
        for ep in v['episodes'][:a.details]:
            any_ep = True
            tr = ('-' if not v['has_truth'] else
                  f"truth: {'SPIN' if ep['true_spin'] else 'no spin'}, true excess {ep['true_ex'] or 0.0:.2f}")
            print(f"  {k:44s} t {ep['t']:7.2f} s  {ep['dur']:.2f} s long, peak excess {ep['peak']:.2f}: "
                  f"r {ep['r']:+.2f}"
                  f" vs {ep['lo']:+.2f}..{ep['hi']:+.2f} (vx {ep['vx']:+.2f}, steer {ep['steer']:+.3f}) "
                  f"mode {ep['mode']} flags {ep['flags']} | {tr}")
        if len(v['episodes']) > a.details:
            print(f"  {k:44s} ... {len(v['episodes']) - a.details} more")
    if not any_ep:
        print('  none')
    print('\n== threshold grid over ALL bags: episodes (bags with >= 1)')
    for (r, t, w), (n, nb) in grid_tot.items():
        mark = '   <- defaults' if (r, t, w) == (1.0, 0.1, 0.3) else ''
        print(f'  r_thr {r:4.2f} rad/s  t_spin {t:4.2f} s  window {w:4.2f} s : {n:5d} ({nb}){mark}')
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(dict(L=a.L, bags=res, grid={f'{r}_{t}_{w}': v for (r, t, w), v in grid_tot.items()}), fh,
                      indent=1)
        print(f'\njson -> {a.json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
