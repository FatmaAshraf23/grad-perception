#!/usr/bin/env python3
"""planner_timing.py -- Marwan's planner benchmark: pool every plan of the runs started in a time window and compare
with a reference run (idle board).

  python3 planner_timing.py <results_dir> --from 2026-12-02T18:00:00Z --to 2026-12-02T19:00:00Z [--ref <run_dir>]

Only RECURRING (warm) plans are counted, like timing_summary.csv's *_recurring rows (the first plan of each
2-s window is a cold start). Per plan:
  solve_time      IPOPT itself
  prepare_wall_s  the whole planning step (preview + IPOPT + prediction + gains) -- must fit the 100 ms slot
  planner_cpu_time  CPU time the planner process really got for that step
wall / cpu > 1 means the planner WAITED for a core (another program had it) -> a direct sign of CPU contention.
Run folders are named run-<UTC start>-<id>; the start time decides whether a run belongs to the window.
"""
import argparse
import csv
import glob
import os
from datetime import datetime, timezone


def run_start(path):
    stamp = os.path.basename(path).split('-')[1]                  # 20261202T183000Z
    return datetime.strptime(stamp, '%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)


def load(run_dirs):
    rows = []
    for d in run_dirs:
        for f in glob.glob(os.path.join(d, 'rep-*', 'plans.csv')):
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    if r['startup'] == 'False':
                        rows.append(r)
    return rows


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))] if s else float('nan')


def stats(rows):
    if not rows:
        return None
    ip = [float(r['solve_time']) * 1000 for r in rows]
    pw = [float(r['prepare_wall_s']) * 1000 for r in rows]
    pc = [float(r['planner_cpu_time']) * 1000 for r in rows]
    ratio = [w / c for w, c in zip(pw, pc) if c > 0]
    return dict(n=len(rows), ip=(sum(ip) / len(ip), pct(ip, .95), max(ip)), pw=(sum(pw) / len(pw), pct(pw, .95), max(pw)),
                over=sum(1 for v in pw if v > 100.0), fail=sum(1 for r in rows if r['success'] != 'True'),
                ratio=(sum(ratio) / len(ratio), max(ratio)) if ratio else (float('nan'), float('nan')))


def line(name, s):
    if s is None:
        return f'{name:10s} no plans'
    return (f"{name:10s} {s['n']:5d} plans | IPOPT mean/p95/max {s['ip'][0]:5.1f} {s['ip'][1]:5.1f} {s['ip'][2]:5.1f} ms"
            f" | whole step {s['pw'][0]:5.1f} {s['pw'][1]:5.1f} {s['pw'][2]:5.1f} ms | over 100 ms {s['over']}/{s['n']}"
            f" | failed {s['fail']} | wall/cpu mean {s['ratio'][0]:.2f} max {s['ratio'][1]:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results')
    ap.add_argument('--from', dest='t0', required=True, help='UTC, e.g. 2026-12-02T18:00:00Z')
    ap.add_argument('--to', dest='t1', required=True)
    ap.add_argument('--ref', help='reference run folder (idle board)')
    a = ap.parse_args()
    t0 = datetime.strptime(a.t0, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
    t1 = datetime.strptime(a.t1, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
    runs = sorted(d for d in glob.glob(os.path.join(a.results, 'run-*')) if t0 <= run_start(d) <= t1)
    done = [d for d in runs if os.path.exists(os.path.join(d, 'FINISHED'))]
    print(f'runs started in the window: {len(runs)} ({len(done)} finished)')
    if a.ref:
        print(line('idle ref', stats(load([a.ref]))))
    print(line('under load', stats(load(done))))


if __name__ == '__main__':
    main()
