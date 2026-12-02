#!/usr/bin/env python3
"""analyze_run.py -- one summary of a load-test run folder (~/loadtest/out/run_<time>): what every part did.

  python3 analyze_run.py [run_folder]        (default ~/loadtest/out/latest) -> prints + writes run_folder/analysis.txt

Reads the nodes' own 5-s / 2-s report lines (no extra load during the test):
  state_estimate  rate, latency stamp->publish, node work, modes, LAG / MAP MISMATCH messages
  ekf_global      AMCL fixes used per 2 s, scan fit, map-check alarms
  obstacle_node   work per scan, latency, scans frozen because localization was not OK
  fusion_node     pictures used / skipped and why
  detection_bridge + cam_detect.py   pictures/s, latency, dropped / lost, camera CPU
  restamp_play    whether the replay kept up
  monitor         board CPU, temperature every 5 min, throttling
  planner         Marwan's benchmark runs inside the test window vs the idle reference (planner_timing.py)
"""
import csv
import filecmp
import glob
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

RUN = os.path.realpath(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/loadtest/out/latest'))
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.expanduser('~/pi_planning/results/run-20261128T193742Z-hOs9LP')    # idle board, 28 Nov
OUT = []


def say(s=''):
    OUT.append(s)


def part_files(stem):
    """ros/<stem>_part*.log (finished parts) + ros/<stem>.log when it is NOT just a copy of the last finished part
    (a run stopped early: the running part was never copied to a _part file)."""
    files = sorted(glob.glob(os.path.join(RUN, 'ros', f'{stem}_part*.log')))
    live = os.path.join(RUN, 'ros', f'{stem}.log')
    if os.path.exists(live) and (not files or not filecmp.cmp(live, files[-1], shallow=False)):
        files.append(live)
    return files


def lines(pattern):
    out = []
    files = part_files(pattern) if pattern in ('replay', 'play') else sorted(glob.glob(os.path.join(RUN, pattern)))
    for f in files:
        with open(f, errors='replace') as fh:
            out += fh.read().splitlines()
    return out


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))] if s else float('nan')


def stat(v, unit=''):
    if not v:
        return 'no data'
    return f'mean {sum(v) / len(v):.1f}{unit}, median {pct(v, .5):.1f}, p95 {pct(v, .95):.1f}, max {max(v):.1f}'


replay = lines('replay')

# ---- state_estimate
SE = re.compile(r'\[state_estimate\]: (\d+) msgs \(([\d.]+) Hz\) \| latency stamp->publish mean ([\d.]+) p95 ([\d.]+) '
                r'max ([\d.]+) ms \| node work mean (\d+) us \| modes: ([A-Z0-9 ]+?) \|')
modes, n_msgs, lag, mm, lat_mean_w, p95s, maxs, works, rates = {}, 0, 0, 0, 0.0, [], [], [], []
for ln in replay:
    m = SE.search(ln)
    if not m:
        continue
    n = int(m.group(1))
    if n < 50:                                   # start-up windows
        continue
    n_msgs += n
    rates.append(float(m.group(2)))
    lat_mean_w += n * float(m.group(3))
    p95s.append(float(m.group(4)))
    maxs.append(float(m.group(5)))
    works.append(int(m.group(6)) / 1000.0)
    tok = m.group(7).split()
    for k, v in zip(tok[::2], tok[1::2]):
        modes[k] = modes.get(k, 0) + int(v)
    g = re.search(r'LAG msgs (\d+)', ln)
    lag += int(g.group(1)) if g else 0
    g = re.search(r'MAP MISMATCH msgs (\d+)', ln)
    mm += int(g.group(1)) if g else 0
say(f'RUN {os.path.basename(RUN)}')
say('')
say('STATE ESTIMATE (5-s reports, start-up left out)')
if n_msgs:
    say(f'  {n_msgs} messages, rate per 5 s: {stat(rates, " Hz")}')
    say(f'  latency stamp->publish: mean {lat_mean_w / n_msgs:.1f} ms; per-window p95: {stat(p95s, " ms")}; per-window max: {stat(maxs, " ms")}')
    say(f'  node work per message: {stat(works, " ms")}')
    say('  modes: ' + ', '.join(f'{k} {100 * v / n_msgs:.1f} %' for k, v in sorted(modes.items(), key=lambda kv: -kv[1])))
    say(f'  LAG flag on {100 * lag / n_msgs:.1f} % of messages, MAP MISMATCH on {100 * mm / n_msgs:.1f} %')

# ---- ekf_global
used, rej, fit, alarms = [], 0, [], 0
for ln in replay:
    if '[ekf_global]: [map]' not in ln:
        continue
    g = re.search(r'AMCL used\s+(\d+) rej\s+(\d+)', ln)
    if g:
        used.append(int(g.group(1)))
        rej += int(g.group(2))
    g = re.search(r'scan fit ([\d.]+)', ln)
    if g:
        fit.append(float(g.group(1)))
    g = re.search(r'ALARMS (\d+)', ln)
    alarms += int(g.group(1)) if g else 0
say('')
say('LOCALIZATION (ekf_global 2-s reports)')
say(f'  AMCL fixes used per 2 s: {stat(used)}; rejected in total {rej}; windows with 0 fixes: {sum(1 for u in used if u == 0)} of {len(used)}')
say(f'  scan fit (1 = scan lies on the map): {stat(fit)}; map-check alarms {alarms}')

# ---- obstacle node
OB = re.compile(r'(\d+) scans \((\d+) without pose, (\d+) dropped\).*?work per scan mean (\d+) us, max (\d+) us; '
                r'latency mean ([\d.]+) ms, max ([\d.]+) ms')
sc = nopose = drop = froz = 0
wk, wkmax, ol, olmax = [], [], [], []
for ln in replay:
    if '[obstacle_node]' not in ln:
        continue
    m = OB.search(ln)
    if not m:
        continue
    sc += int(m.group(1)); nopose += int(m.group(2)); drop += int(m.group(3))
    wk.append(int(m.group(4)) / 1000); wkmax.append(int(m.group(5)) / 1000)
    ol.append(float(m.group(6))); olmax.append(float(m.group(7)))
    g = re.search(r'FROZEN_LOCALIZATION (\d+)', ln)
    froz += int(g.group(1)) if g else 0
say('')
say('OBSTACLE NODE')
if sc:
    say(f'  {sc} scans, {nopose} without pose, {drop} dropped, {froz} ({100 * froz / sc:.0f} %) frozen because localization was not OK')
    say(f'  work per scan: {stat(wk, " ms")} (window max up to {max(wkmax):.1f} ms); latency {stat(ol, " ms")} (max {max(olmax):.1f} ms)')

# ---- fusion
FU = re.compile(r'pictures: used (\d+), StateEstimate not OK (\d+), too old (\d+), no pose in time (\d+); work (\d+) us per picture')
fu = [0, 0, 0, 0]
fw = []
for ln in replay:
    if '[fusion_node]' in ln:
        m = FU.search(ln)
        if m:
            for i in range(4):
                fu[i] += int(m.group(i + 1))
            fw.append(int(m.group(5)))
say('')
say('FUSION')
say(f'  pictures used {fu[0]}, skipped because StateEstimate not OK {fu[1]}, too old {fu[2]}, no pose in time {fu[3]}; '
    f'work per picture {stat(fw, " us")}')

# ---- camera + bridge
BR = re.compile(r'(\d+) pictures published \(([\d.]+)/s\).*?picture -> published (\d+) ms mean, p95 (\d+).*?dropped: too old (\d+), '
                r'out of order (\d+), bad (\d+); lost \(seq gaps\) (\d+)')
bps, blat, bp95, bdrop, blost = [], [], [], 0, 0
for ln in lines('ros/bridge.log'):
    m = BR.search(ln)
    if m:
        bps.append(float(m.group(2))); blat.append(int(m.group(3))); bp95.append(int(m.group(4)))
        bdrop += int(m.group(5)) + int(m.group(6)) + int(m.group(7)); blost += int(m.group(8))
CA = re.compile(r'(\d+) pictures \(([\d.]+)/s\), skipped (\d+); detector ([\d.]+) ms mean.*?CPU (\d+) %')
cps, cdet, ccpu = [], [], []
for ln in lines('cam_detect.log'):
    m = CA.search(ln)
    if m:
        cps.append(float(m.group(2))); cdet.append(float(m.group(4))); ccpu.append(int(m.group(5)))
say('')
say('CAMERA + BRIDGE')
say(f'  camera: pictures/s {stat(cps)}; detector {stat(cdet, " ms")}; CPU {stat(ccpu, " %")}')
say(f'  bridge: published/s {stat(bps)}; picture->published mean {stat(blat, " ms")}; dropped {bdrop}, lost {blost}')

# ---- player
say('')
say('REPLAY PLAYER (restamp_play)')
for ln in lines('play'):
    if 'done:' in ln:
        say('  ' + ln.split('done:')[1].strip())

# ---- monitor
mon = os.path.join(RUN, 'monitor')
if os.path.exists(os.path.join(mon, 'board.csv')):
    subprocess.run([sys.executable, os.path.join(HERE, 'monitor.py'), '--summary', mon], capture_output=True)
    with open(os.path.join(mon, 'board.csv')) as f:
        rows = list(csv.DictReader(f))
    say('')
    say('BOARD every 5 min: elapsed  temp  CPU(400 = all)  clock  throttled')
    mark = 0.0
    for r in rows:
        if float(r['elapsed_s']) >= mark:
            say(f"  {float(r['elapsed_s']) / 60:5.1f} min  {r['temp_c']:>5} C  {float(r['cpu_total_pct']):5.0f}  "
                f"{r['arm_mhz']:>5} MHz  {r['throttled']}")
            mark += 300
    hot = max(rows, key=lambda r: float(r['temp_c']))
    say(f"  hottest: {hot['temp_c']} C at {float(hot['elapsed_s']) / 60:.1f} min; throttled values seen: "
        f"{sorted({r['throttled'] for r in rows})}")
    with open(os.path.join(mon, 'summary.txt')) as f:
        say('')
        say('MONITOR SUMMARY')
        say('  ' + f.read().strip().replace('\n', '\n  '))

# ---- planner
name = os.path.basename(RUN)                                  # run_20261202_203326 (Pi local time)
t0 = datetime.strptime(name, 'run_%Y%m%d_%H%M%S').astimezone(timezone.utc)
t1 = datetime.fromtimestamp(os.path.getmtime(os.path.join(RUN, 'run.log')), timezone.utc)
res = None if not os.path.isdir(os.path.expanduser('~/pi_planning/results')) else subprocess.run([sys.executable, os.path.join(HERE, 'planner_timing.py'), os.path.expanduser('~/pi_planning/results'),
                      '--from', t0.strftime('%Y-%m-%dT%H:%M:%SZ'), '--to', t1.strftime('%Y-%m-%dT%H:%M:%SZ'), '--ref', REF],
                     capture_output=True, text=True)
say('')
say("MARWAN'S PLANNER (recurring plans; 100 ms slot)")
say('  ' + ((res.stdout + res.stderr).strip().replace('\n', '\n  ') if res else 'no ~/pi_planning/results here (run on the Pi)'))

text = '\n'.join(OUT)
print(text)
with open(os.path.join(RUN, 'analysis.txt'), 'w') as f:
    f.write(text + '\n')
