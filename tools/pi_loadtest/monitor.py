#!/usr/bin/env python3
"""monitor.py -- what the Pi is doing during the load test, every PERIOD seconds (default 5).

  python3 monitor.py --out DIR [--period 5] [--seconds 0]     record until Ctrl+C / SIGTERM (or --seconds)
  python3 monitor.py --summary DIR                             -> DIR/summary.txt (also printed)

Files in DIR:
  board.csv     time, elapsed_s, temp_c, throttled, arm_mhz, load1, cpu_total_pct, mem_used_mb
                cpu_total_pct: 100 = one core busy, 400 = all four cores busy
  procs.csv     time, elapsed_s, label, pid, cpu_pct, rss_mb, threads
                cpu_pct = % of ONE core used in the last PERIOD (so 100 = one full core)
  cmdlines.txt  pid, label, full command line (first time each process is seen)

WHY /proc and not `ps`: ps's %CPU is the average over the process's whole life; we want each 5-s slice, so
we read each process's CPU-time counter (utime + stime in /proc/<pid>/stat) and take the difference.
Docker containers share the Pi's kernel, so their processes are visible here too.
Label = a ROS node's executable (+ [its __node name] if different), a Python script's file name, a
`python -m` module, `ros2 launch <file>`, or else the program's name.
"""
import argparse
import csv
import os
import signal
import subprocess
import time
from collections import defaultdict

HZ = os.sysconf('SC_CLK_TCK')
PAGE_MB = os.sysconf('SC_PAGE_SIZE') / 1e6
WRAPPERS = ('bash', 'sh', 'env', 'nohup', 'timeout', 'setsid', 'exec')


def label_of(cmd):
    parts = cmd.split()
    if not parts:
        return None
    node = next((p.split(':=', 1)[1] for p in parts if p.startswith('__node:=')), None)
    i, n = 0, len(parts)
    while i < n:
        p, b = parts[i], os.path.basename(parts[i])
        if b.startswith('python') or b in WRAPPERS:
            i += 1
        elif p == '-m' and i + 1 < n:
            return parts[i + 1] + (f'[{node}]' if node else '')
        elif p == '-c':
            return 'python -c'
        elif p in ('-s', '-k') and i + 1 < n:          # timeout -s INT -k 60
            i += 2
        elif p.startswith('-') or '=' in p or p.replace('.', '', 1).isdigit():
            i += 1
        else:
            break
    if i >= n:
        return os.path.basename(parts[0])
    base = os.path.basename(parts[i])
    if base == 'ros2':
        rest = [p for p in parts[i + 1:i + 4] if not p.startswith('-')]
        if rest[:1] == ['launch'] and len(rest) >= 3:
            return f'ros2 launch {rest[2]}'
        return 'ros2 ' + ' '.join(rest[:2])
    return f'{base}[{node}]' if node and node != base else base


def read_procs():
    out = {}
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            with open(f'/proc/{pid}/stat') as f:
                st = f.read()
            rest = st[st.rfind(')') + 2:].split()   # the name may contain spaces: cut after the last ')'
            ticks = int(rest[11]) + int(rest[12])    # utime + stime (fields 14, 15)
            threads, rss = int(rest[17]), int(rest[21])
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode(errors='replace').strip()
        except (OSError, IndexError, ValueError):
            continue
        if cmd:                                      # kernel threads have no command line
            out[int(pid)] = (ticks, threads, rss, cmd)
    return out


def cpu_times():
    with open('/proc/stat') as f:
        v = [int(x) for x in f.readline().split()[1:9]]
    return sum(v), v[3] + v[4]                       # total, idle + iowait


def vcgencmd(*args):
    try:
        return subprocess.run(['vcgencmd', *args], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def board(prev_cpu, ncores):
    try:
        with open('/sys/class/thermal/thermal_zone0/temp') as f:
            temp = int(f.read()) / 1000
    except (OSError, ValueError):
        temp = float('nan')
    thr = vcgencmd('get_throttled').split('=')[-1] or 'n/a'
    clk = vcgencmd('measure_clock', 'arm').split('=')[-1]
    mhz = int(clk) / 1e6 if clk.isdigit() else float('nan')
    cpu = cpu_times()
    dt, di = cpu[0] - prev_cpu[0], cpu[1] - prev_cpu[1]
    total = 100.0 * ncores * (dt - di) / dt if dt > 0 else 0.0
    mem = {}
    with open('/proc/meminfo') as f:
        for line in f:
            k, v = line.split(':', 1)
            mem[k] = int(v.split()[0])
    used = (mem['MemTotal'] - mem.get('MemAvailable', mem['MemFree'])) / 1024
    mhz = round(mhz) if mhz == mhz else 'nan'          # nan == nan is False: no reading -> 'nan'
    return cpu, [round(temp, 1), thr, mhz, round(os.getloadavg()[0], 2), round(total, 1), round(used)]


def record(out, period, seconds):
    os.makedirs(out, exist_ok=True)
    stop = {'now': False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *a: stop.update(now=True))
    ncores = os.cpu_count() or 4
    seen = set()
    with open(os.path.join(out, 'board.csv'), 'w', newline='') as fb, \
            open(os.path.join(out, 'procs.csv'), 'w', newline='') as fp, \
            open(os.path.join(out, 'cmdlines.txt'), 'w') as fc:
        bw, pw = csv.writer(fb), csv.writer(fp)
        bw.writerow(['time', 'elapsed_s', 'temp_c', 'throttled', 'arm_mhz', 'load1', 'cpu_total_pct', 'mem_used_mb'])
        pw.writerow(['time', 'elapsed_s', 'label', 'pid', 'cpu_pct', 'rss_mb', 'threads'])
        prev, prev_cpu = read_procs(), cpu_times()
        t0 = prev_t = time.monotonic()
        while not stop['now']:
            while not stop['now'] and time.monotonic() < prev_t + period:
                time.sleep(0.2)
            if stop['now']:
                break
            now = time.monotonic()
            dt = now - prev_t
            cur = read_procs()
            wall, el = time.strftime('%H:%M:%S'), round(now - t0, 1)
            for pid, (ticks, threads, rss, cmd) in cur.items():
                lab = label_of(cmd)
                if pid not in seen:
                    seen.add(pid)
                    fc.write(f'{pid}\t{lab}\t{cmd}\n')
                if pid not in prev or prev[pid][3] != cmd:
                    continue
                pct = 100.0 * (ticks - prev[pid][0]) / HZ / dt
                if pct >= 0.05:                      # idle processes are left out (counted as 0 in the summary)
                    pw.writerow([wall, el, lab, pid, round(pct, 2), round(rss * PAGE_MB, 1), threads])
            prev_cpu, brow = board(prev_cpu, ncores)
            bw.writerow([wall, el] + brow)
            for f in (fb, fp, fc):
                f.flush()
            prev, prev_t = cur, now
            if seconds and el >= seconds:
                break


def pctl(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def summary(out, top=25):
    with open(os.path.join(out, 'board.csv')) as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    if n == 0:
        return 'no samples'
    temp = [float(r['temp_c']) for r in rows]
    tot = [float(r['cpu_total_pct']) for r in rows]
    mhz = [float(r['arm_mhz']) for r in rows if r['arm_mhz'] != 'nan']
    per = defaultdict(lambda: defaultdict(float))
    with open(os.path.join(out, 'procs.csv')) as f:
        for r in csv.DictReader(f):
            per[r['label']][r['elapsed_s']] += float(r['cpu_pct'])
    secs = float(rows[-1]['elapsed_s'])
    L = [f'samples: {n} over {secs / 60:.1f} min ({rows[0]["time"]} - {rows[-1]["time"]})',
         f'throttled values seen: {sorted({r["throttled"] for r in rows})}   (0x0 = never)',
         f'temperature: start {temp[0]:.1f} C, max {max(temp):.1f} C, end {temp[-1]:.1f} C',
         f'CPU clock: min {min(mhz) if mhz else float("nan"):.0f} MHz, median {pctl(mhz, 0.5) if mhz else float("nan"):.0f} MHz',
         f'whole board CPU (100 = one core, 400 = all four): mean {sum(tot) / n:.0f}, p95 {pctl(tot, 0.95):.0f}, '
         f'max {max(tot):.0f}',
         f'memory used: max {max(float(r["mem_used_mb"]) for r in rows):.0f} MB',
         '',
         f'{"program (label)":46s} {"mean":>6s} {"p95":>6s} {"max":>6s}   (% of ONE core; mean over all samples)']
    ranked = sorted(per.items(), key=lambda kv: -sum(kv[1].values()))
    rest = 0.0
    for k, (lab, d) in enumerate(ranked):
        vals = list(d.values()) + [0.0] * max(0, n - len(d))
        if k < top:
            L.append(f'{lab[:46]:46s} {sum(vals) / n:6.1f} {pctl(vals, 0.95):6.1f} {max(vals):6.1f}')
        else:
            rest += sum(vals) / n
    if rest:
        L.append(f'{"(all other programs)":46s} {rest:6.1f}')
    text = '\n'.join(L)
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write(text + '\n')
    return text


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', help='folder to record into')
    ap.add_argument('--period', type=float, default=5.0)
    ap.add_argument('--seconds', type=float, default=0.0, help='stop after this long (0 = until Ctrl+C)')
    ap.add_argument('--summary', metavar='DIR', help='summarise a recorded folder')
    a = ap.parse_args()
    if a.summary:
        print(summary(a.summary))
    elif a.out:
        record(a.out, a.period, a.seconds)
    else:
        ap.error('give --out DIR or --summary DIR')
