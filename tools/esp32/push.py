#!/usr/bin/env python3
"""push.py -- wheel-speed scale from taped pushes, on the Pi, while the bridge runs (bash ~/calib/esp.sh start).

    python3 ~/calib/push.py 1.5        5 pushes over 1.5 m: Enter on the first mark, push, Enter on the second mark
    python3 ~/calib/push.py --list     every movement in the newest recording (nothing is written)

WHY NOT wheel_calib: it adds up |speed| all the time, so lifting the car back and lining it up count as distance, and a
short stop on the way ends the trial. Here only the encoder's own position ON the two marks counts (signed ticks: wiggling
forward and back cancels, a lost sample does no harm)."""
import glob
import math
import os
import statistics
import struct
import sys
import time

D = os.path.expanduser('~/ros2_ws/calib/esp')
M_PER_TICK = math.pi * 0.065 / (16384 * 8.27)              # Aly's vehicle_config.h: what the ESP32's speed is made with


def newest():
    f = glob.glob(D + '/*.raw')
    if not f:
        sys.exit('no recording in ' + D + ' -- first: bash ~/calib/esp.sh start')
    return max(f, key=os.path.getmtime)


class Ticks:
    """Reads a growing .raw recording -> [(time s, ticks, wheel valid, restarts)]"""

    def __init__(self, path):
        self.f = open(path, 'rb')
        self.f.read(9)
        self.rest = self.buf = b''
        self.rows, self.boots = [], 0

    def update(self):
        self.rest += self.f.read()
        i, out = 0, [self.buf]
        while i + 20 <= len(self.rest):
            n = struct.unpack_from('<I', self.rest, i + 16)[0]
            if i + 20 + n > len(self.rest):
                break
            out.append(self.rest[i + 20:i + 20 + n])
            i += 20 + n
        self.rest = self.rest[i:]
        b, j = b''.join(out), 0
        while True:                                         # one pair = data frame (54 bytes) + timing frame (42)
            k = b.find(b'\xa5\x5a\x01\x01', j)
            if k < 0 or k + 96 > len(b):
                self.buf = b[max(k, 0) if k >= 0 else max(len(b) - 3, 0):]
                return self.rows
            if b[k + 54:k + 57] != b'\xa5\x5a\x03' or b[k + 6:k + 8] != b[k + 58:k + 60]:
                j = k + 1
                continue
            t = struct.unpack_from('<Q', b, k + 62)[0] * 1e-6
            if self.rows and t < self.rows[-1][0]:
                self.boots += 1
            self.rows.append((t, struct.unpack_from('<i', b, k + 36)[0], bool(b[k + 4] & 2), self.boots))
            j = k + 96


def movements(rows, still_s=0.5, still_m=0.004):
    """[(start row, end row)] of everything between two still phases"""
    n, w, moving = len(rows), int(still_s * 100), []
    for i in range(0, n - w, 10):
        a = [r[1] for r in rows[i:i + w]]
        moving.append((i, (max(a) - min(a)) * M_PER_TICK > still_m or rows[i][3] != rows[i + w][3]))
    out, s = [], None
    for i, m in moving:
        if m and s is None:
            s = i
        elif not m and s is not None:
            out.append((s, i))
            s = None
    return out


def show_list():
    f = newest()
    rows = Ticks(f).update()
    if not rows:
        sys.exit('no wheel data in ' + f)
    t0 = rows[0][0]
    print(os.path.basename(f), f'{len(rows) / 100:.0f} s')
    print(' from s   to s   forward m   total moved m   bad samples')
    for a, b in movements(rows):
        q = rows[a:b + 1]
        net = (q[-1][1] - q[0][1]) * M_PER_TICK
        path = sum(abs(y[1] - x[1]) for x, y in zip(q, q[1:])) * M_PER_TICK
        if path > 0.1:
            print(f'{q[0][0] - t0:7.1f}{q[-1][0] - t0:7.1f}{net:+11.3f}{path:14.3f}{sum(not r[2] for r in q):12d}'
                  + ('   ESP32 RESTARTED' if q[0][3] != q[-1][3] else ''))


def here(tk):
    time.sleep(1.3)                                         # the bridge writes the file once a second
    rows = tk.update()
    if len(rows) < 30:
        sys.exit('no wheel data arrives -- is the bridge running? bash ~/calib/esp.sh start')
    q = rows[-20:]
    if (max(r[1] for r in q) - min(r[1] for r in q)) * M_PER_TICK > 0.003:
        print('   the car still moves -- hold it still')
        return here(tk)
    return rows[-1], len(rows)


def pushes(true_m, trials=5):
    f = newest()
    if time.time() - os.path.getmtime(f) > 5:
        sys.exit('the bridge is not running -- first: bash ~/calib/esp.sh start')
    tk, ks = Ticks(f), []
    print(f'{trials} pushes over {true_m:.3f} m. Rear wheels\' centre on the mark, car still, then Enter. Ctrl+C stops.')
    while len(ks) < trials:
        input(f'\nPush {len(ks) + 1}: car on the FIRST mark  -> Enter ')
        a, i = here(tk)
        input('        push to the SECOND mark, stop -> Enter ')
        b, j = here(tk)
        m = (b[1] - a[1]) * M_PER_TICK
        bad = sum(not r[2] for r in tk.rows[i:j])
        if b[3] != a[3] or m < 0.5 * true_m or m > 2 * true_m:
            print(f'   encoder {m:+.3f} m -> not counted ({"the ESP32 restarted" if b[3] != a[3] else "too far off"}), again')
            continue
        ks.append(true_m / m)
        print(f'   encoder {m:.3f} m -> k = {ks[-1]:.4f}   ({bad} bad samples)')
    k, spread = statistics.median(ks), max(ks) - min(ks)
    print(f'\nk = {k:.4f}, the {trials} pushes lie within {100 * spread / k:.1f} %')
    if spread / k > 0.03:
        print('NOT GOOD ENOUGH (more than 3 %): nothing written, do it again')
        return
    s = max(statistics.stdev(ks) / math.sqrt(trials), 0.01 / true_m)     # placing the car on the marks: ~1 cm
    out = D + '/ekf_speed_scale.yaml'
    with open(out, 'w', encoding='utf-8') as g:
        g.write('# Wheel-speed scale from push.py (taped pushes), v_true = k * v_measured\n'
                f'speed_scale: {k:.6f}\nspeed_scale_sigma: {s:.6f}\ntrials: {trials}\n'
                f"saved: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    print('GOOD. Written to', out)


if __name__ == '__main__':
    try:
        if sys.argv[1:] == ['--list']:
            show_list()
        elif len(sys.argv) == 2:
            pushes(float(sys.argv[1]))
        else:
            sys.exit(__doc__)
    except KeyboardInterrupt:
        print('\nstopped, nothing written')
