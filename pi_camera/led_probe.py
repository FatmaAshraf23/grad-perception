#!/usr/bin/env python3
"""led_probe.py -- the camera latency test with the Pi's own green LED (no screen, no ROS). Runs on the Pi HOST.

WHAT: how late (or EARLY) the camera's picture stamps are, compared with the moment the picture shows. The fusion
places every cone box where the car was at its picture's stamp, so a stamp 30 ms off puts the boxes 15 cm wrong at
5 m/s. The result goes into cam_detect --stamp-offset-ms (or the fusion's camera_delay_s).

HOW (three pieces, all on the Pi's CLOCK_REALTIME, so no clock matching):
  cam_detect.py --probe-port 5601   the REAL camera program (with or without YOLO) also sends a tiny grey copy of
                                    EVERY picture + its stamp: exactly the stamps the fusion gets;
  led_flash.run (inside this one)   switches the green ACT LED at random moments, each switch timed to ~0.01 ms;
  this program                      records both and writes them in latency_probe's folder format.
The analysis runs afterwards (laptop or container): for every switch, the first picture that shows it gives
delay = its stamp - the switch time; STAMP OFFSET = median(delay) - half a frame interval.
    python3 -m sensor_fusion.latency_probe --analyze <folder>   (container: ros2 run sensor_fusion latency_probe ...)

SETUP: point the camera at the green LED from ~5 cm (blurry is fine; held by hand is fine: the analysis follows the
LED). Start cam_detect with --probe-port 5601 first, then, with the camera's Python (it has numpy + OpenCV):
  ~/camenv/bin/python led_probe.py [--seconds 75] [--port 5601] [--out ~/latency_tests] [--note idle]
Every 5 switches it prints whether the camera saw them (a quick check; the analysis decides).
Writes <out>/led_<time>/: frames.npz, flips.csv, detections.csv (empty), meta.json (latency_probe's format), plus
thumbs.npz (every tiny picture) and view.png (what the camera saw: LED on | LED off | the difference).
Which written level LIGHTS the LED is read from the pictures (the Pi 5's green LED lights when 0 is written).
Exit code: 0 = recorded and the quick check saw >= 10 switches; 2 = fewer; 3 = no pictures arrived.
"""
import argparse
import csv
import json
import os
import socket
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import led_flash as lf          # noqa: E402
import probe_packet as pp       # noqa: E402

REALTIME = time.CLOCK_REALTIME
GRID = (16, 12)                 # = sensor_fusion latency_analysis.GRID (cells across, down)

# what the analysis should do with this run (meta.json -> latency_probe --analyze):
#   follow: find the LED again for every switch (a hand-held camera moves); guard: pictures stamped up to 0.1 s
#   BEFORE a switch may already show it (an early stamp); interval median: frame drops do not bias T; gap_check: a
#   switch whose first picture follows a missing one is not counted.
ANALYSIS = dict(max_delay_s=0.3, min_jump=12.0, pre_s=0.25, guard_s=0.1, follow=True, interval='median',
                gap_check=True, polarity='auto')       # auto: the Pi 5's green LED lights when written 0 (2 Dec)


def say(text):
    print(f'{time.strftime("%H:%M:%S")} {text}', flush=True)


def cells_of(th, grid=GRID):
    """tiny picture -> the mean brightness of grid[0] x grid[1] cells, flattened (80 x 60: blocks of 5 x 5 pixels)"""
    h, w = th.shape
    gx, gy = grid
    if h % gy == 0 and w % gx == 0:
        return th.reshape(gy, h // gy, gx, w // gx).mean(axis=(1, 3), dtype=np.float32).ravel()
    import cv2
    return cv2.resize(th, grid, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


class Recorder:
    """receives the tiny pictures (UDP) in its own thread and keeps all of them"""

    def __init__(self, host='127.0.0.1', port=5601):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)   # a busy Pi may read late: big buffer
        self.sock.bind((host, port))
        self.sock.settimeout(0.2)
        self.lock = threading.Lock()
        self.n, self.stamp_ns, self.recv_ns, self.thumbs, self.cells = [], [], [], [], []
        self.bad = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.stop.is_set():
            try:
                data = self.sock.recv(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            t = time.clock_gettime_ns(REALTIME)
            try:
                n, s, th = pp.decode(data)
            except ValueError:
                self.bad += 1
                continue
            c = cells_of(th)
            with self.lock:
                self.n.append(n)
                self.stamp_ns.append(s)
                self.recv_ns.append(t)
                self.thumbs.append(th)
                self.cells.append(c)

    def count(self):
        with self.lock:
            return len(self.n)

    def snapshot(self):
        """-> stamps [s], cells (N, cells) of everything received so far"""
        with self.lock:
            return (np.array(self.stamp_ns, np.int64) / 1e9,
                    np.array(self.cells, np.float32).reshape(len(self.cells), -1))

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2.0)
        self.sock.close()


def quick_seen(stamps, cells, t, min_jump=12.0):
    """A rough LIVE check of one switch at t [s]: the cell that changed the most (either way: the LED may be wired
    so that writing 1 turns it OFF -- the Pi 5's green one is) between the pictures stamped 0.30 .. 0.05 s before
    and 0.10 .. 0.30 s after the switch (clear of any stamp offset).
    -> (seen, cell index, change in grey levels: + = brighter after the switch), or None if too few pictures."""
    before = cells[(stamps > t - 0.30) & (stamps <= t - 0.05)]
    after = cells[(stamps > t + 0.10) & (stamps <= t + 0.30)]
    if len(before) < 2 or len(after) < 2:
        return None
    move = np.median(after, axis=0) - np.median(before, axis=0)
    j = int(np.argmax(np.abs(move)))
    return bool(abs(move[j]) >= min_jump), j, float(move[j])


def lit_level(quick, flips):
    """from the live checks: which written level LIGHTS the LED (1 normally, 0 on the Pi 5) -> 1, 0 or None"""
    votes = [(lev == 1) == (q[2] > 0) for q, (_, lev, _, _, _) in zip(quick, flips) if q and q[0]]
    if not votes:
        return None
    return 1 if sum(votes) * 2 >= len(votes) else 0


def where(cell, grid=GRID):
    """cell index -> 'x 53 %, y 46 %' (the cell's centre; 0 % = left / top of the picture)"""
    gx, gy = grid
    return f'x {(cell % gx + 0.5) / gx * 100:.0f} %, y {(cell // gx + 0.5) / gy * 100:.0f} %'


def save_view(path, stamps, thumbs, flips):
    """view.png: the median tiny picture with the LED ON | with it OFF | the difference (4 x enlarged, LED marked).
    Which written level lights the LED is read from the pictures (the brighter median). Shows how the camera was
    aimed. -> the path written, or None"""
    w1, w0 = [], []
    for k, (_, level, t_ns, _, _) in enumerate(flips):
        t0 = t_ns / 1e9 + 0.10
        t1 = flips[k + 1][2] / 1e9 - 0.05 if k + 1 < len(flips) else t0 + 0.4
        idx = np.nonzero((stamps > t0) & (stamps <= t1))[0]
        (w1 if level == 1 else w0).append(idx)
    if not w1 or not w0 or not sum(map(len, w1)) or not sum(map(len, w0)):
        return None
    img_w1 = np.median(thumbs[np.concatenate(w1)], axis=0)
    img_w0 = np.median(thumbs[np.concatenate(w0)], axis=0)
    d = img_w1 - img_w0
    k = np.unravel_index(int(np.argmax(np.abs(d))), d.shape)
    img_on, img_off = (img_w1, img_w0) if d[k] >= 0 else (img_w0, img_w1)
    diff = np.clip(img_on - img_off, 0, None)
    scaled = diff * (255.0 / max(float(diff.max()), 1.0))
    strip = np.hstack([img_on, img_off, scaled]).astype(np.uint8)
    big = np.kron(strip, np.ones((4, 4), np.uint8))
    h, w = img_on.shape
    try:
        import cv2
    except ImportError:                                    # no OpenCV: a plain grey PGM picture
        path = os.path.splitext(path)[0] + '.pgm'
        with open(path, 'wb') as f:
            f.write(f'P5 {big.shape[1]} {big.shape[0]} 255\n'.encode() + big.tobytes())
        return path
    out = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    y, x = np.unravel_index(int(np.argmax(diff)), diff.shape)
    lit = 1 if img_on is img_w1 else 0
    for k, label in enumerate((f'LED on (written {lit})', f'LED off (written {1 - lit})', 'difference (= the LED)')):
        cv2.putText(out, label, (k * w * 4 + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.circle(out, (k * w * 4 + x * 4 + 2, y * 4 + 2), 14, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, out)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=75.0, help='how long the LED blinks')
    ap.add_argument('--port', type=int, default=5601, help='where cam_detect --probe-port sends the tiny pictures')
    ap.add_argument('--out', default='~/latency_tests')
    ap.add_argument('--led', default='ACT', help='LED name in /sys/class/leds (ACT = the green one)')
    ap.add_argument('--min-gap', type=float, default=0.9)
    ap.add_argument('--max-gap', type=float, default=1.5)
    ap.add_argument('--max-window-ms', type=float, default=1.0)
    ap.add_argument('--wait', type=float, default=15.0, help='max seconds to wait for the first pictures')
    ap.add_argument('--note', default='', help='saved in meta.json, e.g. "idle" or "under load"')
    ap.add_argument('--virtual', help='a fake LED folder (tests)')
    a = ap.parse_args(argv)

    rec = Recorder('127.0.0.1', a.port)
    say(f'waiting for the tiny pictures on UDP {a.port} (cam_detect.py ... --probe-port {a.port}) ...')
    t_wait = time.monotonic() + a.wait
    while rec.count() < 10 and time.monotonic() < t_wait:
        time.sleep(0.1)
    if rec.count() < 10:
        say(f'STOP: {rec.count()} pictures in {a.wait:.0f} s -- is cam_detect running with --probe-port {a.port}?')
        rec.close()
        return 3
    st, _ = rec.snapshot()
    say(f'pictures arrive, one every {np.median(np.diff(st)) * 1000:.1f} ms. Blinking the LED for {a.seconds:.0f} s '
        f'-- keep the camera pointed at it')

    try:
        led = lf.Led(a.virtual or os.path.join('/sys/class/leds', a.led))
    except PermissionError as e:
        say(f'STOP: cannot switch the LED ({e}) -- is this user in the group of its brightness file (groups)?')
        rec.close()
        return 1
    folder = os.path.join(os.path.expanduser(a.out), time.strftime('led_%Y%m%d_%H%M%S'))
    os.makedirs(folder, exist_ok=True)
    flips, quick = [], []                   # flips: (n, level, switch time ns, write window ns, ok)
    last_count = [rec.count(), time.monotonic()]

    def check_due(final=False):
        """quick-check every switch whose pictures are in (0.35 s after it); a status line every 5 switches"""
        now = time.clock_gettime_ns(REALTIME) / 1e9
        snap = None
        while len(quick) < len(flips) and (final or flips[len(quick)][2] / 1e9 + 0.35 < now):
            if snap is None:
                snap = rec.snapshot()
            n, level, t_ns, _, _ = flips[len(quick)]
            quick.append(quick_seen(snap[0], snap[1], t_ns / 1e9, ANALYSIS['min_jump']))
            if len(quick) % 5 == 0 or (final and len(quick) == len(flips)):
                k0 = (len(quick) - 1) // 5 * 5
                part = quick[k0:]
                seen = [q for q in part if q and q[0]]
                cnt = rec.count()
                rate = (cnt - last_count[0]) / max(time.monotonic() - last_count[1], 1e-3)
                last_count[:] = [cnt, time.monotonic()]
                text = f'switches {k0 + 1}-{len(quick)}: the camera saw {len(seen)} of {len(part)}'
                if seen:
                    best = max(seen, key=lambda q: abs(q[2]))
                    lit = lit_level(quick, flips)
                    text += (f' (LED at {where(best[1])}, change {abs(best[2]):.0f} grey levels'
                             + (f'; it lights when written {lit})' if lit is not None else ')'))
                else:
                    text += ' -- point the camera straight at the green LED'
                say(text + f'; pictures {rate:.0f}/s' + ('' if rate > 5 else ' -- WARNING: pictures stopped?'))

    def on_flip(n, level, t_ns, w_ns, ok):
        flips.append((n, level, t_ns, w_ns, ok))
        check_due()

    try:
        n_sw, bad, summary = lf.run(led, a.seconds, a.min_gap, a.max_gap, udp=None, max_window_ms=a.max_window_ms,
                                    out=lambda _: None, on_flip=on_flip)
    finally:
        say(led.restore())
    time.sleep(0.5)                                        # the last switch's pictures
    check_due(final=True)
    rec.close()

    with rec.lock:
        order = np.argsort(np.array(rec.stamp_ns, np.int64), kind='stable')
        n_arr = np.array(rec.n, np.int64)[order]
        stamp_ns = np.array(rec.stamp_ns, np.int64)[order]
        recv_ns = np.array(rec.recv_ns, np.int64)[order]
        thumbs = np.array(rec.thumbs, np.uint8)[order]
        cells = np.array(rec.cells, np.float32).reshape(len(order), -1)[order]
    stamps = stamp_ns / 1e9
    T = float(np.median(np.diff(stamps))) if len(stamps) > 1 else float('nan')
    lost = int(n_arr.max() - n_arr.min() + 1 - len(np.unique(n_arr))) if len(n_arr) else 0
    gaps = int(np.sum(np.diff(stamps) > 1.5 * T)) if len(stamps) > 1 else 0
    n_seen = sum(1 for q in quick if q and q[0])

    np.savez_compressed(os.path.join(folder, 'thumbs.npz'), n=n_arr, stamp_ns=stamp_ns, recv_ns=recv_ns,
                        thumbs=thumbs)
    np.savez_compressed(os.path.join(folder, 'frames.npz'), stamps=stamps, recv=recv_ns / 1e9,
                        cells=cells.astype(np.float16), dup=np.zeros(len(stamps), bool))
    with open(os.path.join(folder, 'flips.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n', 'level', 't_flasher', 't_arrival', 't_switch', 'measured', 'window_ms', 'ok'])
        for n, level, t_ns, w_ns, ok in flips:                 # one clock: flasher time = arrival = switch time
            t = f'{t_ns / 1e9:.6f}'
            w.writerow([n, level, t, t, t, int(ok), f'{w_ns / 1e6:.3f}', int(ok)])
    with open(os.path.join(folder, 'detections.csv'), 'w', newline='') as f:
        csv.writer(f).writerow(['stamp', 'received', 'latency_ms'])
    meta = dict(reason='done', mode='led', note=a.note, created=time.strftime('%Y-%m-%d %H:%M:%S'),
                measure_from=0, measure_to=len(flips), flips=len(flips), unusable=int(bad),
                seconds=a.seconds, min_gap=a.min_gap, max_gap=a.max_gap, max_window_ms=a.max_window_ms,
                led=a.virtual or a.led, port=a.port, pictures=len(stamps), frame_interval_ms=T * 1000,
                lost_datagrams=lost, frame_gaps=gaps, bad_datagrams=rec.bad, quick_seen=n_seen,
                lit_when_written=lit_level(quick, flips),
                thumb_size=list(thumbs.shape[2:0:-1]) if len(thumbs) else [], **ANALYSIS)
    with open(os.path.join(folder, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    view = save_view(os.path.join(folder, 'view.png'), stamps, thumbs.astype(np.float32), flips) \
        if len(thumbs) else None
    say(f'recorded {len(stamps)} pictures (one every {T * 1000:.1f} ms; {lost} lost on the way, {gaps} gaps in the '
        f'camera stamps), {len(flips)} switches ({bad} unusable: the Pi paused during the switch); quick check: the '
        f'camera saw {n_seen} of {len(flips)}')
    say(f'folder: {folder}' + (f'  (view: {os.path.basename(view)})' if view else ''))
    say(f'analyse: python3 -m sensor_fusion.latency_probe --analyze {folder}')
    return 0 if n_seen >= 10 else 2


if __name__ == '__main__':
    sys.exit(main())
