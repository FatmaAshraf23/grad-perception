#!/usr/bin/env python3
"""cam_detect.py -- the car's camera + cone detector in ONE process on the Pi's HOST (Raspberry Pi OS), sending only
the boxes to ROS (decision 2026-11-08: the CSI camera needs picamera2, which is not in the ROS container).

  picture (stamped when TAKEN) -> detector (YOLO, CPU first) -> UDP 127.0.0.1:5600 -> camera_publisher detection_bridge
                                                                (in the container) -> /camera/detections + camera_info

Why one process for capture + YOLO, and only boxes over the link: a 640 x 480 picture is ~0.9 MB; sending pictures
through ROS on the Pi costs a core (perception CPU rule, 2026-10-03). The fusion only needs the boxes + the time the
picture was taken.
Newest picture wins: if the detector is slower than the camera, frames it cannot keep up with are SKIPPED (counted),
never queued -- an old picture's boxes are worth little at 5 m/s.

Usage (on the Pi host; the container's bridge listens on the same port):
  python3 cam_detect.py --source picamera2:820x616:10 --detector onnx:best_320.onnx:320:1 [--exposure-us 4000 --gain 4]
10 pictures/s on the car (decided 4 Dec): YOLO 320 needs ~77 ms per picture (1 thread), so at 10/s it checks EVERY
picture -- boxes 90 ms after the picture (p95 91), 0.81 core. At 30/s it skipped 17 pictures/s and was slower and
less steady (108 ms, p95 122) for 1.1 cores; 15/s was the worst (123 ms). Still > 1 check per LiDAR scan (7 Hz).
1 YOLO thread on the car (decided 4 Dec, README step 5): 2 threads need 2 free cores at once and slowed the control
loop's timing when the rest of the car keeps ~2 cores busy.
Laptop tests:
  python3 cam_detect.py --source folder:<pictures>:15 --detector ultralytics:best.pt --seconds 20
Stats every 5 s: pictures, skipped, detector ms (mean / p95), boxes, picture -> sent latency, CPU.

Latency test (--probe-port 5601, off by default): a tiny grey copy (80 x 60) of EVERY picture + its stamp also goes to
that UDP port, where led_probe.py records it while it blinks the Pi's green LED. It is sent from the camera's reader
thread, before the detector skips any frame, so the test sees every picture with exactly the stamp the fusion gets.
Costs ~1 ms per frame; if it fails, the camera keeps running (errors are counted in the log).
"""
import argparse
import os
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'camera_publisher'))     # the shared packet format (repo layout)
from camera_publisher import detection_packet as pkt   # noqa: E402
from detectors import make_detector, timed            # noqa: E402
from sources import make_source                       # noqa: E402


class ProbeSender:
    """--probe-port: a tiny grey copy of EVERY picture + its stamp -> UDP (the LED latency test, led_probe.py).
    Called by Latest's reader thread for every frame the camera delivers. Never raises: a broken test must not stop
    the camera (errors are only counted)."""

    def __init__(self, host='127.0.0.1', port=5601, size=(80, 60)):
        import cv2
        import probe_packet
        self.cv2, self.pp = cv2, probe_packet
        self.addr, self.size = (host, int(port)), (int(size[0]), int(size[1]))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.n = self.sent = self.errors = 0
        self.last_error = ''

    def __call__(self, f):
        n, self.n = self.n, self.n + 1
        try:
            img, cv2 = f.img, self.cv2
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
            small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)    # the mean of every block of pixels
            self.sock.sendto(self.pp.encode(n, f.stamp_ns, small), self.addr)
            self.sent += 1
        except Exception as e:      # noqa: BLE001 -- whatever goes wrong here, the camera must keep running
            self.errors += 1
            self.last_error = repr(e)

    def summary(self):
        return (f'probe: {self.sent} tiny pictures sent to {self.addr[0]}:{self.addr[1]}, {self.errors} errors'
                + (f' (last: {self.last_error})' if self.errors else ''))


class Latest:
    """a reader thread keeps only the NEWEST frame (so a slow detector never works on an old picture).
    on_frame(frame), if given, is called for EVERY frame in that thread (the latency probe)."""

    def __init__(self, src, on_frame=None):
        self.src, self.frame, self.n, self.done = src, None, 0, False
        self.on_frame = on_frame
        self.lock = threading.Condition()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        try:
            for f in self.src.frames():
                with self.lock:
                    self.frame, self.n = f, self.n + 1
                    self.lock.notify()
                if self.on_frame is not None:
                    self.on_frame(f)            # after the hand-over: the detector can start on f meanwhile
        finally:
            with self.lock:
                self.done = True
                self.lock.notify()

    def take(self, last_n, timeout=2.0):
        """-> (frame, n) newer than last_n, or (None, n) at the end / timeout"""
        with self.lock:
            end = time.monotonic() + timeout
            while self.n == last_n and not self.done:
                left = end - time.monotonic()
                if left <= 0:
                    break
                self.lock.wait(left)
            if self.n == last_n:
                return None, self.n
            return self.frame, self.n


def run(source, detector, host='127.0.0.1', port=5600, seconds=0.0, stats_every=5.0, log=print, max_pictures=0,
        probe=None):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lt = Latest(source, on_frame=probe)
    seq = last_n = 0
    t_start = t_stats = time.monotonic()
    cpu0 = time.process_time()
    st = dict(pics=0, skipped=0, det=[], lat=[], boxes=0)
    tot = dict(pics=0, skipped=0, boxes=0)
    log(f'camera: {source.name}; detector: {detector.name}; sending to {host}:{port}'
        + (f'; latency probe: a tiny copy of every picture to {probe.addr[0]}:{probe.addr[1]}' if probe else ''))
    while True:
        f, n = lt.take(last_n)
        if f is None:
            break
        st['skipped'] += n - last_n - 1
        last_n = n
        boxes, ms = timed(detector, f.img)
        h, w = f.img.shape[:2]
        sock.sendto(pkt.encode(seq, f.stamp_ns, w, h, boxes, ms, f'{source.name.split()[0]}+{detector.name}'),
                    (host, port))
        seq += 1
        st['pics'] += 1
        st['det'].append(ms)
        st['boxes'] += len(boxes)
        st['lat'].append((time.clock_gettime_ns(time.CLOCK_REALTIME) - f.stamp_ns) / 1e6)
        now = time.monotonic()
        if now - t_stats >= stats_every:
            d, la = sorted(st['det']), sorted(st['lat'])
            cpu = (time.process_time() - cpu0) / (now - t_stats) * 100.0
            log(f"{st['pics']} pictures ({st['pics'] / (now - t_stats):.1f}/s), skipped {st['skipped']}; detector "
                f"{sum(d) / len(d):.1f} ms mean, p95 {d[int(0.95 * (len(d) - 1))]:.1f}; boxes {st['boxes']}; picture -> "
                f"sent {sum(la) / len(la):.0f} ms mean, p95 {la[int(0.95 * (len(la) - 1))]:.0f}; CPU {cpu:.0f} % of one core"
                + (f'; probe {probe.sent} sent, {probe.errors} errors' if probe else ''))
            for k in tot:
                tot[k] += st[k]
            st = dict(pics=0, skipped=0, det=[], lat=[], boxes=0)
            t_stats, cpu0 = now, time.process_time()
        if (seconds and now - t_start >= seconds) or (max_pictures and seq >= max_pictures):
            break
    for k in tot:
        tot[k] += st[k]
    source.close()
    log(f"done: {tot['pics']} pictures sent, {tot['skipped']} skipped, {tot['boxes']} boxes")
    if probe:
        log(probe.summary())
    return tot


def main():
    ap = argparse.ArgumentParser(description='camera + cone detector on the Pi host -> UDP -> ROS detection_bridge')
    ap.add_argument('--source', default='picamera2:820x616:10',
                    help='picamera2[:WxH[:fps]] | folder:<path>[:fps] | video:<path>')
    ap.add_argument('--detector', default='none', help='none | onnx:<file>[:imgsz[:threads, default 2]] | ultralytics:<file>[:imgsz]')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=5600)
    ap.add_argument('--seconds', type=float, default=0.0, help='stop after (0 = never)')
    ap.add_argument('--exposure-us', type=int, default=4000, help='picamera2: fixed exposure (no auto exposure)')
    ap.add_argument('--gain', type=float, default=4.0, help='picamera2: fixed analogue gain')
    ap.add_argument('--stamp-offset-ms', type=float, default=0.0, help='picamera2: added to every stamp (latency_probe)')
    ap.add_argument('--loop', type=int, default=1, help='folder: play it this many times')
    ap.add_argument('--probe-port', type=int, default=0,
                    help='latency test: a tiny grey copy of EVERY picture + its stamp to this UDP port (led_probe.py '
                         'listens on 5601); 0 = off')
    ap.add_argument('--probe-host', default='127.0.0.1')
    ap.add_argument('--probe-size', default='80x60', help='the tiny picture, W x H')
    a = ap.parse_args()
    probe = (ProbeSender(a.probe_host, a.probe_port, tuple(int(v) for v in a.probe_size.split('x')))
             if a.probe_port else None)
    if a.source.startswith('picamera2'):
        parts = a.source.split(':')
        from sources import PiCamera
        size = tuple(int(v) for v in parts[1].split('x')) if len(parts) > 1 else (820, 616)
        src = PiCamera(size=size, fps=float(parts[2]) if len(parts) > 2 else 30.0, exposure_us=a.exposure_us,
                       gain=a.gain, stamp_offset_ns=int(a.stamp_offset_ms * 1e6))
    else:
        src = make_source(a.source, loop=a.loop)
    try:
        run(src, make_detector(a.detector, a.conf), a.host, a.port, a.seconds, probe=probe)
    except KeyboardInterrupt:
        src.close()
        if probe:
            print(probe.summary(), flush=True)


if __name__ == '__main__':
    main()
