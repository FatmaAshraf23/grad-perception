#!/usr/bin/env python3
"""led_flash.py -- switch the Pi's green ACT LED on / off at random moments for the camera latency test
(led_probe.py imports run() from here; on its own this script is the LED check: python3 led_flash.py --seconds 20).
Runs on the Pi HOST. No sudo needed: the LED's brightness file belongs to the group `input` (rw), which the Pi user
is in.

WHY an LED instead of flash_window's screen: an LED switches within microseconds (a screen adds 10-30 ms of drawing
and refresh to the result), and the Pi switches it itself, so the switch time is on the SAME clock as the camera's
picture stamps (CLOCK_REALTIME; the host and the ROS container share the kernel): no clock matching needed.

The ACT LED is driven straight from a BCM2712 pin (gpiochip11 "2712_STAT_LED", checked 2 Dec -- not a slow I2C
expander), so it changes INSIDE the write to its brightness file. Every switch is timed as the middle of
[clock just before the write, clock just after it]. If that window is longer than --max-window-ms, this script was
paused by the scheduler during the write (a busy Pi): the switch still happens but is marked unusable (ok 0), so a
busy Pi cannot make the switch times wrong -- it can only cost switches.

Every switch is printed AND sent as one UDP datagram to --udp (default 127.0.0.1:5602, for any listener):
    FLIP <n> <level written: 1 / 0> <switch time, CLOCK_REALTIME s> <window ms> <ok 1/0>
Which level LIGHTS the LED depends on the board: the Pi 5's green ACT LED lights when 0 is written (seen in the
camera pictures, 2 Dec); led_probe's analysis works that out from the pictures by itself.
Start: writing 0 to the brightness removes the LED's normal trigger (it shows SD-card activity, "mmc0"). Giving it
back needs root: at the end the script tries; without root it prints the command (a reboot also restores it).

  python3 led_flash.py [--seconds 150] [--min-gap 0.9] [--max-gap 1.5] [--led ACT] [--udp 127.0.0.1:5602]
                       [--max-window-ms 1.0] [--virtual DIR]      (--virtual DIR: a fake LED folder, for tests)
"""
import argparse
import os
import random
import socket
import sys
import time

REALTIME = time.CLOCK_REALTIME


def active_trigger(text):
    """'none [mmc0] timer' -> 'mmc0' (None if no [..])."""
    for word in text.split():
        if word.startswith('[') and word.endswith(']'):
            return word[1:-1]
    return None


class Led:
    """the brightness file of one LED; switch(level) -> (switch time ns, window ns)."""

    def __init__(self, folder):
        self.folder = folder
        with open(os.path.join(folder, 'trigger')) as f:
            self.trigger_before = active_trigger(f.read())
        self.fd = os.open(os.path.join(folder, 'brightness'), os.O_WRONLY)

    def switch(self, level):
        data = b'1' if level else b'0'
        t0 = time.clock_gettime_ns(REALTIME)
        os.pwrite(self.fd, data, 0)                  # sysfs attribute: always written at offset 0
        t1 = time.clock_gettime_ns(REALTIME)
        return (t0 + t1) // 2, t1 - t0

    def restore(self):
        """0 written (as before the test), then the old trigger back if we may (root) -> message for the user."""
        try:
            os.pwrite(self.fd, b'0', 0)
        except OSError:
            pass
        os.close(self.fd)
        if not self.trigger_before or self.trigger_before == 'none':
            return '0 written to the LED (it had no trigger before)'
        try:
            with open(os.path.join(self.folder, 'trigger'), 'w') as f:
                f.write(self.trigger_before)
            return f'LED trigger restored: {self.trigger_before}'
        except OSError:
            return (f'LED left OFF without its trigger. To give it back its normal job: '
                    f'echo {self.trigger_before} | sudo tee {os.path.join(self.folder, "trigger")}  (or reboot)')


def run(led, seconds=150.0, min_gap=0.9, max_gap=1.5, udp=('127.0.0.1', 5602), max_window_ms=1.0,
        out=print, rng=None, sleep=time.sleep, on_flip=None):
    """Switch for `seconds`. Every switch: one FLIP line to out() and to udp (udp=None: no sending), and
    on_flip(n, level, t_ns, window_ns, ok) if given (led_probe.py records the switches this way).
    -> (switches, unusable, summary text)"""
    rng = rng or random.Random()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if udp else None
    led.switch(0)                                     # removes the trigger (SD activity); 0 = lit on the Pi 5
    sleep(1.0)
    n, level, windows, bad = 0, 1, [], 0
    t_end = time.monotonic() + seconds
    try:
        while time.monotonic() < t_end:
            t_ns, w_ns = led.switch(level)
            ok = w_ns <= max_window_ms * 1e6
            bad += not ok
            windows.append(w_ns / 1e6)
            line = f'FLIP {n} {level} {t_ns / 1e9:.6f} {w_ns / 1e6:.3f} {int(ok)}'
            if sock is not None:
                sock.sendto(line.encode(), udp)
            if on_flip is not None:
                on_flip(n, level, t_ns, w_ns, ok)
            out(line)
            n, level = n + 1, 1 - level
            sleep(rng.uniform(min_gap, max_gap))
    except KeyboardInterrupt:
        pass
    w = sorted(windows)
    summary = (f'{n} switches; write window median {w[len(w) // 2]:.3f} ms, max {w[-1]:.3f} ms; '
               f'unusable (window > {max_window_ms} ms): {bad}' if w else 'no switches')
    return n, bad, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=150.0)
    ap.add_argument('--min-gap', type=float, default=0.9)
    ap.add_argument('--max-gap', type=float, default=1.5)
    ap.add_argument('--led', default='ACT', help='LED name in /sys/class/leds (ACT = the green one)')
    ap.add_argument('--udp', default='127.0.0.1:5602', help='where latency_probe listens')
    ap.add_argument('--max-window-ms', type=float, default=1.0)
    ap.add_argument('--virtual', help='a folder with fake brightness + trigger files (tests)')
    a = ap.parse_args(argv)
    host, port = a.udp.rsplit(':', 1)
    folder = a.virtual or os.path.join('/sys/class/leds', a.led)
    try:
        led = Led(folder)
    except PermissionError:
        print(f'no permission to write {folder}/brightness -- is this user in the group of that file '
              f'(ls -l {folder}/brightness; groups)?', file=sys.stderr)
        return 1
    print(f'LED {folder}: trigger before = {led.trigger_before}; switching for {a.seconds:.0f} s, gaps '
          f'{a.min_gap}-{a.max_gap} s; sending to {host}:{port}', flush=True)
    try:
        n, bad, summary = run(led, a.seconds, a.min_gap, a.max_gap, (host, int(port)), a.max_window_ms,
                              out=lambda s: print(s, flush=True))
    finally:
        print(led.restore(), flush=True)
    print(summary, flush=True)
    return 0 if n and bad < n else 2


if __name__ == '__main__':
    sys.exit(main())
