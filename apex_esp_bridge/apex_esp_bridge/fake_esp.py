"""fake_esp.py -- a pretend ESP32 for tests without the car: plays a recording into a port that looks like the real one.

    ros2 run apex_esp_bridge fake_esp <recording.raw> --link /tmp/fake_esp [--loop]
    ros2 run apex_esp_bridge esp_bridge --ros-args -p port:=/tmp/fake_esp

The port is a pseudo terminal (what a terminal window uses): the bridge opens and reads it exactly like the USB port.
Nobody reading = the bytes are lost, like on the real cable.
"""
import argparse
import os
import time
import tty

from apex_esp_bridge.raw_log import read_raw_log


class FakeEsp:

    def __init__(self, link=None):
        self.link = link
        self.plug_in()

    def plug_in(self):
        self.master, self.slave = os.openpty()
        tty.setraw(self.slave)
        os.set_blocking(self.master, False)
        self.path = os.ttyname(self.slave)
        if self.link:
            tmp = self.link + '.new'
            if os.path.lexists(tmp):
                os.remove(tmp)
            os.symlink(self.path, tmp)
            os.replace(tmp, self.link)

    def send(self, data):
        try:
            os.write(self.master, data)
        except BlockingIOError:                   # nobody reads and the buffer is full
            pass

    def unplug(self):
        if self.link and os.path.lexists(self.link):
            os.remove(self.link)
        for fd in (self.master, self.slave):
            os.close(fd)


def play(esp, records, speed=1.0, t0=None):
    """Sends every read of a recording at its time. records: (raw_ns, _, bytes)"""
    first = None
    start = time.monotonic() if t0 is None else t0
    for raw, _, data in records:
        first = raw if first is None else first
        wait = start + (raw - first) * 1e-9 / speed - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        esp.send(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording')
    ap.add_argument('--link', default='/tmp/fake_esp', help='fixed name for the port')
    ap.add_argument('--loop', action='store_true', help='play it again and again (= an ESP32 restart each time)')
    ap.add_argument('--delay', type=float, default=2.0, help='seconds before the first byte')
    a = ap.parse_args()
    esp = FakeEsp(a.link)
    print(f'pretend ESP32 on {a.link} -> {esp.path}', flush=True)
    time.sleep(a.delay)
    try:
        while True:
            play(esp, read_raw_log(a.recording))
            print('end of the recording', flush=True)
            if not a.loop:
                break
        time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    esp.unplug()


if __name__ == '__main__':
    main()
