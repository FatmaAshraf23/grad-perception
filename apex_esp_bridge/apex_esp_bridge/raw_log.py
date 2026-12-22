"""raw_log.py -- record the ESP32's bytes exactly as they arrived, and play them back later. No ROS.

WHY RAW BYTES: everything can be repeated from them -- decoder, rules, axes, time stamps -- with a newer version of this
package too. 12 kB/s = 40 MB per hour. File: one line 'APEXESP1', then for every read: arrival on the Pi's
CLOCK_MONOTONIC_RAW [ns], (ROS clock - that clock) [ns], number of bytes, bytes."""
import struct

MAGIC = b'APEXESP1\n'
_HEAD = struct.Struct('<QqI')


class RawLog:

    def __init__(self, path):
        self.f = open(path, 'xb')                 # 'x': never overwrites an older recording
        self.f.write(MAGIC)
        self.next_flush = 0

    def write(self, raw_ns, ros_minus_raw_ns, data):
        self.f.write(_HEAD.pack(raw_ns, ros_minus_raw_ns, len(data)))
        self.f.write(data)
        if raw_ns >= self.next_flush:             # a pulled plug costs at most the last second
            self.f.flush()
            self.next_flush = raw_ns + 1_000_000_000

    def close(self):
        self.f.close()


def read_raw_log(path):
    """-> (raw_ns, ros_minus_raw_ns, bytes) for every read; stops quietly at a cut-off end."""
    with open(path, 'rb') as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f'{path}: not a raw ESP32 recording')
        while True:
            h = f.read(_HEAD.size)
            if len(h) < _HEAD.size:
                return
            raw_ns, diff, n = _HEAD.unpack(h)
            data = f.read(n)
            if len(data) < n:
                return
            yield raw_ns, diff, data
