"""probe_packet.py -- ONE tiny grey picture + its stamp as ONE UDP datagram (cam_detect --probe-port -> led_probe.py).

WHY: the camera latency test needs EVERY picture the camera takes, each with its stamp, to find the first picture that
shows an LED switch. It does not need the whole picture: 80 x 60 grey pixels (4.8 kB) show where the LED is and how
bright it is. Sending the full 820 x 616 colour picture (1.5 MB) 30 times a second would itself load the Pi.

PACKET (little-endian): a 20-byte header, then the pixels
  magic      4 bytes  b'THB1'
  n          uint32   cam_detect's frame number (+1 for every frame the camera delivered; a gap = a lost datagram)
  stamp_ns   int64    the picture's stamp, CLOCK_REALTIME ns: exactly the stamp its detection packet carries
  w, h       uint16   size of the tiny picture
  pixels     w * h    grey levels 0..255, row by row (top row first)
No ROS, no OpenCV (numpy only). Tests: test_pi_camera.py.
"""
import struct

import numpy as np

MAGIC = b'THB1'
HEADER = struct.Struct('<4sIqHH')


def encode(n, stamp_ns, gray):
    """-> bytes. gray: a 2-D uint8 picture (h x w)."""
    g = np.ascontiguousarray(gray, dtype=np.uint8)
    if g.ndim != 2:
        raise ValueError(f'a grey picture (2-D) is needed, got shape {g.shape}')
    h, w = g.shape
    return HEADER.pack(MAGIC, int(n) & 0xFFFFFFFF, int(stamp_ns), w, h) + g.tobytes()


def decode(data):
    """bytes -> (n, stamp_ns, gray h x w uint8); ValueError if it is not a whole thumbnail packet."""
    if len(data) < HEADER.size:
        raise ValueError(f'{len(data)} bytes: shorter than the header')
    magic, n, stamp_ns, w, h = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError(f'not a thumbnail packet (starts with {magic!r})')
    if w == 0 or h == 0 or len(data) != HEADER.size + w * h:
        raise ValueError(f'{len(data)} bytes, but the header says {w} x {h} pixels')
    return n, stamp_ns, np.frombuffer(data, np.uint8, w * h, HEADER.size).reshape(h, w)
