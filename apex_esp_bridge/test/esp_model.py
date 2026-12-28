"""esp_model.py -- a pretend ESP32 that ANSWERS commands (firmware profile 12), for tests without the car.

Model:     our own short copy of the protocol rules, with a car that simply does what it is told.
Firmware:  the real firmware compiled for the PC (a library made from the embedded sketch; path in APEX_FW_LIB).
Both: step(us), put(bytes), get() -> bytes, speed, armed, wheel_ok, boot(number).
"""
import ctypes
import os
import shutil
import struct
import tempfile

from apex_esp_bridge import frames as fr

INSTALL, ARM, SET, REVOKE = 1, 2, 3, 5


class Model:
    real = False

    def __init__(self, boot=42, profile=12):
        self.profile, self.speed, self.pos, self.wheel_ok, self.intent = profile, 0.0, 0.0, True, 0
        self.answers = True                       # False: it takes commands but says nothing about them
        self.boot(boot)

    def boot(self, number):
        self.no, self.t, self.out, self.inp = number, 20_000, b'', b''
        self.seq = self.session = self.response = self.held = self.reports = self.pairs = 0
        self.code, self.installed, self.armed, self.timed_out, self.steer, self.accel = 0, False, False, False, 0.0, 0.0
        self.last_valid = self.extra = 0

    def put(self, data):
        self.inp += data
        while len(self.inp) >= 64:
            f, self.inp = self.inp[:64], self.inp[64:]
            assert f[:4] == b'\xa5\x5a\x10\x01' and fr.crc16(f[2:62]) == struct.unpack_from('<H', f, 62)[0]
            action, boot, seq, session, epoch, cid, intent, _, _, steer, accel = struct.unpack_from('<B3x6I2Q2f', f, 4)
            self.code = fr.CODES.index(self._take(action, boot, seq, session, cid, steer, accel, intent))
            self.response = cid
            self.extra += 50
            self._output()
            self._status()

    def _take(self, action, boot, seq, session, cid, steer, accel, intent):
        if boot != self.no:
            return 'BadBoot'
        if self.seq and seq <= self.seq:
            return 'Replay'
        self.seq = seq
        if action == INSTALL:
            if session <= self.session:
                return 'BadContext'
            self.session, self.installed, self.held = session, True, 0
            return 'Installed'
        if not self.installed or session != self.session:
            return 'BadContext'
        if action == REVOKE:
            self.armed = self.installed = False
            self.steer = self.accel = 0.0
            return 'Revoked'
        if action == ARM:
            if self.armed:
                return 'BadValue'
            self.armed, self.timed_out = True, False
        elif not self.armed:
            return 'NotArmed'
        elif self.timed_out:
            return 'Expired'
        elif abs(steer) > 0.3316126 or abs(accel) > 3 or intent != self.intent:
            return 'BadValue'
        else:
            self.steer, self.accel = steer, accel
        self.held, self.last_valid = cid, self.t
        return 'Applied'

    def step(self, us):
        t0, self.t, self.extra = self.t, self.t + us, 0
        if self.armed and not self.timed_out and self.t - self.last_valid >= 100_000:
            self.timed_out, self.accel = True, -3.0
        a = self.accel if self.armed else -1.0
        self.speed = max(0.0, self.speed + a * us * 1e-6)
        self.pos += self.speed * us * 1e-6
        if self.timed_out and self.speed == 0:
            self.armed = self.timed_out = False
        if self.t // 10_000 != t0 // 10_000:
            self._output()
            self.pairs += 1
            flags = (fr.WHEEL_VALID if self.wheel_ok else 0) | (fr.STEERING_VALID if self.armed else 0)
            self.out += fr.make_frame(fr.DATA, 1, struct.pack(
                '<BBHI6fifHfH', flags, 0, self.pairs & 0xFFFF, 0, *[0.0] * 6, int(self.pos / 1.5e-6), self.speed, 0,
                self.steer, 0))
            self.out += fr.make_frame(fr.TIMING, 1, struct.pack(
                '<HBB4Q', self.pairs & 0xFFFF, fr.HAS_WHEEL if self.wheel_ok else 0, 0, self.t, 0, self.t - 300, 0))
        if self.t // 100_000 != t0 // 100_000:
            self._status()
            d = bytearray(122)
            struct.pack_into('<HBBIQ', d, 0, fr.DG_WHEEL_FRESH if self.wheel_ok else 0, 0, 0, self.no, self.t)
            struct.pack_into('<3I', d, 108, 0, self.intent, self.profile)
            self.out += fr.make_frame(fr.DIAGNOSTIC, 1, bytes(d))

    def _output(self):
        self.reports += 1
        flags = (1 if self.armed else 0) | 2 | (16 if self.timed_out else 0)
        self.out += fr.make_frame(fr.OUTPUT, 1, struct.pack('<4B5IQ2f', flags, 0, 0, 0, self.no, self.reports,
                                  self.session, 1, self.held, self.t + self.extra, self.steer,
                                  self.accel if self.armed else 0.0))

    def _status(self):
        if self.answers:
            flags = (1 if self.installed else 0) | (fr.ST_ARMED if self.armed else 0) | fr.ST_PWM_ENABLED
            self.out += fr.make_frame(fr.STATUS, 1, struct.pack(
                '<BBBB6I2Q2fHI', self.code, flags, 0, 0, self.no, self.seq, self.session, 1, self.response, self.held,
                self.t, 0, self.steer, 0.0, 0, 0))

    def get(self):
        d, self.out = self.out, b''
        return d


class Firmware:
    real = True

    def __init__(self, boot=42):
        self.boot(boot)

    def boot(self, number):
        copy = os.path.join(tempfile.mkdtemp(), 'fw.so')           # a copy = its own memory = a fresh start
        shutil.copy(os.environ['APEX_FW_LIB'], copy)
        self.lib = ctypes.CDLL(copy)
        self.lib.fw_speed.restype = self.lib.fw_pulse.restype = ctypes.c_double
        self.buf = ctypes.create_string_buffer(1 << 16)
        self.lib.fw_boot(number)

    def step(self, us):
        self.lib.fw_step(us)

    def put(self, data):
        self.lib.fw_in(data, len(data))

    def get(self):
        n = self.lib.fw_out(self.buf, len(self.buf))
        return self.buf.raw[:n]

    @property
    def speed(self):
        return self.lib.fw_speed()

    @property
    def armed(self):
        return bool(self.lib.fw_armed())

    def _wheel(self, ok):
        self.lib.fw_encoder(int(ok))
    wheel_ok = property(None, _wheel)


def make(**kw):
    return Firmware(**kw) if os.environ.get('APEX_FW_LIB') else Model(**kw)
