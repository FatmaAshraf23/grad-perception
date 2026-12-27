"""frames.py -- the ESP32's bytes -> checked frames -> numbers. No ROS, standard library only.

WHAT ARRIVES (embedded team's protocol, manual firmware V11, 921600 baud): one frame after the other,

    A5 5A | kind | version | payload ... | CRC (2 bytes, low byte first)

A5 5A only marks where a frame MAY start (the same two bytes can also appear inside a number). The CRC decides: it is a
16-bit check sum over everything between the A5 5A and itself. One wrong bit -> other check sum -> the frame is thrown
away and the search goes on one byte later, so no good frame behind it is lost.

    kind  bytes  what                                                       how often
    0x01   54    data        gyro, accelerometer, wheel speed, steering      100 / s
    0x03   42    timing      the exact time of each of those samples         100 / s, right after its data frame
    0x02   14    sync        the ESP32's clock                               1 / s
    0x04   54    wheel detail (optional, not used here)
    0x11   64    status      boot number, armed or not, last command         10 / s
    0x14  128    diagnostic  IMU healthy?, faults, firmware profile          10 / s
    0x15   46    output      steering + acceleration in use (profile 12)     100 / s, after each PWM write

All times are microseconds since the ESP32 started (64 bit, never wrap). SI units: rad/s, m/s^2, m/s, rad.
"""
import binascii
import math
import struct
from typing import NamedTuple, Tuple

SYNC = b'\xa5\x5a'
DATA, SYNC_TIME, TIMING, WHEEL_DETAIL, STATUS, DIAGNOSTIC, OUTPUT = 0x01, 0x02, 0x03, 0x04, 0x11, 0x14, 0x15
COMMAND = 0x10                                    # the other direction: command_link.py
SIZES = {DATA: 54, SYNC_TIME: 14, TIMING: 42, WHEEL_DETAIL: 54, STATUS: 64, DIAGNOSTIC: 128, OUTPUT: 46}
VERSIONS = {TIMING: (1, 2)}                       # every other kind: version 1

_DATA = struct.Struct('<BBHI6fifHfH')             # flags, 0, seq, t_imu32, gyro 3, accel 3, ticks, speed, age, ...
_TIMING = struct.Struct('<HBB4Q')                 # seq, present, diagnostics, report, imu, wheel, steering
_STATUS = struct.Struct('<BBBB6I2Q2fHI')          # code, flags, unacked, 0, boot + 5, now, applied, ..., errors, drops
_OUTPUT = struct.Struct('<4B5IQ2f')               # flags, fault, state, 0, boot, report, ..., written, ...

# data frame, flags
IMU_VALID, WHEEL_VALID, STEERING_VALID, IMU_SETTLING, STEERING_MEASURED, FIRST_AFTER_BOOT = 1, 2, 4, 8, 32, 64
# timing frame, present
HAS_IMU, HAS_WHEEL, HAS_STEERING = 1, 2, 4
# timing frame version 2, diagnostics
DIRECTION_MEASURED, WHEEL_SUSPECT = 1, 2
# status frame, flags
ST_ARMED, ST_PWM_ENABLED, ST_LINK_LOST, ST_RECEIPT_WATCHDOG = 2, 4, 16, 32
# status frame, code = the ESP32's answer to the last command
CODES = ('Idle Installed Accepted Applied Simulated Cancelled Revoked BadBoot Replay BadContext BadTime BadValue '
         'NotReady NotArmed UnknownTarget Fault Expired LinkLost').split()
# diagnostic frame, flags
DG_ARMED, DG_IMU_HEALTHY, DG_IMU_FRESH = 1, 256, 512
DG_WHEEL_FRESH = 2                                # the motor control has a usable speed
HARMLESS_FAULTS = (0, 15)                         # NONE, SHORT_DIRECTION_NOISE
# output frame, flags (timed out: no command came, the ESP32 brakes by itself)
OUT_ARMED, OUT_WRITTEN, OUT_PENDING, OUT_SPEED_LIMITED, OUT_TIMED_OUT = 1, 2, 4, 8, 16


class Data(NamedTuple):
    seq: int
    flags: int
    t_imu32: int                                  # low 32 bits of the IMU time (the timing frame has all 64)
    gyro: Tuple[float, float, float]
    accel: Tuple[float, float, float]
    ticks: int
    speed: float
    steering: float


class Timing(NamedTuple):
    seq: int
    present: int
    diagnostics: int
    version: int
    report_us: int                                # when the ESP32 put this pair together
    imu_us: int                                   # when the IMU sample was taken
    wheel_us: int                                 # END of the wheel sensor's 10 ms counting window
    steering_us: int


class Status(NamedTuple):
    boot: int                                     # random number, new at every start of the ESP32
    flags: int
    now_us: int
    parser_errors: int
    tx_drops: int
    code: int = 0                                 # its answer to the last command, see CODES
    seq: int = 0                                  # the last command it has taken
    session: int = 0
    response: int = 0                             # the id its answer belongs to


class Diagnostic(NamedTuple):
    boot: int
    report_us: int
    flags: int
    fault: int
    i2c_errors: int
    imu_errors: int
    imu_state: int
    imu_fault: int
    axes_confirmed: bool                          # the firmware says: the IMU numbers are already in the car's axes
    profile: int
    tx_drops: int
    intent: int = 0                               # not 0 = another program has selected directions since the start


class Output(NamedTuple):
    boot: int
    report: int                                   # +1 for every PWM write
    flags: int
    fault: int
    held_id: int                                  # the last command it accepted
    written_us: int                               # when the PWM outputs were written
    steering: float                               # rad, + = left:  the command in use, not a measurement
    accel: float                                  # m/s^2:          the command in use, not a measurement


class SyncTime(NamedTuple):
    t_us: int


def crc16(body):
    """CRC-16/CCITT-FALSE (polynomial 0x1021, start 0xFFFF). binascii has it in C: ~50x faster than a Python loop."""
    return binascii.crc_hqx(body, 0xFFFF)


def make_frame(kind, version, payload):
    """The reverse direction: commands to the ESP32 (command_link.py), tests, the fake ESP32."""
    body = bytes((kind, version)) + payload
    return SYNC + body + struct.pack('<H', crc16(body))


class FrameFinder:
    """feed(bytes as they arrive) -> complete frames whose CRC is right, in order."""

    def __init__(self):
        self.buf = bytearray()
        self.frames = 0
        self.crc_errors = 0
        self.skipped = 0                          # bytes that belonged to no good frame

    def feed(self, chunk):
        buf, out, i = self.buf, [], 0
        buf += chunk
        n = len(buf)
        while True:
            j = buf.find(SYNC, i)
            if j < 0:                             # keep a last A5: its 5A may come with the next chunk
                j = n - 1 if n > i and buf[n - 1] == 0xA5 else n
                self.skipped += j - i
                i = j
                break
            self.skipped += j - i
            i = j
            if n - i < 4:
                break
            kind, version = buf[i + 2], buf[i + 3]
            size = SIZES.get(kind)
            if size is None or version not in VERSIONS.get(kind, (1,)):
                self.skipped += 1                 # not a frame we know: go on searching one byte later
                i += 1
                continue
            if n - i < size:
                break                             # the rest of this frame has not arrived yet
            frame = bytes(buf[i:i + size])
            if crc16(frame[2:-2]) != frame[-2] | frame[-1] << 8:
                self.crc_errors += 1
                self.skipped += 1
                i += 1
                continue
            out.append(frame)
            self.frames += 1
            i += size
        del buf[:i]
        return out


def decode(frame):
    """A checked frame -> Data / Timing / Status / Diagnostic / Output / SyncTime; None = a kind not used here.
    ValueError = the CRC is right but the content is impossible (another firmware version?)."""
    kind, version = frame[2], frame[3]
    if kind == DATA:
        flags, zero, seq, t32, gx, gy, gz, ax, ay, az, ticks, speed, _, steer, _ = _DATA.unpack_from(frame, 4)
        if zero or flags & 0x80:
            raise ValueError('data frame: reserved bits set')
        if not all(map(math.isfinite, (gx, gy, gz, ax, ay, az, speed, steer))):
            raise ValueError('data frame: a number is not finite')
        return Data(seq, flags, t32, (gx, gy, gz), (ax, ay, az), ticks, speed, steer)
    if kind == TIMING:
        seq, present, diag, report, imu, wheel, steer = _TIMING.unpack_from(frame, 4)
        if present & ~7 or diag & ~(7 if version == 2 else 0):
            raise ValueError('timing frame: reserved bits set')
        return Timing(seq, present, diag, version, report, imu, wheel, steer)
    if kind == STATUS:
        v = _STATUS.unpack_from(frame, 4)
        return Status(boot=v[4], flags=v[1], now_us=v[10], parser_errors=v[14], tx_drops=v[15],
                      code=v[0], seq=v[5], session=v[6], response=v[8])
    if kind == DIAGNOSTIC:
        flags, _, fault, boot, report = struct.unpack_from('<HBBIQ', frame, 4)
        i2c, _, imu_errors, state, imu_fault, _, axes = struct.unpack_from('<3I4B', frame, 92)
        drops, intent, profile = struct.unpack_from('<3I', frame, 112)
        return Diagnostic(boot, report, flags, fault, i2c, imu_errors, state, imu_fault, bool(axes), profile, drops,
                          intent)
    if kind == OUTPUT:
        flags, fault, _, zero, boot, report, _, _, held, written, steer, accel = _OUTPUT.unpack_from(frame, 4)
        if zero or flags & ~31:
            raise ValueError('output frame: reserved bits set')
        if not (math.isfinite(steer) and math.isfinite(accel)):
            raise ValueError('output frame: a number is not finite')
        return Output(boot, report, flags, fault, held, written, steer, accel)
    if kind == SYNC_TIME:
        return SyncTime(struct.unpack_from('<Q', frame, 4)[0])
    return None
