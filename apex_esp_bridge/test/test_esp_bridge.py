#!/usr/bin/env python3
"""Tests of everything except the ROS node (test_bridge_node.py). No ROS, no hardware.
Run: python3 test/test_esp_bridge.py   (or pytest)

data/ = two pieces of the real recordings of 8 Dec 2026 (the car's ESP32 on the Pi, motor battery unplugged):
  rolled_forward.raw    4 s: standing, then rolled forward by hand (one invalid wheel sample at the start of the roll)
  imu_wire_loose.raw    5.2 s: the IMU hung on its wires and lost contact
NOT from the car: profile12_simulated.raw, 3 s: firmware profile 12 run on a PC, no IMU, no encoder. Armed at 0.72 s,
steering 0.1, then -0.2 rad, commands stop at 2.5 s and the firmware's own timeout brakes."""
import errno
import itertools
import json
import math
import os
import random
import struct
import sys
import tempfile
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import esp_sim as sim  # noqa: E402
from apex_esp_bridge import esp_axes  # noqa: E402
from apex_esp_bridge import frames as fr  # noqa: E402
from apex_esp_bridge.clock_map import WIRE_US, ClockMap  # noqa: E402
from apex_esp_bridge.core import BridgeCore  # noqa: E402
from apex_esp_bridge.fake_esp import FakeEsp  # noqa: E402
from apex_esp_bridge.latch import VALID_NS, native_latch  # noqa: E402
from apex_esp_bridge.raw_log import RawLog, read_raw_log  # noqa: E402
from apex_esp_bridge.samples import ImuSample, Samples, parse_axes, turn  # noqa: E402
from apex_esp_bridge.serial_port import EspPort, PortError, find_esp  # noqa: E402

DATA = os.path.join(HERE, 'data')
# The embedded team's own example (their decoder test package, SIMULATED_example.bin): status, data, timing, sync
EXAMPLE = bytes.fromhex(
    'a55a1101030f00007856341232000000010000000100000032000000320000008096980000000000706f980000000000cdcccc3dcdcccc3d'
    '0000000000002f56a55a010107002a00b89598000ad7233c0ad7a3bc8fc2f53ccdcccc3dcdcc4c3e0ae81c4140e201000000a03f2c01cdcc'
    'cc3d1027470ca55a03012a0007008096980000000000b8959800000000005495980000000000706f9800000000003879a55a020180969800'
    '0000000050d7')


def still(seconds, **kw):
    """The car standing still -> bytes per 10 ms step, times"""
    n = int(seconds * 100)
    t = np.arange(n) * 0.01
    acc = np.tile([0.0, 0.0, sim.G], (n, 1))
    return sim.esp_bytes(t, np.zeros((n, 3)), acc, np.zeros(n), **kw), t


def run(core, parts, arr, diff=0):
    """-> [(arrival_ns, stamp_ns, sample)]"""
    return [(a, st, s) for b, a in zip(parts, arr) for st, s in core.feed(b, a, diff)]


def imus(out):
    return [x for x in out if isinstance(x[2], ImuSample)]


def wheels(out):
    return [x for x in out if not isinstance(x[2], ImuSample)]


# ------------------------------------------------------------------------------------------------------------ frames
def test_the_embedded_teams_example():
    got = [fr.decode(f) for f in fr.FrameFinder().feed(EXAMPLE)]
    st, d, t, sy = got
    assert st.boot == 305419896 and st.flags == 15 and st.now_us == 10000000
    assert d.seq == 42 and d.flags == 7 and d.ticks == 123456 and d.speed == 1.25 and abs(d.steering - 0.1) < 1e-7
    assert np.allclose(d.gyro, (0.01, -0.02, 0.03)) and np.allclose(d.accel, (0.1, 0.2, 9.80665))
    assert t == fr.Timing(42, 7, 0, 1, 10000000, 9999800, 9999700, 9990000) and sy.t_us == 10000000


def test_pieces_of_any_size_give_the_same_frames():
    raw = b''.join(b for _, _, b in read_raw_log(os.path.join(DATA, 'rolled_forward.raw')))
    whole = fr.FrameFinder().feed(raw)
    for size in (1, 7, 95, 1000):
        f = fr.FrameFinder()
        assert [x for i in range(0, len(raw), size) for x in f.feed(raw[i:i + size])] == whole
        assert f.crc_errors == f.skipped == 0 and len(f.buf) == 0


def test_damaged_bytes_cost_one_frame_and_never_give_a_wrong_one():
    raw = b''.join(b for _, _, b in read_raw_log(os.path.join(DATA, 'rolled_forward.raw')))
    good = fr.FrameFinder().feed(raw)
    rng = random.Random(1)
    for kind in ('bit', 'lost', 'noise'):
        r, i, hits = bytearray(), 0, 0
        while i < len(raw):
            k = rng.randrange(300, 1200)
            r += raw[i:i + k]
            i += k
            if i >= len(raw):
                break
            hits += 1
            if kind == 'bit':
                r[-rng.randrange(1, k)] ^= 1 << rng.randrange(8)
            elif kind == 'lost':
                i += rng.randrange(1, 30)
            else:
                r += bytes(rng.randrange(256) for _ in range(rng.randrange(1, 60)))
        got = fr.FrameFinder().feed(bytes(r))
        assert set(got) <= set(good), f'{kind}: a wrong frame came through'
        most = 2 * hits if kind == 'lost' else hits            # a hole can lie across the end of a frame
        assert len(good) - len(got) <= most, f'{kind}: {hits} hits cost {len(good) - len(got)} frames'


def test_impossible_content_is_refused_although_the_crc_is_right():
    def data(flags=0, zero=0, gz=0.0):
        return fr.make_frame(fr.DATA, 1, struct.pack('<BBHI6fifHfH', flags, zero, 1, 5, 0, 0, gz, 0, 0, 9.8,
                                                     0, 0, 0, 0, 0))
    assert fr.decode(data()).accel[2] > 9
    for bad in (data(flags=0x80), data(zero=1), data(gz=math.nan), data(gz=math.inf),
                fr.make_frame(fr.TIMING, 1, struct.pack('<HBB4Q', 1, 8, 0, 9, 8, 7, 0)),
                fr.make_frame(fr.TIMING, 1, struct.pack('<HBB4Q', 1, 3, 1, 9, 8, 7, 0))):
        try:
            fr.decode(bad)
        except ValueError:
            continue
        raise AssertionError('accepted')
    core = BridgeCore()                            # and the core only counts it
    assert core.feed(data(gz=math.nan), 1, 0) == [] and sum(core.not_used().values()) == 1


# ------------------------------------------------------------------------------------------------- real recordings
def test_real_recording_rolled_forward():
    core = BridgeCore()
    out = [(raw + diff, st, s) for raw, diff, b in read_raw_log(os.path.join(DATA, 'rolled_forward.raw'))
           for st, s in core.feed(b, raw, diff)]
    i, w = imus(out), wheels(out)
    assert len(i) == 351 and len(w) == 350         # 4 s minus 0.5 s for matching the clocks, one invalid wheel sample
    v = [s.speed for _, _, s in w]
    assert max(v) > 0.45 and min(v) > -0.02 and 0.18 < sum(v) * 0.01 < 0.23
    for x in (i, w):
        st = np.array([b for _, b, _ in x])
        assert np.all(np.diff(st) > 0) and abs(np.median(np.diff(st)) / 1e6 - 10.0) < 0.05
    age = np.array([(a - b) / 1e6 for a, b, _ in out])
    assert 0.9 < age.min() and np.median(age) < 2.5 and age.max() < 8, f'age {age.min():.2f} .. {age.max():.2f} ms'
    n = [np.linalg.norm(s.accel) for _, _, s in i]
    assert abs(np.median(n) - 9.8) < 0.2


def test_real_recording_loose_imu_wire():
    """No IMU sample while the firmware repeats the last value (4 s of 5.2), the wheel goes on."""
    core = BridgeCore()
    out = [(raw + diff, st, s) for raw, diff, b in read_raw_log(os.path.join(DATA, 'imu_wire_loose.raw'))
           for st, s in core.feed(b, raw, diff)]
    assert len(imus(out)) == 27 and len(wheels(out)) > 460
    c = core.not_used()
    assert c['IMU: old value repeated'] == 407 and c['IMU: settling after its start'] == 37


# ------------------------------------------------------------------------------------------------- the sample rules
def test_held_values_never_pass():
    held = np.zeros(800, bool)
    held[400:600] = True
    parts, t = still(8.0, held=held)
    out = imus(run(BridgeCore(), parts, sim.arrivals(t)))
    gap = np.diff([st for _, st, _ in out]) / 1e9
    assert 1.9 < gap.max() < 2.5 and np.sum(gap > 0.015) == 1


def test_frozen_or_sleeping_imu_is_refused():
    for acc in (sim.G, 0.0):                       # frozen at a real value; a sleeping MPU-6050 sends zeros
        n = 500
        t = np.arange(n) * 0.01
        parts = sim.esp_bytes(t, np.zeros((n, 3)), np.tile([0, 0, acc], (n, 1)), np.zeros(n), noise=0.0, bias=(0, 0, 0))
        core = BridgeCore()
        assert len(imus(run(core, parts, sim.arrivals(t)))) == 0
        assert core.not_used()['IMU: frozen (same numbers again)'] == n - 2


def test_health_and_axes_flags():
    def count(accept=True, axes='x y z', **kw):
        parts, t = still(4.0, **kw)
        core = BridgeCore(axes, accept)
        return len(imus(run(core, parts, sim.arrivals(t)))), core.not_used()
    sick = np.ones(400, bool)
    sick[250:] = False
    assert count()[0] == 200                                         # 4 s - 2 s settling
    assert count(healthy=sick)[0] == 51                              # until the first "not healthy" (sent after no. 51)
    assert count(accept=False)[0] == 0                               # today's firmware never says "valid"
    assert count(accept=False, axes_confirmed=True)[0] == 200        # a later one may
    n, why = count(axes='-y x z', axes_confirmed=True)               # turned by the firmware AND by us
    assert n == 0 and why['IMU: turned twice (imu_axes AND firmware)'] == 200


def test_no_health_message_no_imu():
    parts, t = still(4.0)
    finder = fr.FrameFinder()
    only = [b''.join(x for x in finder.feed(b) if x[2] != fr.DIAGNOSTIC) for b in parts]
    out = run(BridgeCore(), only, sim.arrivals(t))
    assert not imus(out) and len(wheels(out)) == 351


def test_invalid_wheel_is_missing_not_zero():
    ok = np.ones(300, bool)
    ok[200:205] = False
    parts, t = still(3.0, wheel_ok=ok)
    st = np.array([b for _, b, _ in wheels(run(BridgeCore(), parts, sim.arrivals(t)))])
    assert abs(np.diff(st).max() / 1e6 - 60) < 1 and len(st) == 251 - 5


def test_steering_angle():
    n = 200
    t = np.arange(n) * 0.01
    acc, z = np.tile([0, 0, sim.G], (n, 1)), np.zeros(n)
    w = wheels(run(BridgeCore(), sim.esp_bytes(t, np.zeros((n, 3)), acc, z, steering=0.2 + z), sim.arrivals(t)))
    assert all(abs(s.steering - 0.2) < 1e-6 and s.steering_valid for _, _, s in w)
    w = wheels(run(BridgeCore(), sim.esp_bytes(t, np.zeros((n, 3)), acc, z), sim.arrivals(t)))
    assert all(s.steering == 0.0 and not s.steering_valid for _, _, s in w)


def test_restart_of_the_esp32():
    a, ta = still(5.0, boot=1)
    b, tb = still(5.0, boot=2, seed=1)
    raw0 = 5_000_000_000_000
    arr = sim.arrivals(ta, raw0) + sim.arrivals(tb, raw0 + 6_500_000_000)      # its clock begins at 0 again
    core = BridgeCore()
    out = run(core, a + b, arr)
    assert core.samples.restarts == 1 and core.samples.boot == 2
    for x in (imus(out), wheels(out)):
        st = np.array([s for _, s, _ in x])
        age = np.array([(p - s) / 1e6 for p, s, _ in x])
        assert np.all(np.diff(st) > 0) and age.max() < 8 and age.min() > 0.5
    assert abs(np.diff([s for _, s, _ in imus(out)]).max() / 1e9 - 3.5) < 0.1    # 1.5 s off + 2 s settling


def test_restart_is_also_seen_when_the_new_clock_is_already_further():
    """Cable out for a while: the new time may be LARGER than the last one; then only the boot number shows it."""
    a, ta = still(3.0, boot=1)
    b, tb = still(5.0, boot=2, t0_us=9_000_000)
    core = BridgeCore()
    out = run(core, a, sim.arrivals(ta))
    core.link_lost()
    out2 = run(core, b, sim.arrivals(tb, 5_000_000_000_000 + 60_000_000_000))
    assert core.samples.restarts == 1 and len(out) > 300
    assert max((p - s) / 1e6 for p, s, _ in out2) < 8 and len(imus(out2)) == 300


def test_imu_axes():
    right = wrong = 0
    for p in itertools.permutations('xyz'):
        for s in itertools.product(('', '-'), repeat=3):
            try:
                m = np.array([turn(parse_axes(' '.join(a + b for a, b in zip(s, p))), v) for v in np.eye(3)])
                right += abs(np.linalg.det(m) - 1) < 1e-9
            except ValueError:
                wrong += 1
    assert right == 24 and wrong == 24             # 24 real mountings, 24 mirror images refused
    for bad in ('x y', 'x x z', 'x y w', '', 'xyz', 'x y z z', None):
        try:
            parse_axes(bad)
        except ValueError:
            continue
        raise AssertionError(f'{bad!r} accepted')
    # board turned 90 deg to the left: its x points to the car's left, its y to the car's back
    assert turn(parse_axes('-y x z'), (1.0, 2.0, 3.0)) == (-2.0, 1.0, 3.0)


# ------------------------------------------------------------------------------------------------------------ clocks
def test_time_stamps():
    """The true sample times are known here: a constant trip time (1.5 - 1.04 ms) must stay the only error."""
    n = 6000
    t = np.arange(n) * 0.01
    x = np.arange(n) * 0.01
    rng = np.random.default_rng(2)
    busy = (rng.random(n) < 0.2) * rng.exponential(8e-3, n)
    stall = np.zeros(n)
    for t0 in (10, 25, 40):
        k = (x > t0) & (x < t0 + 1.5)
        stall[k] = t0 + 1.5 - x[k]
    cases = (('-60 ppm', -60, None), ('+60 ppm', 60, None), ('busy Pi', -31, busy), ('stalls', 31, stall))
    for name, ppm, extra in cases:
        arr = sim.arrivals(t, drift_ppm=ppm, extra=extra)
        m, err = ClockMap(), []
        for k in range(n):
            m.add(t[k] * 1e6 + 20_200, arr[k] * 1e-3)
            if m.ready:
                err.append(m.to_pi_us(t[k] * 1e6 + 20_200) - (5e9 + t[k] * (1 + ppm * 1e-6) * 1e6))
        err = np.array(err)
        assert abs(err.mean() - (1500 - WIRE_US)) < 150 and err.std() < 120 and np.abs(err - err.mean()).max() < 600, \
            f'{name}: mean {err.mean():.0f} us, sd {err.std():.0f}, worst {np.abs(err - err.mean()).max():.0f}'


def test_pi_clock_set_forward_and_back():
    parts, t = still(9.0)
    arr = sim.arrivals(t)
    core, st = BridgeCore(), []
    for k, (b, a) in enumerate(zip(parts, arr)):
        diff = 10 ** 18 + (0 if k < 300 else 3_000_000_000 if k < 600 else 0)       # chrony: +3 s, later -3 s
        st += [(k, s) for s, x in core.feed(b, a, diff) if not isinstance(x, ImuSample)]
    jump = {k: b - a for (_, a), (k, b) in zip(st[:-1], st[1:]) if abs(b - a - 1e7) > 1e6}
    assert list(jump) == [300, 600] and abs(jump[300] / 1e9 - 3.01) < 0.01 and abs(jump[600] / 1e9 + 2.99) < 0.01
    assert core.not_used()['the clock of the Pi was set back'] == 2                  # once per topic, nothing lost
    assert len(st) == 900 - 49


# ------------------------------------------------------------------------------------------------- recording, port
def test_raw_recording():
    d = tempfile.mkdtemp()
    f = os.path.join(d, 'a.raw')
    log = RawLog(f)
    rows = [(10 ** 9 * i, 5 - i, bytes([i]) * (i * 3)) for i in range(20)]
    for r in rows:
        log.write(*r)
    log.close()
    assert list(read_raw_log(f)) == rows
    with open(f, 'rb') as g:
        b = g.read()
    with open(os.path.join(d, 'cut.raw'), 'wb') as g:
        g.write(b[:-4])
    assert list(read_raw_log(os.path.join(d, 'cut.raw'))) == rows[:-1]
    try:
        RawLog(f)
    except FileExistsError:
        return
    raise AssertionError('an old recording was overwritten')


def test_port_reads_and_is_read_only_and_exclusive():
    esp = FakeEsp()
    p = EspPort(esp.path)
    assert p.read(0.01) == b''
    esp.send(b'\xa5\x5a\x00\x0d\x0a\xff\x03\x11\x13')          # bytes a text terminal would change or swallow
    assert p.read(0.5) == b'\xa5\x5a\x00\x0d\x0a\xff\x03\x11\x13'
    try:
        os.write(p.fd, b'x')
        raise AssertionError('the port accepts writing')
    except OSError as e:
        assert e.errno == errno.EBADF
    try:
        EspPort(esp.path)
        raise AssertionError('two programs on one port')
    except PortError as e:
        assert 'another program' in str(e)
    os.close(esp.master)                                       # the cable is pulled
    try:
        for _ in range(3):
            p.read(0.2)
        raise AssertionError('the pulled cable was not noticed')
    except PortError as e:
        assert 'lost' in str(e)
    p.close()
    try:
        EspPort('/dev/does_not_exist')
        raise AssertionError('opened')
    except PortError as e:
        assert 'not there' in str(e)


def test_port_writes_only_when_asked():
    esp = FakeEsp()
    p = EspPort(esp.path, write=True)
    p.write(b'\xa5\x5a\x00\x0d\x0a\xff\x03\x11\x13')
    assert os.read(esp.master, 100) == b'\xa5\x5a\x00\x0d\x0a\xff\x03\x11\x13'
    try:
        for _ in range(10000):                                 # nobody takes the bytes: it must fail, not wait
            p.write(b'x' * 64)
        raise AssertionError('a full port was not noticed')
    except PortError as e:
        assert 'write' in str(e) or 'written' in str(e)
    p.close()
    try:
        p.write(b'x')
        raise AssertionError('written to a closed port')
    except PortError:
        pass


def test_find_esp():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, 'serial/by-id'))

    def touch(n):
        open(os.path.join(d, n), 'w').close()
    assert find_esp(d) is None
    touch('ttyUSB0')
    touch('serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0')
    assert find_esp(d) is None                                 # the LiDAR is never taken for the ESP32
    touch('ttyACM0')
    assert find_esp(d).endswith('ttyACM0')
    touch('ttyACM1')
    assert find_esp(d) is None                                 # two unknown ones: not guessing
    touch('serial/by-id/usb-1a86_USB_Single_Serial_5C4C134689-if00')
    assert '1a86' in find_esp(d)
    touch('apex_esp')
    assert find_esp(d).endswith('apex_esp')


# ---------------------------------------------------------------------------------------------------- IMU mounting
def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def hand_test(mount, seed=0, swap=False, **kw):
    t, g, a, v = sim.hand_test(**kw)
    if swap:                                                   # the left side was lifted first, then the front
        i, j = slice(800, 1700), slice(2100, 3000)
        for x in (g, a):
            x[i], x[j] = x[j].copy(), x[i].copy()
    f = os.path.join(tempfile.mkdtemp(), 'x.raw')
    log = RawLog(f)
    for r, b in zip(sim.arrivals(t, seed=seed), sim.esp_bytes(t, g, a, v, mount=mount, seed=seed)):
        log.write(r, 0, b)
    log.close()
    return esp_axes.load(f)[:2], (t, a)


def test_mounting_is_found_and_the_ekf_formula_gives_the_true_forward_acceleration():
    for seed, (txt, yaw) in enumerate((('x y z', 0.0), ('-y x z', 6.0), ('x -y -z', -5.0), ('z -x -y', 3.0))):
        P = esp_axes._matrix(txt)
        (imu, wheel), (t, acc) = hand_test(rot_z(yaw) @ P, seed)
        lines, ok, r = esp_axes.evaluate(imu, wheel, 2.0, 360.0)
        assert ok and r['imu_axes'] == txt and abs(r['imu_yaw_deg'] - yaw) < 0.5, (txt, yaw, lines)
        assert abs(r['turn_deg'] - 360) < 3 and abs(r['drive_m'] - 2.0) < 0.01
        # what the estimator does: imu_axes in the bridge, then cos(imu_yaw) ax - sin(imu_yaw) ay in ekf_node
        q = np.array([turn(parse_axes(r['imu_axes']), a) for a in imu[:, 4:7]])
        c, s = math.cos(math.radians(r['imu_yaw_deg'])), math.sin(math.radians(r['imu_yaw_deg']))
        true = np.interp(imu[:, 0] - imu[0, 0], t - (imu[0, 0] - 5000.0), acc[:, 0])
        assert np.std(c * q[:, 0] - s * q[:, 1] - true) < 0.04


def test_mounting_movements_done_wrong_are_noticed():
    (imu, wheel), _ = hand_test(np.eye(3), swap=True)
    lines, ok, _ = esp_axes.evaluate(imu, wheel)
    assert not ok and 'swapped' in lines[0], lines
    (imu, wheel), _ = hand_test(np.eye(3), front_deg=0.5, left_deg=0.5)
    lines, ok, _ = esp_axes.evaluate(imu, wheel)
    assert not ok and 'never tilted' in lines[0], lines
    (imu, wheel), _ = hand_test(np.eye(3), turn_deg=-90.0, drive=-1.0)
    lines, ok, _ = esp_axes.evaluate(imu, wheel)
    assert not ok and any('RIGHT' in x for x in lines) and any('BACKWARD' in x for x in lines), lines


def test_samples_pairs():
    """Halves that do not belong together are thrown away and counted."""
    s = Samples()
    d = fr.Data(5, 2, 100, (0, 0, 0), (0, 0, 9.8), 0, 1.0, 0.0)
    assert s.feed(d) is None and s.feed(fr.Timing(6, 3, 0, 1, 200, 100, 90, 0)) is None
    assert s.feed(fr.Timing(5, 3, 0, 1, 200, 100, 90, 0)) is None
    s.feed(d)
    p = s.feed(fr.Timing(5, 3, 0, 1, 200, 100, 90, 0))
    assert p.wheel.speed == 1.0 and s.count['timing without its data'] == 2
    s.feed(d._replace(seq=9))
    s.feed(fr.Timing(9, 3, 0, 1, 40_200, 40_100, 40_090, 0))
    assert s.count['pairs lost on the way'] == 3



# ---------------------------------------------------------------------------------- the command in use (native_latch)
def run_outputs(core, reads):
    """-> [(arrival in ROS time, stamp, frames.Output)]"""
    out = []
    for raw, diff, data in reads:
        core.feed(data, raw, diff)
        out += [(raw + diff, st, m) for st, m in core.outputs]
    return out


def test_native_latch_from_the_firmware():
    core = BridgeCore()
    got = run_outputs(core, read_raw_log(os.path.join(DATA, 'profile12_simulated.raw')))
    rows = []
    for now, stamp, m in got:
        text = native_latch(stamp, m, 'me')
        assert (text is None) == (not m.flags & fr.OUT_ARMED), 'published exactly while armed'
        if text:
            j = json.loads(text)
            assert 0 <= now - j['stamp_ns'] < 5_000_000 and j['valid_until_ns'] == j['stamp_ns'] + VALID_NS
            rows.append(j)
    assert len(rows) > 200                       # armed for 2.3 s, 100 / s
    for a, b in zip(rows, rows[1:]):
        assert b['sequence'] == a['sequence'] + 1 and 0 < b['stamp_ns'] - a['stamp_ns'] < 15_000_000
    used = [(round(j['delta_rad'], 3), j['a_cmd_mps2']) for j in rows]
    assert (0.1, 0.0) in used and (-0.2, 0.0) in used, 'the angles in use'
    assert used[-1] == (-0.2, -3.0) and got[-1][2].flags & fr.OUT_TIMED_OUT, 'its own brake after the timeout'
    r = rows[0]
    assert set(r) == {'schema', 'producer', 'clock', 'epoch', 'sequence', 'stamp_ns', 'valid_until_ns', 'source',
                      'selection_stamp_ns', 'delta_rad', 'a_cmd_mps2', 'confirmed_latched'}
    assert (r['schema'], r['producer'], r['clock'], r['source'], r['selection_stamp_ns'], r['confirmed_latched']) == \
        ('apex.embedded.native-latch/1', 'me', 'ros', 'EXTERNAL', None, True)


def test_nothing_is_confirmed_when_disarmed_or_not_written():
    m = fr.Output(1, 1, fr.OUT_ARMED | fr.OUT_WRITTEN, 0, 1, 5, 0.1, 0.5)
    assert native_latch(10, m, 'me') is not None
    for flags in (0, fr.OUT_ARMED, fr.OUT_WRITTEN):
        assert native_latch(10, m._replace(flags=flags), 'me') is None


def test_output_frames_lost_damaged_and_after_a_restart():
    armed = fr.OUT_ARMED | fr.OUT_WRITTEN
    n = 200
    a, t = still(2, boot=1, output=[(armed, 0.1, 0.5)] * n)
    b, _ = still(2, boot=2, output=[(armed, 0.2, 0.5)] * n)
    arr = sim.arrivals(np.arange(2 * n) * 0.01)
    core = BridgeCore()
    a[150] = a[150][:-1] + bytes([a[150][-1] ^ 1])               # the output frame is the last one of a step
    got = run_outputs(core, [(x, 0, p) for x, p in zip(arr, a + b)])
    first, second = [g for g in got if g[2].boot == 1], [g for g in got if g[2].boot == 2]
    seq = [m.report for _, _, m in first]
    assert 151 not in seq and 150 in seq and 152 in seq, 'a damaged frame is a gap, not a wrong value'
    assert 140 < len(second) < 155, 'after a restart: nothing until the new clock is known (0.5 s)'
    for now, stamp, _ in got:
        assert 0 <= now - stamp < 6_000_000
    assert all(y > x for x, y in zip([g[1] for g in got], [g[1] for g in got][1:]))


def test_impossible_output_frames_are_refused():
    def frame(flags=3, zero=0, steer=0.1, accel=0.0):
        return fr.make_frame(fr.OUTPUT, 1, struct.pack('<4B5IQ2f', flags, 0, 0, zero, 1, 1, 1, 1, 1, 5, steer, accel))
    assert len(frame()) == 46 and abs(fr.decode(frame()).steering - 0.1) < 1e-7
    for bad in (dict(flags=32), dict(zero=1), dict(steer=math.nan), dict(accel=math.inf)):
        try:
            fr.decode(frame(**bad))
        except ValueError:
            continue
        raise AssertionError(f'accepted: {bad}')


def test_the_new_frame_changes_nothing_for_imu_and_wheel():
    old, t = still(3, seed=4)
    new, _ = still(3, seed=4, output=[(3, 0.1, 0.0)] * 300)
    arr = sim.arrivals(t)
    x, y = run(BridgeCore(), old, arr), run(BridgeCore(), new, arr)
    assert len(x) > 300 and x == y


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for name, test in tests:
        try:
            test()
            print(f'PASS {name}')
        except Exception:                                      # noqa: BLE001
            failed += 1
            print(f'FAIL {name}')
            traceback.print_exc()
    print(f'RESULT {len(tests) - failed} passed, {failed} failed, 0 skipped')
    sys.exit(1 if failed else 0)
