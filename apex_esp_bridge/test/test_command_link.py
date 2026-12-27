#!/usr/bin/env python3
"""Driving through the bridge without ROS and hardware: command_link.py + a pretend ESP32 that answers, in fast time.
Run: python3 test/test_command_link.py   (or pytest)
The same tests with the real firmware on the PC: APEX_FW_LIB=/path/libfw.so python3 test/test_command_link.py"""
import json
import math
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import esp_model  # noqa: E402
from apex_esp_bridge import command_link as cl  # noqa: E402
from apex_esp_bridge import frames as fr  # noqa: E402
from apex_esp_bridge.core import BridgeCore  # noqa: E402
from apex_esp_bridge.latch import STATUS_VALID_NS, actuator_status, native_latch  # noqa: E402

T0 = 1_766_400_000_000_000_000                    # ROS time at the start


class Rig:
    """The bridge node without ROS: 1 ms steps, a drive command every 10 ms."""

    def __init__(self, esp=None, warm=1.5):
        self.esp = esp or esp_model.make()
        self.core, self.log, self.latch, self.frames = BridgeCore(), [], [], []
        self.link = cl.CommandLink(lambda level, text: self.log.append(text), lambda: self.now)
        self.now, self.cmd, self.driver, self.k = 100.0, (0.0, 0.0), 'zero', 0
        self.plugged = True
        self.link.port_open(self.write)
        self.run(warm)

    def write(self, data):
        if not self.plugged:
            raise OSError('gone')
        self.frames.append((self.now, data[4]))
        self.esp.put(data)

    def ros(self):
        return T0 + int((self.now - 100) * 1e9)

    def run(self, seconds, until=None):
        for _ in range(round(seconds * 1000)):
            self.now += 0.001
            self.k += 1
            self.esp.step(1000)
            data = self.esp.get()
            if self.cmd is not None and self.k % 10 == 0:
                stamp = self.ros() - 2_000_000
                self.link.drive(*self.cmd, stamp, self.now)
                self.link.driver(stamp, self.driver)
            if self.plugged and data:
                raw = int(self.now * 1e9)
                for _, s in self.core.feed(data, raw, T0 - int(100e9)):
                    self.link.wheel(s.speed, self.now)
                for m in self.core.control:
                    self.link.message(m, self.now)
                for st, m in self.core.outputs:
                    self.ready = self.link.ready(m, self.now), self.link.expiry_ready(self.now)
                    text = native_latch(st, m, 'me', *self.link.source(m, st))
                    if text:
                        self.latch.append(json.loads(text))
            if self.plugged:
                self.link.tick(self.now)
            if until and until():
                return True
        return False

    @property
    def stands(self):
        return self.esp.speed < 0.01

    def arm(self):
        assert self.link.arm(self.now) is None, self.link.arm_refusal(self.now)
        self.run(0.1)
        assert self.link.armed() == (True, 'armed'), self.link.why
        assert self.esp.armed

    def driving(self, accel=1.0, speed=0.8):
        self.arm()
        self.cmd, self.driver = (0.1, accel), 'mpc'
        assert self.run(6, lambda: self.esp.speed > speed), self.esp.speed
        return self


def stands_and_stays(r, seconds=4.0):
    """The car stops, disarms and nothing the supervisor sends moves it again."""
    r.run(seconds)
    assert r.stands and not r.esp.armed and r.link.state == cl.IDLE, (r.esp.speed, r.esp.armed, r.link.state)
    r.cmd = (0.0, 1.0)
    r.run(1.0)
    assert r.stands and not r.esp.armed


def test_nothing_is_sent_before_a_person_arms():
    r = Rig()
    r.cmd = (0.1, 1.0)
    r.run(1)
    assert r.frames == [] and r.stands and r.link.state == cl.IDLE


def test_arm_drive_brake_disarm():
    r = Rig().driving()
    assert [a for _, a in r.frames[:3]] == [cl.INSTALL, cl.ARM, cl.SET]
    r.cmd = (0.1, -3.0)
    assert r.run(3, lambda: r.stands), 'our -3 brake stops the car'
    r.cmd = (0.0, 0.0)
    r.run(1)
    assert r.link.disarm(r.now) == cl.STOPPING
    stands_and_stays(r, 1.0)
    r.cmd = (0.0, 0.0)
    r.run(0.1)
    r.arm()                                        # and a person can start again


def test_whose_command_it_is():
    r = Rig()
    r.arm()
    r.run(0.3)
    assert r.latch[-1]['source'] == 'SUPERVISOR'
    for driver, name in (('backup', 'BACKUP'), ('mpc', 'NOMINAL'), ('brake', 'SUPERVISOR')):
        r.driver, r.cmd = driver, (0.0, 0.5)
        r.run(0.3)
        j = r.latch[-1]
        assert j['source'] == name and 0 < j['stamp_ns'] - j['selection_stamp_ns'] < 25_000_000, j
        assert abs(j['a_cmd_mps2'] - 0.5) < 1e-6
    r.driver = 'something new'
    r.run(0.1)
    assert (r.latch[-1]['source'], r.latch[-1]['selection_stamp_ns']) == ('EXTERNAL', None)
    assert all(b['sequence'] == a['sequence'] + 1 for a, b in zip(r.latch, r.latch[1:]))


def test_arm_is_refused():
    def why(r):
        return r.link.arm(r.now) or 'accepted'
    r = Rig(warm=0)
    assert 'not connected' in why(r)
    r = Rig()
    r.cmd = (0.0, 0.5)
    r.run(0.05)
    assert 'accelerate' in why(r)
    r.cmd = None
    r.run(0.2)
    assert 'no drive command' in why(r)
    r.cmd = (0.0, 0.0)
    r.run(0.05)
    r.link.wheel(0.3, r.now)
    assert 'moving' in why(r)
    r.run(0.3)
    assert 'moving' in why(r)
    r.run(0.4)
    r.arm()
    assert 'already armed' in why(r)
    r = Rig()
    r.esp.wheel_ok = False
    r.run(0.4)
    assert 'no wheel speed' in why(r)
    assert not any(a == cl.ARM for _, a in r.frames)
    if not r.esp.real:
        assert 'profile 11' in why(Rig(esp_model.Model(profile=11)))
        e = esp_model.Model()
        e.intent = 3
        assert 'another program' in why(Rig(e))


def test_ready_for_the_launch():
    r = Rig()
    assert r.ready == (False, True), 'not armed'
    r.arm()
    r.run(0.4)
    assert r.ready == (True, True)
    r.cmd = None
    r.run(0.18)
    assert not r.ready[0], 'stopping'
    r.run(1)
    assert r.ready == (False, True)
    r.cmd = (0.0, 0.0)
    r.run(0.1)
    r.arm()
    r.esp.wheel_ok = False
    r.run(0.2)
    assert not r.ready[0], 'no wheel speed'
    r = Rig()
    if not r.esp.real:
        assert Rig(esp_model.Model(profile=11)).ready == (False, False), 'firmware without a timeout'
    j = json.loads(actuator_status(1000, 'me', 'abc', True, False, True))
    assert j == {'schema': 'apex.embedded.actuator-status/1', 'producer': 'me', 'clock': 'ros', 'profile_sha256': 'abc',
                 'stamp_ns': 1000, 'valid_until_ns': 1000 + STATUS_VALID_NS, 'ready': True, 'estop_clear': False,
                 'expiry_ready': True}


def test_supervisor_goes_silent():
    r = Rig().driving()
    v, r.cmd = r.esp.speed, None
    assert not r.run(0.13, lambda: r.link.state == cl.STOPPING), 'the backup must have time to take over'
    assert r.run(0.05, lambda: r.link.state == cl.STOPPING), 'after 150 ms'
    r.run(0.15)
    assert r.esp.armed and abs(r.latch[-1]['delta_rad'] - 0.1) < 1e-3, 'the steering is held while braking'
    assert r.latch[-1]['a_cmd_mps2'] == -3.0 and r.latch[-1]['source'] == 'EXTERNAL'
    r.cmd = (0.0, 1.0)                             # it comes back: too late
    r.run(0.1)
    assert r.link.state == cl.STOPPING and r.esp.speed < v
    stands_and_stays(r)
    assert r.frames[-1][1] == cl.REVOKE and 'no drive command' in r.link.why


def test_cable_pulled_while_driving():
    r = Rig().driving()
    n, r.plugged = len(r.frames), False
    r.link.port_lost()
    r.run(4)
    assert r.stands and not r.esp.armed, 'the ESP32 stops by itself'
    r.plugged = True
    r.link.port_open(r.write)
    r.core.link_lost()
    r.cmd = (0.0, 1.0)
    r.run(2)
    assert len(r.frames) == n and r.stands, 'nothing is sent after plugging in'
    r.cmd = (0.0, 0.0)
    r.run(0.1)
    r.arm()


def test_writing_fails():
    r = Rig().driving()
    r.plugged = False
    r.run(0.02)
    assert r.link.state == cl.IDLE and 'cannot write' in r.link.why


def test_esp_restarts_while_driving():
    r = Rig().driving()
    r.esp.boot(43)
    r.run(0.3)
    assert r.link.state == cl.IDLE and not r.esp.armed, r.link.why
    n = len(r.frames)
    r.run(1)
    assert len(r.frames) == n and not r.esp.armed


def test_wheel_speed_lost_while_driving():
    r = Rig().driving()
    r.esp.wheel_ok = False
    r.run(0.25)
    assert r.link.state == cl.IDLE and r.link.why == 'no wheel speed'
    n = len(r.frames)
    r.run(2)
    assert len(r.frames) == n and r.stands


def test_no_answers():
    r = Rig()
    if r.esp.real:
        return                                     # only the model can be made silent
    r.driving()
    r.esp.answers = False
    r.run(0.15)
    assert r.link.state == cl.IDLE and 'does not answer' in r.link.why
    stands_and_stays(r)


def test_bad_numbers():
    r = Rig()
    r.arm()
    n = len(r.frames)
    for bad in ((math.nan, 0.0), (0.0, math.inf)):
        r.link.drive(*bad, 1, r.now)
    assert len(r.frames) == n
    r.cmd = (0.5, -9.0)
    r.run(0.6)
    j = r.latch[-1]
    assert abs(j['delta_rad'] - cl.STEER_MAX) < 1e-6 and j['a_cmd_mps2'] == -3.0
    r.cmd = (math.nan, 0.0)                        # only NaN = no command at all
    r.run(0.18)
    assert r.link.state != cl.ARMED and 'no drive command' in r.link.why


def test_closing_the_program():
    r = Rig().driving()
    r.link.close(r.now)
    n = len(r.frames)
    r.run(4)
    assert len(r.frames) == n and r.stands and not r.esp.armed
    r = Rig()
    r.arm()
    r.run(0.7)
    r.link.close(r.now)
    assert r.frames[-1][1] == cl.REVOKE
    r.run(0.05)
    assert not r.esp.armed


def test_braking_at_standstill_never_reverses():
    r = Rig()
    r.arm()
    r.driver, r.cmd = 'brake', (0.0, -3.0)
    r.run(3)
    assert r.esp.armed and r.stands
    if r.esp.real:
        assert r.esp.lib.fw_pulse() == 1500
    r.cmd = (0.0, 1.0)
    assert r.run(4, lambda: r.esp.speed > 0.5), 'and it can start again'


def test_a_long_drive_with_changing_commands():
    r = Rig()
    r.arm()
    r.driver = 'mpc'
    for k in range(600):
        r.cmd = (0.2 * math.sin(k * 0.05), 0.6 + 0.2 * math.sin(k * 0.3) if r.esp.speed < 1.5 else -0.5)
        r.run(0.01)
        assert r.link.state == cl.ARMED, (k, r.link.why)
    assert r.esp.speed > 0.5
    assert not [x for x in r.link.count if x.startswith('refused')], r.link.count


def test_the_frame_is_what_the_firmware_expects():
    f = cl.command_frame(cl.SET, 0x01020304, 5, 6, 7, 0.25, -1.5)
    assert len(f) == 64 and f[:5] == b'\xa5\x5a\x10\x01\x03' and f[8:12] == b'\x04\x03\x02\x01'
    assert not any(f[5:8]) and not any(f[56:62]) and fr.crc16(f[2:62]) == f[62] | f[63] << 8


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    if len(sys.argv) > 1:
        tests = [t for t in tests if sys.argv[1] in t[0]]
    failed = 0
    for name, test in tests:
        try:
            test()
            print(f'PASS {name}', flush=True)
        except Exception:                          # noqa: BLE001
            failed += 1
            print(f'FAIL {name}')
            traceback.print_exc(file=sys.stdout)
    print(f'RESULT {len(tests) - failed} passed, {failed} failed, 0 skipped'
          f' ({"REAL FIRMWARE" if os.environ.get("APEX_FW_LIB") else "model"})')
    sys.exit(1 if failed else 0)
