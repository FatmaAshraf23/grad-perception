"""Tests for led_flash.py with a FAKE LED folder (no Pi needed): python3 -m pytest test_led_flash.py -q"""
import os
import random
import socket
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import led_flash as lf  # noqa: E402


def fake_led(tmp_path, trigger='none [mmc0] timer'):
    (tmp_path / 'brightness').write_text('0')
    (tmp_path / 'trigger').write_text(trigger)
    return lf.Led(str(tmp_path))


def test_active_trigger():
    assert lf.active_trigger('none [mmc0] timer heartbeat') == 'mmc0'
    assert lf.active_trigger('[none] mmc0') == 'none'
    assert lf.active_trigger('none mmc0') is None


def test_switch_writes_and_times(tmp_path):
    led = fake_led(tmp_path)
    t, w = led.switch(1)
    assert (tmp_path / 'brightness').read_text() == '1'
    assert w >= 0 and abs(t / 1e9 - __import__('time').time()) < 1.0
    led.switch(0)
    assert (tmp_path / 'brightness').read_text() == '0'          # written at offset 0, not appended


def test_run_sends_alternating_flips_over_udp(tmp_path):
    led = fake_led(tmp_path)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(('127.0.0.1', 0))
    rx.settimeout(2.0)
    printed = []
    n, bad, summary = lf.run(led, seconds=0.05, min_gap=0.01, max_gap=0.02, udp=rx.getsockname(),
                             out=printed.append, rng=random.Random(1), sleep=lambda s: None if s >= 1.0 else
                             __import__('time').sleep(s))
    assert n >= 2 and bad == 0 and len(printed) == n
    got = [rx.recv(200).decode().split() for _ in range(n)]
    assert [g[0] for g in got] == ['FLIP'] * n
    assert [int(g[1]) for g in got] == list(range(n))
    assert [int(g[2]) for g in got] == [1 - k % 2 for k in range(n)]      # 1, 0, 1, ...
    times = [float(g[3]) for g in got]
    assert times == sorted(times)
    assert all(g[5] == '1' for g in got)
    assert 'unusable' in summary


def test_slow_write_is_marked_unusable(tmp_path):
    led = fake_led(tmp_path)
    led.switch = lambda level: (1_000_000_000, 5_000_000)               # a 5 ms window: the script was paused
    printed = []
    n, bad, _ = lf.run(led, seconds=0.02, min_gap=0.01, max_gap=0.01, udp=('127.0.0.1', 9),
                       max_window_ms=1.0, out=printed.append, sleep=lambda s: None if s >= 1.0 else
                       __import__('time').sleep(s))
    assert n >= 1 and bad == n and all(p.endswith(' 0') for p in printed)


def test_restore_without_root_explains(tmp_path):
    led = fake_led(tmp_path)
    os.chmod(tmp_path / 'trigger', 0o444)
    try:
        msg = led.restore()
    finally:
        os.chmod(tmp_path / 'trigger', 0o644)
    if os.geteuid() == 0:                                                # root may write anyway
        assert 'restored' in msg
    else:
        assert 'sudo tee' in msg and 'mmc0' in msg
    assert (tmp_path / 'brightness').read_text() == '0'
