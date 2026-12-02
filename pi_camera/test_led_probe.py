"""Tests for led_probe.py (the LED camera latency test) without a Pi or a camera: python3 -m pytest test_led_probe.py -q
The end-to-end test runs a FAKE camera that films the FAKE LED (it reads the LED's brightness file) with stamps
planted 8 ms EARLY, records with led_probe, and analyses the folder with sensor_fusion latency_probe --analyze."""
import glob
import json
import os
import socket
import sys
import threading
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import led_probe as lpb       # noqa: E402
import probe_packet as pp     # noqa: E402

SF = os.path.join(HERE, '..', 'sensor_fusion')          # repo layout: src/pi_camera next to src/sensor_fusion


def fake_led(folder):
    folder.mkdir()
    (folder / 'brightness').write_text('0')
    (folder / 'trigger').write_text('none [mmc0] timer')
    return folder


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_cells_of_matches_the_analysis_grid():
    """80 x 60 -> 16 x 12 cells of 5 x 5 pixels = what OpenCV's area shrink gives (latency_analysis.cell_means)"""
    rng = np.random.default_rng(1)
    th = rng.integers(0, 256, (60, 80)).astype(np.uint8)
    c = lpb.cells_of(th)
    assert c.shape == (192,) and abs(c[0] - th[:5, :5].mean()) < 1e-4 and abs(c[17] - th[5:10, 5:10].mean()) < 1e-4
    cv2 = pytest.importorskip('cv2')
    assert np.allclose(c, cv2.resize(th, (16, 12), interpolation=cv2.INTER_AREA).ravel(), atol=0.51)


def test_quick_seen():
    """the live check: a cell that goes up by 200 after a switch is seen, one that goes DOWN by 200 too (an LED wired
    the other way round, like the Pi 5's); nothing changing is not; which written level lights the LED is voted"""
    stamps = np.arange(0.0, 3.0, 0.01)
    cells = np.full((len(stamps), 192), 20.0)
    cells[(stamps > 1.0) & (stamps <= 2.0), 100] = 220.0
    seen, cell, move = lpb.quick_seen(stamps, cells, 1.0)
    assert seen and cell == 100 and abs(move - 200) < 1e-6
    seen, cell, move = lpb.quick_seen(stamps, cells, 2.0)
    assert seen and cell == 100 and abs(move + 200) < 1e-6
    assert not lpb.quick_seen(stamps, cells, 0.5)[0]
    assert lpb.quick_seen(stamps, cells, 2.95) is None                       # no pictures after it yet
    assert lpb.where(100) == 'x 28 %, y 54 %'                                # cell 100 = column 4, row 6
    q = [lpb.quick_seen(stamps, cells, 1.0), lpb.quick_seen(stamps, cells, 2.0)]
    assert lpb.lit_level(q, [(0, 1, 0, 0, 1), (1, 0, 0, 0, 1)]) == 1           # brighter after writing 1
    assert lpb.lit_level(q, [(0, 0, 0, 0, 1), (1, 1, 0, 0, 1)]) == 0           # brighter after writing 0 (Pi 5)
    assert lpb.lit_level([None, (False, 0, 3.0)], [(0, 1, 0, 0, 1), (1, 0, 0, 0, 1)]) is None


def test_no_pictures_stops_with_code_3(tmp_path, capsys):
    code = lpb.main(['--port', str(free_port()), '--wait', '0.5', '--out', str(tmp_path),
                     '--virtual', str(fake_led(tmp_path / 'led'))])
    assert code == 3 and 'probe-port' in capsys.readouterr().out


@pytest.mark.parametrize('lit_when', [1, 0])
def test_end_to_end_with_fake_camera(tmp_path, lit_when):
    """led_probe + a fake camera at 100 pictures/s whose stamps are 8 ms EARLY (like a rolling-shutter camera's for
    a light in the middle of the picture): the recording is complete and the analysis gives the -8 ms back -- also
    when the LED lights at a written 0 (lit_when 0: the Pi 5's green LED, 2 Dec)."""
    led_dir = fake_led(tmp_path / 'led')
    port, bias_ns, stop = free_port(), -8_000_000, threading.Event()

    def camera():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        n, t_next = 0, time.monotonic()
        while not stop.is_set():
            t_take = time.clock_gettime_ns(time.CLOCK_REALTIME)          # the moment this picture shows
            img = np.full((60, 80), 20, np.uint8)
            if (led_dir / 'brightness').read_text().strip() == str(lit_when):
                img[25:35, 35:45] = 230                                   # the LED's spot
            sock.sendto(pp.encode(n, t_take + bias_ns, img), ('127.0.0.1', port))
            n += 1
            t_next += 0.01
            time.sleep(max(0.0, t_next - time.monotonic()))

    th = threading.Thread(target=camera, daemon=True)
    th.start()
    try:
        code = lpb.main(['--seconds', '9', '--port', str(port), '--out', str(tmp_path), '--virtual', str(led_dir),
                         '--min-gap', '0.6', '--max-gap', '0.8', '--wait', '5', '--note', 'fake camera'])
    finally:
        stop.set()
        th.join(timeout=2.0)
    assert code == 0
    (folder,) = glob.glob(str(tmp_path / 'led_*'))
    for name in ('frames.npz', 'thumbs.npz', 'flips.csv', 'detections.csv', 'meta.json'):
        assert os.path.exists(os.path.join(folder, name)), name
    assert glob.glob(os.path.join(folder, 'view.*'))
    meta = json.load(open(os.path.join(folder, 'meta.json')))
    assert meta['mode'] == 'led' and meta['follow'] and meta['guard_s'] > 0 and meta['note'] == 'fake camera'
    assert meta['flips'] >= 11 and meta['quick_seen'] >= meta['flips'] - 1 and meta['lost_datagrams'] == 0
    assert meta['lit_when_written'] == lit_when and meta['polarity'] == 'auto'
    z = np.load(os.path.join(folder, 'thumbs.npz'))
    assert z['thumbs'].shape[1:] == (60, 80) and len(z['thumbs']) == meta['pictures'] > 900
    assert (led_dir / 'brightness').read_text() == '0'                       # 0 written at the end, as before

    if not os.path.isdir(os.path.join(SF, 'sensor_fusion')):
        pytest.skip('sensor_fusion not next to pi_camera: analysis not tested here')
    sys.path.insert(0, SF)
    from sensor_fusion import latency_probe as lpr
    assert lpr.analyze_folder(folder) == 0
    report = open(os.path.join(folder, 'report.txt')).read()
    sharp = [ln for ln in report.splitlines() if ln.startswith('sharper estimate')][0]
    offset = [ln for ln in report.splitlines() if ln.startswith('STAMP OFFSET')][0]
    v_sharp = float(sharp.split(':')[1].split('ms')[0])
    v_med = float(offset.split('=')[2].split('ms')[0])
    print(f'\n    LED lit at written {lit_when}; planted -8.0 ms: sharp {v_sharp} ms, median-based {v_med} ms')
    assert ('lights up when its brightness file is written 0' in report) == (lit_when == 0)
    assert abs(v_sharp + 8.0) < 3.0 and abs(v_med + 8.0) < 5.0
