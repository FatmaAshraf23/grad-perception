"""test_detection_bridge.py -- detection_bridge with its receive thread (2026-12-04): packets become
/camera/detections messages at once, the packet checks still work, nothing polls fast any more, and the node stops
cleanly. Needs ROS 2 (rclpy, apex_msgs) -- run inside the workspace environment:
    cd camera_publisher && python3 -m pytest -q -p no:cacheprovider test/test_detection_bridge.py
"""
import socket
import threading
import time

import pytest

rclpy = pytest.importorskip('rclpy')
from apex_msgs.msg import CameraDetectionArray            # noqa: E402
from rclpy.executors import SingleThreadedExecutor        # noqa: E402

from camera_publisher import detection_bridge as db       # noqa: E402
from camera_publisher import detection_packet as pkt      # noqa: E402


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def setup():
    port = free_port()
    rclpy.init(args=['--ros-args', '-p', f'port:={port}', '-p', 'stats_every_s:=60.0'])
    node = db.DetectionBridge()
    listener = rclpy.create_node('test_listener')
    got = []
    listener.create_subscription(CameraDetectionArray, '/camera/detections', got.append, 50)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    ex.add_node(listener)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(seq, age_s=0.0, boxes=(('cone', 0.9, 10, 20, 30, 40),)):
        stamp = time.time_ns() - int(age_s * 1e9)
        sock.sendto(pkt.encode(seq, stamp, 820, 616, list(boxes), 77.0, 'test'), ('127.0.0.1', port))
        return stamp

    yield node, got, send
    sock.close()
    ex.shutdown()
    spinner.join(timeout=2.0)            # the executor thread must be out of its wait before nodes are destroyed
    listener.destroy_node()
    try:
        node.destroy_node()                                # a test may have done it already
    except Exception:                                      # noqa: BLE001
        pass
    rclpy.try_shutdown()


def wait_for(cond, timeout=3.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def test_packets_become_messages(setup):
    """5 packets -> 5 messages: picture stamps, boxes, frame, source, sequence numbers kept"""
    node, got, send = setup
    time.sleep(0.3)                                        # let the subscription match
    stamps = [send(k, boxes=[('cone', 0.9, 10, 20, 30, 40)] * (k % 3)) for k in range(5)]
    assert wait_for(lambda: len(got) >= 5), f'only {len(got)} of 5 messages'
    for k, m in enumerate(got[:5]):
        assert m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec == stamps[k]
        assert len(m.detections) == k % 3 and m.header.frame_id == 'camera_optical_frame'
        assert m.source == 'pi_camera' and m.sequence_id == k and 0 <= m.latency_ms < 500
    with node.lock:
        assert node.st['pub'] == 5 and node.st['lost'] == 0


def test_checks_still_work(setup):
    """a packet 2 s old (max_age 0.5 s) is dropped and counted; a gap in the sequence counts lost pictures; a broken
    packet is counted, and the thread keeps running after it"""
    node, got, send = setup
    time.sleep(0.3)
    send(0)
    send(1, age_s=2.0)                                     # too old
    send(5)                                                # seq 2, 3, 4 lost
    socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'not a packet', ('127.0.0.1', node.port))
    send(6)
    assert wait_for(lambda: len(got) >= 3)
    time.sleep(0.2)
    with node.lock:
        st = dict(node.st)
    assert len(got) == 3 and st['too_old'] == 1 and st['lost'] == 3 and st['bad'] == 1, st
    assert node.rx_thread.is_alive()


def test_no_fast_polling(setup):
    """WHY the thread: the old 200 Hz poll timer woke the executor 200 times a second (~9 % of a Pi core with no
    packets). Now the only timer is the stats timer, and the process stays nearly idle without packets."""
    node, got, send = setup
    periods = [t.timer_period_ns / 1e9 for t in node.timers]
    assert periods and min(periods) >= 0.5, periods
    c0, t0 = time.process_time(), time.monotonic()
    time.sleep(2.0)
    share = (time.process_time() - c0) / (time.monotonic() - t0)
    print(f'\n    idle, whole test process: {share * 100:.2f} % of one core; timers {periods} s')
    assert share < 0.02


def test_stops_cleanly(setup):
    """destroy_node stops the receive thread within the socket timeout (0.5 s) and frees the port"""
    node, got, send = setup
    t0 = time.monotonic()
    node.destroy_node()
    assert not node.rx_thread.is_alive() and time.monotonic() - t0 < 1.5
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('0.0.0.0', node.port))                         # the port is free again
    s.close()
