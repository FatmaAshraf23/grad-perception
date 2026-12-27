#!/usr/bin/env python3
"""The ROS node driving a pretend ESP32 that answers, on a pseudo terminal, in real time (~15 s). Needs ROS 2; no
hardware. Run: python3 test/test_drive_node.py   (or pytest; with APEX_FW_LIB: the real firmware on the PC)
Run it alone: on a busy computer the pretend supervisor itself can pause for 100 ms; then the bridge rightly stops.

/pre_drive -> bridge -> ESP32 -> bridge -> /embedded/native_latch, the services, a silent supervisor, a pulled cable."""
import atexit
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import esp_model  # noqa: E402
from apex_esp_bridge.fake_esp import FakeEsp  # noqa: E402

try:
    import rclpy
    from ackermann_msgs.msg import AckermannDriveStamped
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
except ImportError:
    rclpy = None


class Board(threading.Thread):
    """The pretend ESP32 on the port, in real time."""

    def __init__(self, link):
        super().__init__(daemon=True)
        self.esp, self.port, self.lock, self.on, self.got = esp_model.make(), FakeEsp(link), threading.Lock(), True, 0
        self.start()

    def run(self):
        last = time.monotonic()
        while self.on:
            time.sleep(0.001)
            now = time.monotonic()
            with self.lock:
                self.esp.step(int((now - last) * 1e6))
                data = self.esp.get()
                if self.port:
                    self.port.send(data)
                    try:
                        cmd = os.read(self.port.master, 4096)
                        self.got += len(cmd)
                        self.esp.put(cmd)
                    except OSError:
                        pass
            last = now

    def unplug(self):
        with self.lock:
            self.port.unplug()
            port, self.port = self.port, None
        return port

    def plug_in(self, port):
        with self.lock:
            port.plug_in()
            self.port = port


def wait(cond, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_drive_node():
    if rclpy is None:
        print('    SKIP: no ROS 2')
        return
    os.environ['ROS_DOMAIN_ID'] = '78'
    rclpy.init()
    link = os.path.join(tempfile.mkdtemp(), 'esp')
    board = Board(link)
    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, '..') + ':' + os.environ.get('PYTHONPATH', ''))

    started = []
    atexit.register(lambda: [p.kill() for p in started if p.poll() is None])

    def bridge(*args):                             # its own program, like on the car
        p = subprocess.Popen([sys.executable, '-m', 'apex_esp_bridge.bridge_node', '--ros-args', '-p',
                              f'port:={link}', *args], env=env)
        started.append(p)
        return p

    class Supervisor(Node):
        def __init__(self):
            super().__init__('pretend_supervisor')
            self.cmd, self.latch, self.delay, self.wheel = (0.0, 0.0, 'zero'), [], [], 0
            self.out = self.create_publisher(AckermannDriveStamped, '/pre_drive', 10)
            self.sel = self.create_publisher(String, '/supervisor/selection', 10)
            self.create_subscription(String, '/embedded/native_latch', self.on_latch, 200)
            self.create_subscription(AckermannDriveStamped, '/vehicle/measured', self.on_wheel, 200)
            self.create_timer(0.02, self.tick)
            self.arm, self.dis = (self.create_client(Trigger, f'/esp/{n}') for n in ('arm', 'disarm'))

        def on_wheel(self, _):
            self.wheel += 1

        def on_latch(self, m):
            j = json.loads(m.data)
            new = not self.latch or j['selection_stamp_ns'] != self.latch[-1]['selection_stamp_ns']
            self.latch.append(j)
            if new and j['selection_stamp_ns']:    # the first report that uses this command
                self.delay.append((time.time_ns() - j['selection_stamp_ns']) * 1e-6)

        def tick(self):
            if self.cmd is None:
                return
            t, m = time.time_ns(), AckermannDriveStamped()
            m.header.stamp.sec, m.header.stamp.nanosec = divmod(t, 1_000_000_000)
            m.drive.steering_angle, m.drive.acceleration = self.cmd[:2]
            self.out.publish(m)
            self.sel.publish(String(data=json.dumps({'original_stamp_ns': t, 'driver': self.cmd[2]})))

        def call(self, client):
            assert client.wait_for_service(5.0)
            f = client.call_async(Trigger.Request())
            assert wait(f.done, 3.0), 'the service does not answer'
            return f.result().success, f.result().message

    sup = Supervisor()
    sup_ex = SingleThreadedExecutor()
    sup_ex.add_node(sup)
    threading.Thread(target=sup_ex.spin, daemon=True).start()

    # 1. as delivered: it only listens
    program = bridge()
    assert wait(lambda: sup.wheel > 50, 8)
    ok, text = sup.call(sup.arm)
    assert not ok and 'only listens' in text and board.got == 0, text
    program.send_signal(signal.SIGINT)
    program.wait(5)

    # 2. with commands: nothing before /esp/arm, then it drives
    program, before = bridge('-p', 'enable_commands:=true'), sup.wheel
    assert wait(lambda: sup.wheel > before + 80, 8)
    assert board.got == 0 and not board.esp.armed
    ok, text = sup.call(sup.arm)
    assert ok and text == 'armed' and board.esp.armed, text
    sup.cmd = (0.1, 1.0, 'mpc')
    assert wait(lambda: board.esp.speed > 0.8, 6), 'does not drive'
    assert wait(lambda: sup.latch[-1]['source'] == 'NOMINAL' and abs(sup.latch[-1]['delta_rad'] - 0.1) < 1e-3, 1)

    # 3. the supervisor is silent -> brake, disarmed, and it stays like that when it comes back
    sup.cmd = None
    assert wait(lambda: board.esp.speed < 0.01, 4) and wait(lambda: not board.esp.armed, 4)
    sup.cmd = (0.0, 1.0, 'mpc')
    time.sleep(0.5)
    assert not board.esp.armed
    ok, text = sup.call(sup.arm)
    assert not ok and 'accelerate' in text, text

    # 4. armed again, the cable is pulled while driving -> the ESP32 stops; plugged in -> still disarmed
    sup.cmd = (0.0, 0.0, 'zero')
    time.sleep(0.2)
    assert sup.call(sup.arm)[0]
    sup.cmd = (0.0, 1.0, 'backup')
    assert wait(lambda: board.esp.speed > 0.8, 6)
    port = board.unplug()
    assert wait(lambda: board.esp.speed < 0.01 and not board.esp.armed, 6)
    n = board.got
    board.plug_in(port)
    before = sup.wheel
    assert wait(lambda: sup.wheel > before + 80, 5) and board.got == n and not board.esp.armed

    # 5. disarm by hand
    sup.cmd = (0.0, 0.0, 'zero')
    time.sleep(0.2)
    ok, text = sup.call(sup.arm)
    assert ok, text
    time.sleep(1.0)
    assert board.esp.armed, 'stays armed'
    assert sup.call(sup.dis)[0] and wait(lambda: not board.esp.armed, 2)

    # 6. Ctrl+C while driving: the ESP32 brakes by itself
    time.sleep(0.2)
    assert sup.call(sup.arm)[0]
    sup.cmd = (0.0, 1.0, 'mpc')
    assert wait(lambda: board.esp.speed > 0.8, 6)
    program.send_signal(signal.SIGINT)
    program.wait(5)
    assert wait(lambda: board.esp.speed < 0.01 and not board.esp.armed, 6)
    d = sorted(sup.delay)
    print(f'    command stamp -> confirmed on the topic: median {d[len(d) // 2]:.1f} ms, '
          f'99 % {d[len(d) * 99 // 100]:.1f}, worst {d[-1]:.1f}')
    sup_ex.shutdown()
    board.on = False
    sup.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    try:
        test_drive_node()
    except Exception:                              # noqa: BLE001
        import traceback
        traceback.print_exc()
        atexit._run_exitfuncs()
        print('RESULT 0 passed, 1 failed, 0 skipped')
        sys.stdout.flush()
        os._exit(1)
    print(f'RESULT {0 if rclpy is None else 1} passed, 0 failed, {1 if rclpy is None else 0} skipped')
    sys.stdout.flush()
    os._exit(0)
