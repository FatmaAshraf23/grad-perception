#!/usr/bin/env python3
"""esp_bridge -- the ESP32 (IMU + wheel speed) on the car -> ROS 2.

    /imu/data          sensor_msgs/Imu                       100 / s   what the car's estimator integrates
    /vehicle/measured  ackermann_msgs/AckermannDriveStamped  100 / s   speed (m/s, + forward), steering (rad, + left)
    /embedded/native_latch  std_msgs/String (JSON)           100 / s   the command the ESP32 is using (latch.py); only
                                                                       from firmware profile 12, only while armed
    /diagnostics       diagnostic_msgs/DiagnosticArray         1 / s   for Foxglove's diagnostics panel

The first two are the topics the simulator's fake_imu / fake_vehicle_sensors publish, so the estimator does not change.
  time      header.stamp = when the sample was TAKEN (clock_map.py), not when it arrived
  axes      x forward, y left, z up: imu_axes turns the board's axes into the car's
  missing   a sample that must not be used is not published at all, never replaced by 0 (rules: samples.py)
  steering  the COMMANDED angle. The servo tells nobody where it really is. 0 while the ESP32 has no command (disarmed).
  sending   nothing, the port is opened read-only -- unless enable_commands is true (rules: command_link.py):
    /pre_drive             AckermannDriveStamped  in   the supervisor's command: steering_angle rad, acceleration m/s^2
    /supervisor/selection  String (JSON)          in   whose command it is, for /embedded/native_latch
    /embedded/actuator_status  String (JSON)      out  20 / s: may the car start? (latch.py)
    /esp/arm, /esp/disarm  std_srvs/Trigger            a person unlocks / stops the motor and the steering

    ros2 run apex_esp_bridge esp_bridge --ros-args -p imu_axes:="x y z"
Parameters: port (auto = find the ESP32 by its USB name), imu_axes, accept_unconfirmed (use the IMU although the
firmware has not marked its axes as confirmed: we confirm them ourselves), frame_id, record (file for the raw bytes),
enable_commands (false), command_topic (/pre_drive), latch_producer (the name in /embedded/native_latch; the
supervisor's native_latch_producer must be the same), vehicle_profile_sha256 (the same as the supervisor's;
'' = no actuator_status), assume_estop_clear (false; true = PRETEND the emergency stop is released: tests and raised
wheels only).

One thread waits for the port and publishes at once. The main thread takes the drive commands, answers the
services and writes the reports.
"""
import collections
import json
import os
import threading
import time
import traceback

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from builtin_interfaces.msg import Time as TimeMsg
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.task import Future
from sensor_msgs.msg import Imu
from std_msgs.msg import String
from std_srvs.srv import Trigger

from apex_esp_bridge import frames as fr
from apex_esp_bridge.command_link import ARMED, CommandLink
from apex_esp_bridge.core import BridgeCore
from apex_esp_bridge.latch import actuator_status, native_latch
from apex_esp_bridge.raw_log import RawLog
from apex_esp_bridge.samples import ImuSample
from apex_esp_bridge.serial_port import EspPort, PortError, find_esp

try:
    from rclpy.executors import ExternalShutdownException
except ImportError:                               # older rclpy
    class ExternalShutdownException(Exception):
        pass

QUIET_S = 0.2                                     # this long without a sample -> say so in the log
START_S = {'bytes': 1.0, 'imu': 4.0, 'wheel': 2.0}     # more patience after connecting (the IMU settles for 2 s)
GYRO_SD, ACCEL_SD = 0.005, 0.05                   # for the message's covariance (the EKF has its own numbers)


class EspBridge(Node):

    def __init__(self):
        super().__init__('esp_bridge')
        p = lambda n, v: self.declare_parameter(n, v).value  # noqa: E731
        self.port_name = str(p('port', 'auto'))
        axes = str(p('imu_axes', 'x y z'))
        self.core = BridgeCore(axes, bool(p('accept_unconfirmed', True)))
        self.frame_id = str(p('frame_id', 'est/base_link'))
        self.producer = str(p('latch_producer', 'apex_esp_bridge'))
        self.commands = bool(p('enable_commands', False))
        topic = str(p('command_topic', '/pre_drive'))
        self.profile_sha = str(p('vehicle_profile_sha256', ''))
        self.assume_estop = bool(p('assume_estop_clear', False))
        record = str(p('record', ''))
        try:
            self.raw_log = RawLog(os.path.expanduser(record)) if record else None
        except OSError as e:                      # FileExistsError: an older recording is never overwritten
            raise SystemExit(f'esp_bridge: cannot record to {record}: {e}')

        self.pub_imu = self.create_publisher(Imu, '/imu/data', 50)
        self.pub_wheel = self.create_publisher(AckermannDriveStamped, '/vehicle/measured', 50)
        self.pub_latch = self.create_publisher(String, '/embedded/native_latch', 10)
        self.pub_diag = self.create_publisher(DiagnosticArray, '/diagnostics', 10)

        self.pub_act = self.create_publisher(String, '/embedded/actuator_status', 10)
        self.act_t = 0.0
        self.link = CommandLink(self.say)
        if self.assume_estop:
            self.say('error', 'assume_estop_clear: PRETENDING that the emergency stop is released, nobody has '
                              'checked it. Only for tests and raised wheels')
        self.arming = None                        # the /esp/arm call that waits for the ESP32's answer
        if self.commands:                         # queue 1: only the newest command counts
            self.create_subscription(AckermannDriveStamped, topic, self.on_drive, 1)
            self.create_subscription(String, '/supervisor/selection', self.on_selection, 20)
        # its own group: while it waits for the ESP32, drive commands must go on
        self.create_service(Trigger, '/esp/arm', self.on_arm, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_service(Trigger, '/esp/disarm', self.on_disarm)

        self.sent = collections.Counter()
        self.age_sum, self.age_max, self.age_n = 0.0, 0.0, 0
        self.last_rx = {'bytes': None, 'imu': None, 'wheel': None}     # monotonic time of the last one
        self.quiet = {'bytes': False, 'imu': False, 'wheel': False}
        self.path, self.boot, self.armed, self.told_receipts = None, None, None, False
        self.before = (time.monotonic(), collections.Counter(), collections.Counter())
        self.get_logger().info(f'ESP32 bridge: port {self.port_name}, IMU axes for front / left / up = {axes!r}'
                               + (f', recording the raw bytes to {record}' if record else ''))
        self.stop = threading.Event()
        self.create_timer(0.1, self.watch)
        self.create_timer(1.0, self.diagnostics)
        self.create_timer(5.0, self.report)
        self.thread = threading.Thread(target=self.read_loop, name='esp_reader', daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------------------------------- the reading thread
    def read_loop(self):
        said = None
        while not self.stop.is_set():
            path = find_esp() if self.port_name == 'auto' else self.port_name
            try:
                if path is None:
                    raise PortError(0, 'no ESP32 found on USB (cable? container started without /dev?)')
                port = EspPort(path, write=self.commands)
            except PortError as e:
                if str(e) != said:                # once per reason, not once per second
                    said = str(e)
                    self.get_logger().warn(f'ESP32 not connected: {e.strerror} -- trying again every second')
                self.stop.wait(1.0)
                continue
            said = None
            now = time.monotonic()
            self.last_rx = {k: now + s - QUIET_S for k, s in START_S.items()}
            self.path = path
            self.get_logger().info(f'ESP32 connected: {path}')
            if self.commands:
                self.link.port_open(port.write)
            try:
                self.read_port(port)
            except PortError as e:
                self.get_logger().error(f'ESP32 LOST: {e.strerror} -- no IMU and no wheel speed until it is back')
            except Exception:                     # noqa: BLE001 -- a bug must not end the thread silently
                if self.stop.is_set() or not rclpy.ok():
                    return                        # Ctrl+C while publishing
                self.get_logger().error('the reading thread failed, starting it again:\n' + traceback.format_exc())
                self.stop.wait(1.0)
            finally:
                self.link.port_lost()
                port.close()
                self.path = None
                self.core.link_lost()

    def read_port(self, port):
        clock, mono = time.clock_gettime_ns, time.CLOCK_MONOTONIC_RAW
        while not self.stop.is_set():
            chunk = port.read(0.01 if self.commands else 0.1)
            raw = clock(mono)
            diff = time.time_ns() - raw
            now = time.monotonic()                # for the link: what had arrived until now has been read
            if not chunk:
                self.link.tick(now)
                continue
            self.last_rx['bytes'] = time.monotonic()
            if self.raw_log:
                self.raw_log.write(raw, diff, chunk)
            for stamp, s in self.core.feed(chunk, raw, diff):
                self.publish(stamp, s)
                if not isinstance(s, ImuSample):
                    self.link.wheel(s.speed, now)
            for m in self.core.control:
                self.link.message(m, now)
            self.link.tick(now)
            for stamp, m in self.core.outputs:
                text = native_latch(stamp, m, self.producer, *self.link.source(m, stamp))
                if text is not None:
                    self.pub_latch.publish(String(data=text))
                    self.sent['latch'] += 1
                if self.commands and self.profile_sha and now - self.act_t >= 0.045:
                    self.act_t = now
                    self.pub_act.publish(String(data=actuator_status(
                        stamp, self.producer, self.profile_sha, self.link.ready(m, now), self.assume_estop,
                        self.link.expiry_ready(now))))

    def publish(self, stamp_ns, s):
        t = TimeMsg(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)
        if isinstance(s, ImuSample):
            m, kind = Imu(), 'imu'
            m.header.stamp, m.header.frame_id = t, self.frame_id
            m.orientation_covariance[0] = -1.0    # ROS convention: no orientation in this message
            v = m.angular_velocity
            v.x, v.y, v.z = s.gyro
            v = m.linear_acceleration
            v.x, v.y, v.z = s.accel
            for i in (0, 4, 8):
                m.angular_velocity_covariance[i] = GYRO_SD ** 2
                m.linear_acceleration_covariance[i] = ACCEL_SD ** 2
            self.pub_imu.publish(m)
        else:
            m, kind = AckermannDriveStamped(), 'wheel'
            m.header.stamp, m.header.frame_id = t, self.frame_id
            m.drive.speed, m.drive.steering_angle = s.speed, s.steering
            self.pub_wheel.publish(m)
        self.sent[kind] += 1
        self.last_rx[kind] = time.monotonic()
        age = (time.time_ns() - stamp_ns) * 1e-6
        self.age_sum, self.age_max, self.age_n = self.age_sum + age, max(self.age_max, age), self.age_n + 1

    # ----------------------------------------------------------------------------------- drive commands and services
    def say(self, level, text):
        log = self.get_logger()                   # (two calls: rclpy allows one severity per line of code)
        if level == 'error':
            log.error(text)
        else:
            log.warn(text)

    def on_drive(self, m):
        stamp = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        self.link.drive(m.drive.steering_angle, m.drive.acceleration, stamp, time.monotonic())

    def on_selection(self, m):
        try:
            d = json.loads(m.data)
            self.link.driver(int(d['original_stamp_ns']), str(d['driver']))
        except (ValueError, KeyError, TypeError):
            self.core.count['/supervisor/selection not readable'] += 1

    async def on_arm(self, _, answer):
        if not self.commands:
            answer.success, answer.message = False, 'refused: this bridge only listens (enable_commands is false)'
        else:
            why = self.link.arm(time.monotonic())
            if why:
                answer.success, answer.message = False, f'refused: {why}'
            else:
                self.arming = Future()            # watch() finishes it
                answer.success, answer.message = await self.arming
        self.say('warn', f'/esp/arm: {answer.message}')
        return answer

    def on_disarm(self, _, answer):
        state = self.link.disarm(time.monotonic())
        answer.success = True
        answer.message = 'disarmed' if state == 'idle' else 'braking, then disarmed'
        return answer

    # --------------------------------------------------------------------------------------------------- the reports
    def watch(self):
        """10 / s: one line when something stops, one when it is back; restarts, armed, firmware."""
        if self.arming is not None and self.link.armed() is not None:
            done, self.arming = self.arming, None
            done.set_result(self.link.armed())
        log, now, st = self.get_logger(), time.monotonic(), self.core.samples.status
        names = {'bytes': 'the ESP32 sends nothing', 'imu': 'NO IMU SAMPLES', 'wheel': 'NO WHEEL SPEED'}
        for k, name in names.items():
            t = self.last_rx[k]
            if t is None or self.path is None or (k != 'bytes' and self.quiet['bytes']):
                continue
            late = now - t > QUIET_S
            if late and not self.quiet[k]:
                self.quiet[k] = True
                log.warn(name + ('' if k == 'bytes' else f' (not used so far: {self.reasons(k)})'))
            elif not late and self.quiet[k]:
                self.quiet[k] = False
                log.info({'bytes': 'the ESP32 sends again', 'imu': 'IMU back', 'wheel': 'wheel speed back'}[k])
        if st is None:
            return
        if st.boot != self.boot:                  # (two calls: rclpy allows one severity per line of code)
            text = f'boot number {st.boot:08x}, up {st.now_us * 1e-6:.1f} s'
            if self.boot is None:
                log.info(f'ESP32 is running: {text}')
            else:
                log.warn(f'ESP32 RESTARTED: {text}')
            self.boot, self.armed, self.told_receipts = st.boot, None, False
        armed = bool(st.flags & fr.ST_ARMED)
        if armed != self.armed:
            self.armed = armed
            log.info(f'ESP32: motor + steering {"ARMED" if armed else "disarmed (steering angle reported as 0)"}')
        if st.flags & fr.ST_RECEIPT_WATCHDOG and not self.told_receipts:
            self.told_receipts = True
            log.warn('this firmware wants an answer for every packet (receipt watchdog); this bridge only listens, '
                     'so the ESP32 will not accept driving commands')

    def reasons(self, kind):
        word = {'imu': 'IMU', 'wheel': 'wheel'}[kind]
        c = {k: v for k, v in self.core.not_used().items() if k.startswith(word)}
        return ', '.join(f'{k.split(": ", 1)[1]} {v}x' for k, v in sorted(c.items(), key=lambda kv: -kv[1])) or 'none'

    def report(self):
        t0, sent0, bad0 = self.before
        now, sent, bad = time.monotonic(), collections.Counter(self.sent), self.core.not_used()
        self.before = (now, sent, bad)
        if self.path is None:
            return
        dt = now - t0
        n, mean, worst = self.age_n, self.age_sum / max(self.age_n, 1), self.age_max
        self.age_sum, self.age_max, self.age_n = 0.0, 0.0, 0
        new = {k: v - bad0[k] for k, v in bad.items() if v > bad0[k]}
        self.get_logger().info(
            f"ESP32: IMU {(sent['imu'] - sent0['imu']) / dt:.1f}/s, wheel {(sent['wheel'] - sent0['wheel']) / dt:.1f}/s"
            + (f', {mean:.1f} ms old when published (worst {worst:.1f})' if n else '')
            + (', not used: ' + ', '.join(f'{k} {v}x' for k, v in sorted(new.items())) if new else ''))

    def diagnostics(self):
        s, g = self.core.samples, self.core.samples.diag
        st = DiagnosticStatus(name='ESP32 bridge', hardware_id=self.path or 'not connected')
        problems = [n for k, n in (('bytes', 'no data'), ('imu', 'no IMU'), ('wheel', 'no wheel speed'))
                    if self.quiet[k]]
        if self.path is None:
            problems = ['not connected']
        elif not self.sent['imu'] or not self.sent['wheel']:
            problems = problems or ['starting']
        st.level = DiagnosticStatus.ERROR if self.path is None or self.quiet['bytes'] else (
            DiagnosticStatus.WARN if problems else DiagnosticStatus.OK)
        st.message = ', '.join(problems) or 'IMU and wheel speed arriving'
        kv = {'boot number': f'{self.boot:08x}' if self.boot is not None else '-', 'restarts seen': s.restarts,
              'armed': bool(self.armed), 'damaged frames': self.core.finder.crc_errors}
        if g is not None:
            kv.update({'IMU healthy (firmware)': bool(g.flags & fr.DG_IMU_HEALTHY),
                       'IMU errors (firmware)': g.imu_errors, 'IMU axes confirmed (firmware)': g.axes_confirmed,
                       'firmware profile': g.profile})
        kv['drive commands'] = (self.link.state if self.commands else 'off (enable_commands is false)')
        if self.commands and self.link.state != ARMED:
            kv['not armed because'] = self.link.why
        kv.update(self.core.not_used())
        kv.update(dict(self.link.count))
        st.values = [KeyValue(key=str(k), value=str(v)) for k, v in kv.items()]
        a = DiagnosticArray(status=[st])
        a.header.stamp = self.get_clock().now().to_msg()
        self.pub_diag.publish(a)

    def close(self):
        self.link.close(time.monotonic())
        self.stop.set()
        self.thread.join(timeout=2.0)
        if self.raw_log:
            self.raw_log.close()


def main(args=None):
    rclpy.init(args=args)
    node = EspBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
