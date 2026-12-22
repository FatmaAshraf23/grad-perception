#!/usr/bin/env python3
"""esp_view -- what do the IMU and the wheel sensor say, in words? Reads the ROS topics, so it checks the whole chain.

    ros2 run apex_esp_bridge esp_view          (the bridge must be running; keep the car still for the first 2 s)

What to try by hand, and what must happen (x forward, y left, z up):
    car flat and still                    up = +z, about 9.8 m/s^2
    lift the FRONT                        leaning: front up
    lift the LEFT side                    leaning: left side up
    turn the car to the LEFT (from above) turning LEFT, "turned" grows
    push it FORWARD                       speed +, "driven" grows
"""
import collections
import math

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from sensor_msgs.msg import Imu

G = 9.81


def describe_tilt(a):
    """Mean accelerometer reading at rest -> words. The accelerometer shows where UP is."""
    n = math.sqrt(sum(v * v for v in a))
    if n < 3.0:
        return f'the accelerometer reads only {n:.1f} m/s^2 -- not working?'
    i = max(range(3), key=lambda k: abs(a[k]))
    if i != 2 or a[2] < 0:
        return f"up = {'+' if a[i] > 0 else '-'}{'xyz'[i]} instead of +z -> wrong imu_axes, or the car is on its side"
    front, left = math.degrees(math.asin(a[0] / n)), math.degrees(math.asin(a[1] / n))
    words = [w for w, on in ((f'front {"up" if front > 0 else "down"} {abs(front):.0f} deg', abs(front) >= 3),
                             (f'left side {"up" if left > 0 else "down"} {abs(left):.0f} deg', abs(left) >= 3)) if on]
    return f'up = +z ({n:.2f} m/s^2), ' + ('leaning: ' + ', '.join(words) if words else 'flat')


class EspView(Node):

    def __init__(self):
        super().__init__('esp_view')
        self.acc, self.gyr, self.spd = [], [], []
        self.bias, self.first = None, []
        self.turned, self.driven = 0.0, 0.0
        self.t_imu = self.t_wheel = None
        self.late = collections.Counter()
        self.create_subscription(Imu, '/imu/data', self.imu_cb, 100)
        self.create_subscription(AckermannDriveStamped, '/vehicle/measured', self.wheel_cb, 100)
        self.create_timer(1.0, self.show)
        print('keep the car still for 2 s ...', flush=True)

    def imu_cb(self, m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        w = m.angular_velocity.z
        if self.bias is None:
            self.first.append(w)
            if len(self.first) >= 200:
                self.bias = sum(self.first) / len(self.first)
        elif self.t_imu is not None and 0 < t - self.t_imu < 0.1:
            self.turned += (w - self.bias) * (t - self.t_imu)
        self.t_imu = t
        a = m.linear_acceleration
        self.acc.append((a.x, a.y, a.z))
        self.gyr.append(w - (self.bias or 0.0))

    def wheel_cb(self, m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if self.t_wheel is not None and 0 < t - self.t_wheel < 0.1:
            self.driven += m.drive.speed * (t - self.t_wheel)
        self.t_wheel = t
        self.spd.append(m.drive.speed)

    def show(self):
        acc, gyr, spd = self.acc, self.gyr, self.spd
        self.acc, self.gyr, self.spd = [], [], []
        if not acc and not spd:
            print('nothing arrives -- is the bridge running?', flush=True)
            return
        parts = []
        if acc:
            parts.append(describe_tilt([sum(v) / len(acc) for v in zip(*acc)]))
            w = math.degrees(sum(gyr) / len(gyr))
            parts.append((f'turning {"LEFT" if w > 0 else "RIGHT"} {abs(w):.0f} deg/s' if abs(w) > 3 else 'not turning')
                         + f', turned {math.degrees(self.turned):+.0f} deg')
        else:
            parts.append('NO IMU')
        if spd:
            v = sum(spd) / len(spd)
            parts.append((f'moving {"FORWARD" if v > 0 else "BACKWARD"} {abs(v):.2f} m/s' if abs(v) > 0.02
                          else 'wheels still') + f', driven {self.driven:+.2f} m')
        else:
            parts.append('NO WHEEL SPEED')
        print(' | '.join(parts) + f' | IMU {len(acc)}/s, wheel {len(spd)}/s', flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = EspView()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
