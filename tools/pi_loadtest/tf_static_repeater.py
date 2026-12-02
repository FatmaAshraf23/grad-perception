#!/usr/bin/env python3
"""tf_static_repeater.py -- keep re-sending the LiDAR mount (est/base_link -> est/laser) during an
OFFLINE AMCL replay.

Why: when the replayed /clock starts, AMCL's TF buffer can see a time jump and CLEAR itself
("Detected jump back in time. Clearing TF buffer."). A static transform is normally sent only
once, so if the clear comes after it, AMCL can never place a scan again (job 060: run2 gave
0 poses in every setting). Re-sending it every 0.5 s makes the replay independent of that race.
Same values as the live sim_scan_relay (job 059 recording): x 0.275 m, y 0, z 0, yaw 0.
"""
import sys

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster


class Repeater(Node):

    def __init__(self, x):
        super().__init__('tf_static_repeater')
        self.br = StaticTransformBroadcaster(self)
        self.t = TransformStamped()
        self.t.header.frame_id = 'est/base_link'
        self.t.child_frame_id = 'est/laser'
        self.t.transform.translation.x = x
        self.t.transform.rotation.w = 1.0
        self.create_timer(0.5, self.send)
        self.send()

    def send(self):
        self.t.header.stamp = self.get_clock().now().to_msg()
        self.br.sendTransform(self.t)


def main():
    rclpy.init()
    node = Repeater(float(sys.argv[1]) if len(sys.argv) > 1 else 0.275)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
