#!/usr/bin/env python3
"""restamp_play.py -- play recorded sensor topics on the Pi's OWN clock, like live sensors.

  python3 restamp_play.py <bag_folder> [--seconds N] <topic> [<topic> ...]

WHY (2 Dec, smoke test 2): `ros2 bag play --clock` makes every node use the bag's /clock. On the Pi each Python
node then spent ~10 % of a core only reading /clock 100 times a second (the idle lifecycle activators showed it),
~70 % of a core in total -- load the car will never have -- and the estimator fell behind. Here there is no /clock
and no use_sim_time: each message's header.stamp is shifted by one constant so the recording starts "now", and it
is published at the matching moment (paced by the recorded receive times). The nodes see exactly what live
sensors would give them, on normal time -- and the camera's (live) stamps and the replayed poses share one clock.
QoS: RELIABLE, depth 10 (works with reliable AND best-effort subscribers).
Every 10 s: messages per topic and how late the publishing was (if this player cannot keep up, it says so).
"""
import argparse
import os
import time

import rclpy
import rosbag2_py
import yaml
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('topics', nargs='+')
    ap.add_argument('--seconds', type=float, default=0.0, help='stop after this much recording (0 = all)')
    a = ap.parse_args()
    with open(os.path.join(a.bag, 'metadata.yaml')) as f:
        storage = yaml.safe_load(f)['rosbag2_bagfile_information'].get('storage_identifier', 'sqlite3')
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id=storage),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    missing = [t for t in a.topics if t not in types]
    if missing:
        raise SystemExit(f'not in the bag: {missing}')
    reader.set_filter(rosbag2_py.StorageFilter(topics=a.topics))

    rclpy.init()
    node = rclpy.create_node('restamp_play')
    log = node.get_logger()
    qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)
    msg_types = {t: get_message(types[t]) for t in a.topics}
    pubs = {t: node.create_publisher(msg_types[t], t, qos) for t in a.topics}
    time.sleep(1.0)                                      # let the subscribers find the publishers first

    t_bag0 = offset = mono0 = None
    counts = {t: 0 for t in a.topics}
    late_max = 0.0
    n_late = 0
    next_report = time.monotonic() + 10.0
    try:
        while reader.has_next() and rclpy.ok():
            topic, data, t_rec = reader.read_next()      # t_rec: when the recorder received it (ns, wall clock)
            if t_bag0 is None:
                t_bag0, mono0 = t_rec, time.monotonic() + 0.2
                offset = time.time_ns() + 200_000_000 - t_bag0   # recording start -> now + 0.2 s
                log.info(f'playing {a.topics} on the Pi clock; stamps shifted by {offset / 1e9:.3f} s')
            rel = (t_rec - t_bag0) / 1e9
            if a.seconds and rel > a.seconds:
                break
            wait = mono0 + rel - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            elif -wait > 0.02:
                n_late += 1
                late_max = max(late_max, -wait)
            msg = deserialize_message(data, msg_types[topic])
            ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec + offset
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 1_000_000_000)
            pubs[topic].publish(msg)
            counts[topic] += 1
            now = time.monotonic()
            if now >= next_report:
                log.info(f'{rel:6.0f} s of recording | ' + ', '.join(f'{t} {n}' for t, n in counts.items())
                         + f' | published >20 ms late: {n_late} (max {late_max * 1000:.0f} ms)')
                next_report = now + 10.0
    except KeyboardInterrupt:
        pass
    log.info('done: ' + ', '.join(f'{t} {n}' for t, n in counts.items())
             + f' | published >20 ms late: {n_late} (max {late_max * 1000:.0f} ms)')
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
