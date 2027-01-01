"""Play a bag through the running node one picture at a time, and save the last map.

Nothing is skipped, so the result does not depend on how fast the computer is.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import rclpy
import rosbag2_py
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--out", type=Path, required=True, help=".npz file")
    args = parser.parse_args()

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=args.bag, storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    kinds = {topic.name: get_message(topic.type) for topic in reader.get_all_topics_and_types()}
    rclpy.init()
    node, maps = rclpy.create_node("step_bag"), []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    senders = {name: node.create_publisher(kind, name, latched if name == "/tf_static" else 50)
               for name, kind in kinds.items()}
    node.create_subscription(OccupancyGrid, "/semantic_costmap/costmap", maps.append, latched)
    end = time.time() + 30
    while not all(sender.get_subscription_count() for sender in senders.values()):
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() > end:
            raise SystemExit("the costmap node is not listening to this bag's topics")
    messages = []
    while reader.has_next():
        messages.append(reader.read_next())
    # Send positions a little early, so the node never has to wait for one.
    messages.sort(key=lambda item: item[2] - (300_000_000 if item[0] == "/tf" else 0))
    sent, pairs = {"/camera/image": 0, "/points": 0}, 0
    for topic, data, _ in messages:
        senders[topic].publish(deserialize_message(data, kinds[topic]))
        if topic in sent:
            sent[topic] += 1
        if min(sent.values()) > pairs:  # a picture and its scan are both out
            pairs, before, end = pairs + 1, len(maps), time.time() + 3
            while len(maps) == before and time.time() < end:
                rclpy.spin_once(node, timeout_sec=0.02)
    if not maps:
        raise SystemExit("no map arrived")
    last = maps[-1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, costs=np.array(last.data, np.int8).reshape(last.info.height, last.info.width),
        x_min=last.info.origin.position.x, y_min=last.info.origin.position.y, cell=last.info.resolution)
    print(f"{pairs} pairs of picture and scan, {len(maps)} maps, saved {args.out}")


if __name__ == "__main__":
    main()
