"""ROS 2 node: camera image + LiDAR points + positions (TF) -> costmap.

ROS callbacks only store the newest image and scan. A worker thread does the slow
part, so old frames are skipped instead of piling up, as in the live replay.
Everything about the vehicle comes from messages, TF or parameters.
"""

import os
import sys
import threading
import time
from collections import deque

# PyTorch's helper threads should sleep while they wait, not spin, because the ROS
# threads need the CPU too. This must be set before PyTorch loads.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import message_filters
import numpy as np
import rclpy
import torch
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Duration, Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener

from costmap.mapping import Grid, MapSettings
from costmap.models import load_model
from costmap.pipeline import Camera, Pipeline
from costmap.projection import CORE_TO_OPTICAL
from costmap.slot import NewestFrameSlot
from costmap.watchdog import Watchdog
from semantic_costmap_ros.convert import image_array, matrix, occupancy

STOP = object()


class CostmapNode(Node):
    def __init__(self, **options):
        super().__init__("semantic_costmap", **options)
        self.read_settings()
        self.slot, self.info, self.pipeline = NewestFrameSlot(), None, None
        self.ages = deque(maxlen=1000)  # limited, because the node may run for days
        self.maps, self.error = 0, None
        self.connect_topics()
        self.watchdog = Watchdog(self.param("stale_seconds", 0.3), self.on_fresh)
        self.on_fresh(False)
        self.watchdog.start()
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    def param(self, name, default):
        return self.declare_parameter(name, default).value

    def read_settings(self):
        self.map_frame = self.param("map_frame", "map")
        self.base_frame = self.param("base_frame", "base_link")
        # Part of the image to use: top, left, height, width. Zero size means all of it.
        self.crop = self.param("crop", [0, 0, 0, 0])
        self.tf_wait = Duration(seconds=self.param("tf_wait_seconds", 0.1))
        self.grid = Grid(*self.param("map_x", [-50.0, 150.0]), *self.param("map_y", [-100.0, 100.0]),
                         self.param("cell", 0.2))
        # Heights are measured in base_frame, so they depend on where its origin is.
        self.settings = MapSettings(
            label_height=tuple(self.param("label_height", [-1.5, 2.0])),
            obstacle_height=tuple(self.param("obstacle_height", [-0.45, 1.5])),
            min_confidence=self.param("min_confidence", 0.5),
            moving_seconds=self.param("moving_seconds", 2.0))
        torch.set_num_threads(self.param("threads", 4))
        checkpoint = self.param("checkpoint", "")
        if not checkpoint:
            self.get_logger().warning("no checkpoint given: the labels will be meaningless")
        self.model = load_model(self.param("model", "large"), checkpoint)
        # The first model call is slow, so do it before real data arrives.
        with torch.inference_mode():
            self.model(torch.zeros(1, 3, 320, 512))

    def connect_topics(self):
        # "Latched": a subscriber that joins late still gets the last message.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_publisher = self.create_publisher(OccupancyGrid, "~/costmap", latched)
        self.fresh_publisher = self.create_publisher(Bool, "~/fresh", latched)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        reliable = self.param("reliable", False)
        sensors = QoSProfile(
            depth=5, reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CameraInfo, "camera_info", self.on_info, sensors)
        self.pair = message_filters.ApproximateTimeSynchronizer(
            [message_filters.Subscriber(self, Image, "image", qos_profile=sensors),
             message_filters.Subscriber(self, PointCloud2, "points", qos_profile=sensors)],
            queue_size=5, slop=self.param("max_time_gap", 0.05))
        self.pair.registerCallback(self.on_pair)

    def on_pair(self, image, points):
        self.slot.put((image, points, time.perf_counter()))

    def on_info(self, message):
        self.info = message

    def on_fresh(self, fresh):
        self.fresh_publisher.publish(Bool(data=fresh))

    def work(self):
        try:
            while (item := self.slot.get()) is not STOP:
                image, points, arrival = item
                if self.info is None:  # no map, so the watchdog must not be fed
                    self.get_logger().warning("waiting for camera_info", throttle_duration_sec=2.0)
                    continue
                try:
                    self.update(image, points)
                except TransformException as error:
                    self.get_logger().warning(f"frame skipped: {error}", throttle_duration_sec=2.0)
                    continue
                self.maps += 1
                self.ages.append(time.perf_counter() - arrival)
                self.watchdog.feed(arrival)
        except Exception as error:  # end the program instead of publishing nothing forever
            self.error = error
            self.get_logger().fatal(f"stopped: {error!r}")
            rclpy.try_shutdown(context=self.context)

    def update(self, image, cloud):
        camera_frame, seen = image.header.frame_id, Time.from_msg(image.header.stamp)
        # The car moves between the scan and the picture, so go through the fixed map frame.
        to_optical = matrix(self.buffer.lookup_transform_full(
            camera_frame, seen, cloud.header.frame_id, Time.from_msg(cloud.header.stamp),
            self.map_frame, self.tf_wait).transform)
        car = matrix(self.buffer.lookup_transform(
            self.map_frame, self.base_frame, seen, self.tf_wait).transform)
        if self.pipeline is None:
            self.pipeline = self.build(camera_frame, image)

        xyz = read_points(cloud, ("x", "y", "z"))
        xyz = np.column_stack([xyz["x"], xyz["y"], xyz["z"]]).astype(np.float64)
        xyz = xyz[np.isfinite(xyz).all(1)]
        in_camera = (xyz @ to_optical[:, :3].T + to_optical[:, 3]) @ CORE_TO_OPTICAL
        top, left, height, width = self.area
        picture = image_array(image)[top:top + height, left:left + width]
        pose = (car[0, 3], car[1, 3], np.arctan2(car[1, 0], car[0, 0]))
        costs = self.pipeline.process(picture, in_camera, pose, seen.nanoseconds / 1e9)
        self.map_publisher.publish(occupancy(costs, self.grid, self.map_frame, image.header.stamp))

    def build(self, camera_frame, image):
        top, left, height, width = self.crop
        self.area = (top, left, height or image.height - top, width or image.width - left)
        if min(top, left) < 0 or top + self.area[2] > image.height or left + self.area[3] > image.width:
            raise ValueError(f"crop {list(self.area)} does not fit a {image.width}x{image.height} image")
        intrinsics = np.array(self.info.k).reshape(3, 3)
        intrinsics[:2, 2] -= left, top
        mount = matrix(self.buffer.lookup_transform(
            self.base_frame, camera_frame, Time(), self.tf_wait).transform)
        to_car = np.column_stack([mount[:, :3] @ CORE_TO_OPTICAL, mount[:, 3]])
        camera = Camera(intrinsics, to_car, self.area[3], self.area[2])
        return Pipeline(self.model, camera, self.grid, self.settings)

    def close(self):
        self.slot.put(STOP)
        self.worker.join()
        self.watchdog.stop()


def main():
    # Python threads take turns. Shorter turns let position messages in while the
    # worker is busy; with the default 5 ms they arrived too late and frames were lost.
    sys.setswitchinterval(0.0005)
    rclpy.init()
    node = CostmapNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.close()
    if node.ages:
        print(f"{node.maps} maps, {node.slot.dropped} frames dropped. Last {len(node.ages)} maps: median age "
              f"{np.median(node.ages) * 1000:.0f} ms, p95 {np.percentile(node.ages, 95) * 1000:.0f} ms")
    if node.error:
        raise node.error
    rclpy.try_shutdown()
