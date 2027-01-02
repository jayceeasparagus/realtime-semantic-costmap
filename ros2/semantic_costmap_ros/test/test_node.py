"""Sends made-up sensor data through real ROS topics and compares the map with the core's."""

import time

import numpy as np
import pytest
import rclpy
import torch
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from semantic_costmap_ros.convert import OCCUPANCY, matrix
from semantic_costmap_ros.node import CostmapNode
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Bool, Header
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from costmap.mapping import Grid
from costmap.pipeline import Camera, Pipeline
from costmap.projection import CORE_TO_OPTICAL
from costmap.slot import EMPTY


def transform(parent, child, xyz, quaternion, stamp=None):
    message = TransformStamped()
    message.header.frame_id, message.child_frame_id = parent, child
    if stamp:
        message.header.stamp = stamp
    t, r = message.transform.translation, message.transform.rotation
    t.x, t.y, t.z = map(float, xyz)
    r.x, r.y, r.z, r.w = map(float, quaternion)
    return message


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def test_quaternion_and_axes():
    quarter = transform("a", "b", (1, 2, 3), (0, 0, np.sqrt(0.5), np.sqrt(0.5))).transform
    np.testing.assert_allclose(matrix(quarter) @ [1, 0, 0, 1], [1, 3, 3], atol=1e-12)
    np.testing.assert_array_equal(CORE_TO_OPTICAL @ [1, 0, 0], [0, 0, 1])  # forward is +z
    assert OCCUPANCY[[0, 220, 254, 255]].tolist() == [0, 87, 100, -1]


def test_no_calibration_means_no_map_and_not_fresh(ros):
    node = CostmapNode(parameter_overrides=[
        Parameter("model", value="small"), Parameter("stale_seconds", value=60.0)])
    try:
        node.slot.put((Image(), PointCloud2(), time.perf_counter()))  # camera_info never came
        end = time.time() + 10
        while node.slot.box is not EMPTY:
            assert time.time() < end, "the worker never took the frame"
            time.sleep(0.01)
    finally:
        node.close()  # waits for the worker to finish the frame
    assert node.error is None
    assert node.maps == 0 and not node.ages
    assert not node.watchdog.fresh()


def test_map_matches_the_core_and_goes_stale(ros):
    """Turned LiDAR, moving car, cropped image, and a scan taken 20 ms before the picture."""
    crop = [20, 10, 200, 300]
    torch.manual_seed(0)
    node = CostmapNode(parameter_overrides=[
        Parameter("crop", value=crop), Parameter("model", value="small"),
        Parameter("min_confidence", value=0.0), Parameter("reliable", value=True),
        Parameter("tf_wait_seconds", value=2.0), Parameter("stale_seconds", value=1.0)])
    sender = rclpy.create_node("sender")
    maps, fresh = [], []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    sender.create_subscription(OccupancyGrid, "/semantic_costmap/costmap", maps.append, latched)
    sender.create_subscription(Bool, "/semantic_costmap/fresh", lambda m: fresh.append(m.data), latched)
    images = sender.create_publisher(Image, "image", 5)
    infos = sender.create_publisher(CameraInfo, "camera_info", 5)
    clouds = sender.create_publisher(PointCloud2, "points", 5)
    fixed, moving = StaticTransformBroadcaster(sender), TransformBroadcaster(sender)
    half = np.sqrt(0.5)
    camera_up = np.array([1.5, 0.1, 1.2])
    fixed.sendTransform([
        transform("base_link", "camera", camera_up, (-0.5, 0.5, -0.5, 0.5)),
        transform("base_link", "lidar", (0, 0, 2), (0, 0, half, half))])  # turned a quarter to the left
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(sender)

    def spin_until(ready, seconds=10):
        end = time.time() + seconds
        while not ready():
            assert time.time() < end and node.error is None, f"timed out, {node.error}"
            executor.spin_once(timeout_sec=0.05)

    spin_until(lambda: images.get_subscription_count() and clouds.get_subscription_count()
               and infos.get_subscription_count() and moving.pub_tf.get_subscription_count()
               and sender.count_publishers("/semantic_costmap/costmap"))
    intrinsics = np.array([[200.0, 0, 170], [0, 200, 120], [0, 0, 1]])
    cropped = intrinsics.copy()
    cropped[:2, 2] -= 10, 20
    core = Pipeline(node.model, Camera(cropped, np.column_stack([np.eye(3), camera_up]), 300, 200),
                    Grid(-50, 150, -100, 100), node.settings)
    random, speed = np.random.default_rng(0), 10.0
    try:
        for number in range(4):
            seen = 100.0 + number / 10
            stamp = rclpy.time.Time(nanoseconds=round(seen * 1e9)).to_msg()
            scanned = rclpy.time.Time(nanoseconds=round((seen - 0.02) * 1e9)).to_msg()
            for when in (seen - 0.02, seen):
                moving.sendTransform(transform("map", "base_link", (speed * (when - 100), 0, 0), (0, 0, 0, 1),
                                               rclpy.time.Time(nanoseconds=round(when * 1e9)).to_msg()))
            picture = random.integers(0, 256, (240, 340, 3), np.uint8)
            points = np.column_stack([random.uniform(3, 30, 3000), random.uniform(-10, 10, 3000),
                                      random.uniform(-1, 1, 3000)]).astype(np.float32)  # in the car's frame
            # What a LiDAR 2 m up, turned left, would report.
            turned = np.column_stack([points[:, 1], -points[:, 0], points[:, 2] - 2])
            info = CameraInfo(height=240, width=340, k=intrinsics.ravel())
            infos.publish(info)
            spin_until(lambda: node.info is not None)
            image = Image(height=240, width=340, encoding="bgr8", step=1020,
                          data=picture[:, :, ::-1].tobytes())
            image.header = Header(stamp=stamp, frame_id="camera")
            clouds.publish(create_cloud_xyz32(Header(stamp=scanned, frame_id="lidar"), turned))
            images.publish(image)
            spin_until(lambda: len(maps) == number + 1)
            # By the time of the picture the car had moved 0.2 m closer to every point.
            in_camera = turned.astype(np.float64) @ [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] + [0, 0, 2]
            in_camera = in_camera - [speed * 0.02, 0, 0] - camera_up
            expected = core.process(picture[20:220, 10:310], in_camera, (speed * (seen - 100), 0, 0), seen)
            got = np.array(maps[-1].data, np.int8).reshape(expected.shape)
            assert (expected != 255).sum() > 500
            assert (got != OCCUPANCY[expected]).mean() < 1e-5  # rounding at cell edges
            assert maps[-1].header.stamp == stamp and maps[-1].header.frame_id == "map"
        spin_until(lambda: fresh and not fresh[-1])
        assert True in fresh
    finally:
        node.close()
        executor.shutdown()
