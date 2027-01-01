"""Write camera, LiDAR and position data into a ROS 2 bag."""

import numpy as np
import rosbag2_py
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import serialize_message
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage

LATCHED = [rosbag2_py._storage.QoS(1).reliable().transient_local()]
TOPICS = {
    "/tf_static": ("tf2_msgs/msg/TFMessage", LATCHED),
    "/tf": ("tf2_msgs/msg/TFMessage", []),
    "/camera/camera_info": ("sensor_msgs/msg/CameraInfo", []),
    "/points": ("sensor_msgs/msg/PointCloud2", []),
    "/camera/image": ("sensor_msgs/msg/Image", []),
}


def quaternion(rotation):
    """3x3 rotation -> (x, y, z, w), from the eigenvector that stays fixed."""
    r = np.asarray(rotation)
    k = np.array([
        [r[0, 0] - r[1, 1] - r[2, 2], 0, 0, 0],
        [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], 0, 0],
        [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], 0],
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)]])
    return np.linalg.eigh(k)[1][:, -1]


def transform(parent, child, rotation, position, stamp=None):
    message = TransformStamped()
    message.header.frame_id, message.child_frame_id = parent, child
    if stamp:
        message.header.stamp = stamp
    t, q = message.transform.translation, message.transform.rotation
    t.x, t.y, t.z = map(float, position)
    q.x, q.y, q.z, q.w = map(float, quaternion(rotation))
    return message


class Bag:
    def __init__(self, path):
        self.writer = rosbag2_py.SequentialWriter()
        self.writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                         rosbag2_py.ConverterOptions("cdr", "cdr"))
        for number, (name, (kind, qos)) in enumerate(TOPICS.items()):
            self.writer.create_topic(rosbag2_py.TopicMetadata(
                id=number, name=name, type=kind, serialization_format="cdr", offered_qos_profiles=qos))

    def write(self, topic, message, nanoseconds):
        self.writer.write(topic, serialize_message(message), nanoseconds)

    def camera(self, picture, intrinsics, nanoseconds):
        """Write one RGB picture and its calibration."""
        height, width = picture.shape[:2]
        header = Header(stamp=Time(nanoseconds=nanoseconds).to_msg(), frame_id="camera")
        self.write("/camera/camera_info", CameraInfo(
            header=header, height=height, width=width, k=np.asarray(intrinsics, float).ravel()), nanoseconds)
        self.write("/camera/image", Image(
            header=header, height=height, width=width, encoding="rgb8", step=width * 3,
            data=picture.tobytes()), nanoseconds)

    def points(self, xyz, nanoseconds):
        header = Header(stamp=Time(nanoseconds=nanoseconds).to_msg(), frame_id="lidar")
        self.write("/points", create_cloud_xyz32(header, xyz.astype(np.float32)), nanoseconds)

    def pose(self, rotation, position, nanoseconds):
        stamp = Time(nanoseconds=nanoseconds).to_msg()
        self.write("/tf", TFMessage(transforms=[
            transform("map", "base_link", rotation, position, stamp)]), nanoseconds)

    def mounts(self, transforms, nanoseconds):
        self.write("/tf_static", TFMessage(transforms=transforms), nanoseconds)
