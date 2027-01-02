"""ros2 launch semantic_costmap_ros costmap.launch.py params:=... checkpoint:=... python:=.venv/bin/python"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    value = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument("params", description="settings file for the vehicle"),
        DeclareLaunchArgument("checkpoint", default_value="", description="trained weights"),
        DeclareLaunchArgument("python", default_value="python3", description="a Python that has PyTorch"),
        DeclareLaunchArgument("image", default_value="/camera/image"),
        DeclareLaunchArgument("camera_info", default_value="/camera/camera_info"),
        DeclareLaunchArgument("points", default_value="/points"),
        Node(package="semantic_costmap_ros", executable="costmap_node", output="screen",
             prefix=[value("python")],
             parameters=[value("params"), {"checkpoint": value("checkpoint"), "use_sim_time": False}],
             remappings=[(name, value(name)) for name in ("image", "camera_info", "points")]),
    ])
