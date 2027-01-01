# ROS 2 node

Tested with ROS 2 Jazzy on Ubuntu 24.04 (WSL).

| Topic | Type | Direction |
|---|---|---|
| `image` | `sensor_msgs/Image` (rgb8 or bgr8, lens distortion removed) | in |
| `camera_info` | `sensor_msgs/CameraInfo` | in |
| `points` | `sensor_msgs/PointCloud2` | in |
| `/tf`, `/tf_static` | map to car, car to camera, car to LiDAR | in |
| `/semantic_costmap/costmap` | `nav_msgs/OccupancyGrid` (road 0, non-drivable 87, obstacle 100, unknown -1) | out |
| `/semantic_costmap/fresh` | `std_msgs/Bool`, false when the map is too old | out |

Callbacks only store the newest picture and scan. A worker thread does the slow part, so old frames are skipped.

## Build and run

From the repo folder, with the main README's `.venv` installed:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths ros2
source install/setup.bash
ros2 launch semantic_costmap_ros costmap.launch.py \
    params:=ros2/semantic_costmap_ros/config/a2d2.yaml \
    checkpoint:=large_best.pt python:=$PWD/.venv/bin/python
```

In a second terminal, play a bag: `ros2 bag play my_bag`. The bag tools make one from a recording:

```bash
.venv/bin/python ros2/make_a2d2_bag.py --drive drive --poses poses.csv --calibration cams_lidars.json --out my_bag

# Argoverse 2: about 200 MB, read its terms first
.venv/bin/pip install pyarrow
.venv/bin/python tools/get_argoverse.py --accept-terms --out data/argoverse
.venv/bin/python ros2/make_argoverse_bag.py --recording data/argoverse --out argoverse_bag
```

`step_bag.py` plays a bag one frame at a time and saves the last map. `score_argoverse.py` compares that map with the street map.

## Using another vehicle

1. Publish the topics above. The transforms must come from a real calibration.
2. Copy a file in `semantic_costmap_ros/config/` and set the height limits. They are measured from the car frame's origin, so find how far that is above the road.
3. Choose a map area, and a `crop` if the picture is not about 1.6 times as wide as it is tall.
4. Check the labels. The network was trained on German roads and may need retraining elsewhere.

The node assumes a mostly flat road: it uses the car's position and heading, not its tilt.

## Test

```bash
cd ros2/semantic_costmap_ros
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=$PWD:$PWD/../../src:$PYTHONPATH ../../.venv/bin/python -m pytest test
```

## Credit

Argoverse 2 is (c) 2021 Argo AI, LLC, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The demo video and picture in `docs/` are made from it and use the same license. No other Argoverse files are included here.
