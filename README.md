# Real-Time Semantic Costmap

[![Tests](https://github.com/jayceeasparagus/realtime-semantic-costmap/actions/workflows/test.yml/badge.svg)](https://github.com/jayceeasparagus/realtime-semantic-costmap/actions/workflows/test.yml)

A camera labels the road scene, LiDAR gives the distances, and together they build a top-down map of where a vehicle can drive. It runs on a laptop CPU. On a recorded drive replayed at 30 frames per second, the map stays about 0.1 s behind the camera by skipping the 30-36% of frames the network has no time for.

![The costmap growing as the car drives down a street and turns left](docs/demo.gif)

*A 20-second recorded drive at real speed. Green is road, orange is sidewalk or grass, red is an obstacle, and the blue line is the car's path. Made from Audi A2D2 data.*

- **Own network:** a 1.34M-parameter segmentation model, designed here and trained from scratch on [A2D2](https://a2d2-dataset.github.io/)
- **Near U-Net accuracy, much faster:** 84.4% navigation mIoU on the test drives, against 86.7% for a 7.76M-parameter U-Net trained the same way
- **Stays current:** a newest-frame slot drops old frames when the model is slower than the camera. Processing every frame instead left the map 7 to 11 seconds behind

## How it works

```mermaid
flowchart LR
    A[Camera thread<br/>replays the drive at recorded speed] --> B[Newest-frame slot<br/>keeps one frame, counts drops]
    B --> C[Model thread<br/>labels the image]
    C --> D[Queue of 2]
    D --> E[Map thread<br/>looks up labels at LiDAR points,<br/>updates the map]
    E --> F[Costmap]
```

1. The network gives five class scores at a quarter of its 512x320 input size.
2. LiDAR points are projected into the image. Scores are looked up only at those points, not at every pixel.
3. The labeled points vote in a 200 x 200 m map with 0.2 m cells. Moving objects are forgotten after 2 seconds.
4. LiDAR has the last word: if something stands above the road, the cell is an obstacle even if the camera called it road.

A watchdog marks the map stale when it is more than 300 ms old, for example because the model froze. It caught all three test freezes.

LiDAR is never an input to the network. [docs/NETWORK.md](docs/NETWORK.md) explains each layer.

## Results

Test drives are from days the networks never trained on. Map mIoU is agreement with a map built from human image labels, not a surveyed map.

| | U-Net baseline | This network |
|---|---:|---:|
| Parameters | 7.76M | 1.34M |
| Image navigation mIoU (test) | 86.7% | 84.4% |
| Map mIoU (test) | 84.5% | 80.7% |
| Obstacle cells called drivable (test) | 0.9% | 0.9% |
| Map updates per second | 3.0-3.1 | 19.0-20.9 |
| Map age, 95th percentile | 395-406 ms | 89-117 ms |
| Camera frames dropped | 89-90% | 30-36% |

Speed: Core Ultra 9 288V laptop, WSL, 4 model threads, plugged in, 600 frames, two runs for the U-Net and three for this network. Two of the three runs met the 100 ms target. The gain comes from the small network and the newest-frame slot; giving the map its own thread showed no clear speedup. All results, including the smaller models: [docs/RESULTS.md](docs/RESULTS.md).

## Run it

Linux or WSL, with Python 3.12 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"   # about 5 GB, mostly PyTorch
pytest
```

The tests need no dataset. The live replay needs three things that are not in this repo:

- **A drive:** camera images, LiDAR and bus signals from A2D2's August 10, 2018 recording, as `drive/camera`, `drive/lidar`, `drive/metadata` (the camera JSON files) and `drive/bus.json`
- **Calibration:** A2D2's `cams_lidars.json`
- **Weights:** see "Train the network" below. Without `--checkpoint`, step 2 still measures speed, but the map is meaningless.

```bash
# 1. Work out the car's position at each frame
python -m tools.build_poses --bus drive/bus.json --camera-info drive/metadata --out poses.csv

# 2. Replay at camera speed and measure
python -m tools.run_live --drive drive --poses poses.csv --calibration cams_lidars.json \
    --model large --checkpoint large_best.pt

# 3. Record the map as a GIF
python -m tools.make_demo --drive drive --poses poses.csv --calibration cams_lidars.json \
    --checkpoint large_best.pt --out outputs/demo.gif
```

`python -m tools.run_freeze` takes the same options as step 2 and runs the watchdog test.

### Train the network

Training runs on a free Kaggle GPU, in the notebooks under `training/kaggle/`. They download this repo and run `training/train.py`.

```bash
pip install -e ".[kaggle]"
kaggle auth login
sed -i "s/YOUR_NAME/your-kaggle-name/" training/kaggle/*/kernel-metadata.json

kaggle kernels push -p training/kaggle/prepare   # let each one finish before the next
kaggle kernels push -p training/kaggle/train --accelerator NvidiaTeslaT4
kaggle kernels push -p training/kaggle/score --accelerator NvidiaTeslaT4
```

The weights are saved as `models/large_best.pt` in the training notebook's output. [docs/DATA.md](docs/DATA.md) describes the data and the split.

## ROS 2

[ros2/](ros2/README.md) has a ROS 2 Jazzy node that reads camera, LiDAR and position topics and publishes a `nav_msgs/OccupancyGrid`. Each vehicle gets its own settings file. The node made about 9-14 maps per second with a p95 map age of 124-217 ms, so it is slower than the plain replay and misses the 100 ms target.

It was also tried on a drive from a second dataset, [Argoverse 2](https://www.argoverse.org/), without retraining: 97.7% of the cells it called road were inside the street map's drivable area. It was weaker around America's yellow center lines. Details: [docs/RESULTS.md](docs/RESULTS.md).

![Camera, network labels and costmap on a Pittsburgh street](docs/demo_argoverse.webp)

*A 16-second drive at real speed ([full-quality MP4, 8.5 MB](https://github.com/jayceeasparagus/realtime-semantic-costmap/raw/main/docs/demo_argoverse.mp4)), recorded live with the threaded replay (not the ROS 2 node). In this run the 95th percentile map age was 193 ms and 5 of 157 frames were dropped. Data (c) 2021 Argo AI, LLC ([Argoverse 2](https://www.argoverse.org/)), modified. Video: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).*

To make it, follow the Argoverse steps in [ros2/README.md](ros2/README.md) up to the download (ROS is not needed), then:

```bash
pip install -e ".[argoverse]"
python -m tools.make_demo --argoverse data/argoverse --checkpoint large_best.pt --out outputs/demo_argoverse.mp4
```

The tool writes an older MPEG-4 format that most browsers cannot play. The copy in `docs/` was converted to H.264.

## Folders

| Folder | What is in it |
|---|---|
| `src/costmap/` | The core: network, LiDAR projection, lookup, map, live threads |
| `training/` | Training, scoring and the Kaggle notebooks |
| `tools/` | Data preparation, live timing, demo recording |
| `ros2/` | ROS 2 node, settings and bag tools |
| `tests/` | Automatic checks |
| `splits/` | Which drives are used for training, validation and testing |
| `docs/` | Data, network explanation, results |

## Limits

- It has run on recorded drives only, never on a vehicle. The timing is soft real-time: deadlines are measured, not guaranteed.
- One front camera, trained on German roads only. The live timings above come from one 20-second drive.
- The car's position comes from speed and turn rate, so it drifts over long drives.
- Static obstacles are the weakest map class (68.9% IoU, against 76.0% for the U-Net).
- Moving objects leave a short trail on the map until they are forgotten.

## License and credit

The code is under the [MIT License](LICENSE). The demo files in `docs/` come from the datasets below and keep their licenses.

Data: [Audi A2D2](https://a2d2-dataset.github.io/), [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/). No A2D2 files are included here. The map in `docs/demo.gif` was computed from its recordings.

Second dataset: [Argoverse 2](https://www.argoverse.org/), (c) 2021 Argo AI, LLC, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). `docs/demo_argoverse.mp4` and `docs/demo_argoverse.webp` show its camera images with labels and a map added, so they are shared under the same license, for non-commercial use.
