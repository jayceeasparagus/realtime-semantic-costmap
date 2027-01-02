# Results

Every number here was measured. The model was chosen on the validation drives **before** the test drives were scored.

Targets, set before training: within 3 points of the U-Net's image navigation mIoU, 10 map updates per second, and a p95 map age under 100 ms.

## Validation (4,974 frames, October 16 drives)

Map mIoU is agreement with a map built from the human image labels, not accuracy against a surveyed map.

| Model | Parameters | Image navigation mIoU | Map mIoU | Obstacle cells called drivable |
|---|---:|---:|---:|---:|
| Full U-Net | 7.76M | 87.2% | 83.0% | 0.8% |
| Half-width U-Net | 1.94M | 85.4% | 81.0% | 1.0% |
| **Large (chosen)** | 1.34M | 84.7% | 80.2% | 1.3% |
| Medium | 0.58M | 83.0% | 77.8% | 1.4% |
| Small | 0.15M | 79.5% | 73.8% | 1.8% |

## Choice

Rule, set before training: the fastest model within 3 points of the full U-Net's image navigation mIoU. Large is 2.5 points behind. Medium (4.2) and small (7.7) miss the limit. The half-width U-Net is more accurate than large, but missed the 100 ms limit in the live replay.

## Test (4,969 frames, August 7, August 10 and November 7 drives)

Scored once, after the choice above was committed.

| Model | Image navigation mIoU | Map mIoU | Obstacle cells called drivable |
|---|---:|---:|---:|
| Full U-Net | 86.7% | 84.5% | 0.9% |
| **Large (chosen)** | **84.4%** | **80.7%** | **0.9%** |

| Image IoU by class | Full U-Net | Large |
|---|---:|---:|
| Drivable | 93.6% | 92.8% |
| Non-drivable | 88.4% | 85.2% |
| Static obstacle | 81.5% | 76.6% |
| Moving obstacle | 83.4% | 83.1% |

The weakest map class for large is static obstacles: 68.9%, against 76.0% for the U-Net.

## Live replay

600 recorded frames (20 seconds) at camera speed on a laptop CPU (Core Ultra 9 288V, WSL, 4 model threads, plugged in). Map age is the time from a frame's arrival to the finished map. A range covers all runs, and the order of the versions was reversed every other run.

| Model | Version | Runs | Updates/s | p95 map age (ms) | Over 100 ms | Dropped |
|---|---|---:|---:|---:|---:|---:|
| Full U-Net | newest, one worker | 2 | 3.0-3.2 | 365-377 | 100.0% | 89-90% |
| Full U-Net | newest, overlapping | 2 | 3.0-3.1 | 395-406 | 100.0% | 89-90% |
| Half-width U-Net | newest, one worker | 2 | 7.2-9.2 | 144-228 | 95.9-100.0% | 69-76% |
| Half-width U-Net | newest, overlapping | 2 | 8.9-9.4 | 155-169 | 100.0% | 68-70% |
| **Large (chosen)** | in order | 3 | 18.9-21.8 | 7288-11000 | 98.5-99.7% | 0% |
| **Large (chosen)** | newest, one worker | 3 | 17.6-19.8 | 87-128 | 0.5-12.5% | 34-42% |
| **Large (chosen)** | newest, overlapping | 3 | 19.0-20.9 | 89-117 | 0.5-9.9% | 30-36% |
| Medium | newest, one worker | 2 | 28.9-29.5 | 56-65 | 0.0-0.2% | 2-4% |
| Medium | newest, overlapping | 2 | 29.1-29.8 | 59-70 | 0.0% | 1-3% |

- Large met the update target (10 per second) in every run. It met the p95 target (under 100 ms) in two of three runs, at 89 and 91 ms. The other run reached 117 ms. Both threaded versions were slower in that round; the cause was not found.
- Skipping old frames is what keeps the map current. In order, large fell 7 to 11 seconds behind.
- The separate map thread has not shown a clear speedup for large.

### Tried and removed: shrinking images on the camera thread

The idea was to shrink the next image while the model is busy. In a short draft test (large, 150 frames, two rounds, order swapped), it did not help: p95 map age was 108 and 128 ms, against 75 and 100 ms without it. The second round was slower for both versions.

## Watchdog

The map is marked stale when its camera frame is more than 300 ms old (three missed 100 ms deadlines, set before the test). Tested with the large network on the full 20-second drive, with the model thread put to sleep for 2 seconds (a simulated freeze).

| Check | Result |
|---|---|
| Freezes caught | 3 of 3 |
| Alarm after the map passed the limit | 0.1-0.2 ms |
| Alarm after the freeze began | 219-247 ms |
| Map fresh again after the freeze ended | 237-245 ms |
| Normal drives with no alarm | 5 of 7 |

The alarms in the other two normal drives were not mistakes: the map really was over the limit, by up to 189 ms. Four repeat drives had none, so the laptop slows down now and then. The cause was not found.

The watchdog runs inside the same program, so it cannot catch the whole program freezing.

## ROS 2 node

The node was started with `ros2 launch` and fed from a ROS bag.

- **Same answer as the core:** over 60 full-size A2D2 frames sent one at a time, 0 of 495,941 known cells were different.
- **Speed on A2D2** (300 half-size frames at 30 per second, five launches): 92-139 maps in 10 seconds, or about 9-14 per second. Median map age was 82-98 ms and p95 124-217 ms, counted from when the node received the frame. This is slower than the plain replay (19-21 per second) and misses the 100 ms target. ROS message handling shares Python's lock with the model thread.
- Two settings helped: PyTorch helper threads that sleep instead of spin while waiting, and shorter turns between Python threads. In short trials (1-2 runs each), maps in 10 seconds were 47 with neither, 37 with only the second, 90 and 140 with only the first, and 165 and 178 with both. The five launches above have both and were slower than those trials, so speed varies a lot from run to run.

## Second dataset: Argoverse 2 (one recording)

One 16-second drive in Pittsburgh, USA (log `02678d04`, 157 picture and scan pairs). The network was **not** retrained. Only the settings file changed: height limits for this car, map size and image crop, set before looking at results.

The map was compared with the drivable area in Argoverse's own street map. That map has no cars, poles or trees, so obstacles are not scored.

| Check (0.2 m cells, all pairs used) | Result |
|---|---:|
| Cells called road that are inside the drivable area | 97.7% |
| Flat cells inside the drivable area that are called road | 86.9% |
| Flat cells outside the drivable area that are called non-drivable | 95.8% |
| For comparison: flat cells that are inside the drivable area | 67.1% |

- At real speed (10 scans per second, two runs) the node made 152 and 154 maps from 157 pairs, with a p95 map age of 148-156 ms.
- **Main mistake:** it calls parts of the road near yellow center lines, and patches of the far lane, non-drivable. The training roads were all German, where permanent lines are normally white, so this is a likely cause, but it was not tested.
- This is one short, sunny drive. It shows that the pipeline works with another car and camera, not how accurate it is in general.
