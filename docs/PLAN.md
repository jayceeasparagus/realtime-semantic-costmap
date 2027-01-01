# Plan

**Question:** how fast can a semantic costmap run on a laptop CPU without losing map quality?

## Design

```text
Replay thread -> [newest-frame slot] -> Model thread -> [small queue] -> Map thread -> costmap
```

- The model is a small segmentation network, designed here and trained from scratch. It sees camera images only.
- LiDAR is used only to place the predicted labels on the map.
- Classes are looked up only where LiDAR points land, not for every camera pixel.
- Replay runs at the sensor's recorded speed. Old frames are dropped and counted when the model falls behind.
- The baseline is a U-Net trained on the same split with the same recipe.

Core function, kept free of file reading and drawing so ROS 2 can call it later:

```text
process(image, lidar_points, pose, timestamp) -> costmap
```

Time comes from frame timestamps. Calibration and settings are passed in.

## Targets (not results)

- Navigation mIoU within 3 points of the retrained U-Net
- 10 map updates per second, with p95 latency under 100 ms
- Stretch: 30 updates per second

## Roadmap

| Phase | Share | Finished when |
|---|---:|---|
| 0. Setup | 5% | One labeled frame lines up with its LiDAR points |
| 1. Data | 15% | The split is saved and no scene is in two sets |
| 2. U-Net baseline | 10% | Test accuracy and laptop speed are recorded |
| 3. Small network | 20% | One size is chosen using validation data only |
| 4. LiDAR map | 15% | Point lookup matches full-size lookup, and the map is scored |
| 5. Real-time threading | 20% | A full drive is replayed at recorded speed with timings |
| 6. Demo and README | 15% | Someone else can build and run it |
| ROS 2 wrapper | Bonus | **Done.** The node publishes the same costmap as the core |

## Phase 3 experiment: is a smaller U-Net enough?

Time a half-width U-Net (16 base channels instead of 32) next to the small network designs, on the same laptop CPU, frames and thread count. If its speed is close to theirs, train it with the same recipe and compare accuracy too.

## Dataset: A2D2 (road driving)

- The full labeled data stays on Kaggle, where training runs.
- The laptop keeps one labeled sample and the unlabeled 600-frame drive, for speed tests and the demo.
- 31,448 labeled front-camera frames from 23 scenes, shrunk to 512x320. All of them opened without errors.
- Masks keep the original 55 classes. Group them into five at training time.
- The split is fixed in `splits/a2d2.json`. Whole days stay together, so no day is in two sets.

| Set | Days | Frames | Frames without LiDAR |
|---|---|---:|---:|
| Train | Sep 25, Oct 8, Nov 8, Dec 4 | 21,505 | 1,880 |
| Validation | Oct 16 | 4,974 | 918 |
| Test | Aug 7, Aug 10, Nov 7 | 4,969 | 13 |

- December 4 has little LiDAR, so it is used only for image training.
- The demo drive is from August 10, a test day, so the model never trains on that day.
- Scores on this split cannot be compared with the old project's scores.
- Credit Audi's A2D2 dataset. Do not redistribute changed copies of it (CC BY-ND 4.0).

## Parked until the core project is finished

Do not start these before Phase 6 is done. The three planned threads (camera, model, map) stay in Phase 5.

1. CPU pinning: does giving the model its own cores lower p95 latency?
2. Watchdog: **done**. It marks the map stale when a stage freezes. What a robot does then is up to the robot.
3. Reused buffers: measure memory use and timing spikes.
4. Slowdown test: replay under extra CPU load.
5. Run on a small board (board not chosen yet).
6. Optional: the newest-frame slot in C with pthreads, as one file, not a rewrite.
