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
| ROS 2 wrapper | Bonus | The node publishes the same costmap as the core |

## Dataset: A2D2 (road driving)

- The full labeled data stays on Kaggle, where training runs.
- The laptop keeps one labeled sample and the unlabeled 600-frame drive, for speed tests and the demo.
- Split by scene, never by random frames.
- Credit Audi's A2D2 dataset. Do not redistribute changed copies of it (CC BY-ND 4.0).
