# Results

Every number here was measured. The model was chosen on the validation drives **before** the test drives were scored.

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
