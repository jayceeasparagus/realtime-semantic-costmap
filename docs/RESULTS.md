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
