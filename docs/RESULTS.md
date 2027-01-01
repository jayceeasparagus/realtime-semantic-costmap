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

## Live replay (draft)

600 recorded frames at camera speed on a laptop CPU (Core Ultra 9 288V, WSL, 4 model threads, plugged in). A range means several runs. **Draft:** these use the stand-in newest-frame slot and will be measured again with the final one.

| Model | Version | Runs | Updates/s | p95 map age (ms) | Over 100 ms | Dropped |
|---|---|---:|---:|---:|---:|---:|
| Full U-Net | in order | 1 | 3.1 | 165420 | 100.0% | 0% |
| Full U-Net | newest, one worker | 1 | 3.1 | 399 | 100.0% | 90% |
| Full U-Net | newest, overlapping | 1 | 3.2 | 390 | 100.0% | 89% |
| Half-width U-Net | in order | 1 | 9.3 | 42208 | 99.8% | 0% |
| Half-width U-Net | newest, one worker | 1 | 9.1 | 157 | 95.6% | 70% |
| Half-width U-Net | newest, overlapping | 1 | 10.0 | 149 | 99.0% | 66% |
| **Large (chosen)** | in order | 3 | 18.7-21.7 | 7251-11774 | 98.7-100.0% | 0% |
| **Large (chosen)** | newest, one worker | 3 | 19.1-21.3 | 81-89 | 0.5-1.8% | 29-36% |
| **Large (chosen)** | newest, overlapping | 3 | 20.4-23.8 | 82-93 | 0.2-0.5% | 20-32% |
| Medium | in order | 2 | 25.6-30.0 | 328-3425 | 44.7-96.5% | 0% |
| Medium | newest, one worker | 2 | 27.7-29.3 | 63-69 | 0.2-0.5% | 2-8% |
| Medium | newest, overlapping | 2 | 29.6-29.9 | 54-62 | 0.0-0.2% | 0-2% |

Skipping old frames is what keeps the map current. The separate map thread has not shown a clear speedup.

### Tried and removed: shrinking images on the camera thread

The idea was to shrink the next image while the model is busy. In a short draft test (large, 150 frames, two rounds, order swapped), it did not help: p95 map age was 108 and 128 ms, against 75 and 100 ms without it. The second round was slower for both versions.
