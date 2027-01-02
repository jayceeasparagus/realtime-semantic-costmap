# Training data: A2D2

31,448 labeled front-camera frames from 23 drives of [Audi's A2D2](https://a2d2-dataset.github.io/), shrunk to 512x320. The 55 original classes are grouped into five when training starts (see `src/costmap/classes.py`).

The split is fixed in `splits/a2d2.json`. Whole days stay together, so near-identical frames never end up in two sets.

| Set | Days (2018) | Frames | Frames without LiDAR |
|---|---|---:|---:|
| Train | Sep 25, Oct 8, Nov 8, Dec 4 | 21,505 | 1,880 |
| Validation | Oct 16 | 4,974 | 918 |
| Test | Aug 7, Aug 10, Nov 7 | 4,969 | 13 |

- The network learns from images only. Frames without LiDAR are left out of the map scores.
- The live replay and the map GIF use a separate unlabeled drive from August 10, which is a test day.
- A2D2's license (CC BY-ND 4.0) does not allow sharing changed copies, so the prepared data must stay private.
