# How CostmapNet works (large version)

Input is a 512x320 image. Output is five class scores at 128x80, one quarter of the size.

| Step | Output size | Channels | What it does | Why |
|---|---|---:|---|---|
| Stem | 1/4 | 96 | Shrinks the image twice right away | Later layers handle 16x fewer pixels |
| Detail | 1/4 | 96 | 3 cheap blocks | Keeps edges and small things, like poles |
| Middle | 1/8 | 192 | 1 shrinking block, then 5 cheap blocks | Learns parts of objects |
| Scene | 1/16 | 320 | 1 shrinking block, then 7 cheap blocks with 5x5 windows | Sees wide areas, cheaply at this size |
| Overview | one value per channel | 320 | Averages the whole image, then turns each channel up or down | Tells every pixel what kind of scene it is in |
| Fuse | 1/8, then 1/4 | 192, then 96 | Enlarges, adds the sharper layer, and cleans up | Puts detail back |
| Classifier | 1/4 | 5 | One score per class | LiDAR lookup blends these scores at each point |

## The cheap block

A normal 3x3 layer mixes space and channels together. A depthwise separable block splits the job:

1. **Spatial:** each channel looks at its own 3x3 area.
2. **Mix:** a 1x1 layer combines the channels at each pixel.

For 96 channels in and out, a normal layer does 96 x 96 x 9 = 82,944 multiplies per pixel. The cheap block does 96 x 9 + 96 x 96 = 10,080, about 8x fewer.

When the input and output match, the block adds its input to its output. This shortcut helps deep networks train.

## Where the ideas come from

Cheap blocks: MobileNet. Early shrinking, then joining detail and scene: Fast-SCNN. Joining sharp and deep layers: U-Net. The channel gate is similar to Squeeze-and-Excitation.
