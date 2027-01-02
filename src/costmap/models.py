"""Segmentation networks. Input: (N, 3, H, W). Output: class scores (N, 5, h, w).

The U-Net answers at full size. CostmapNet answers at 1/4 size, which is enough
because the map only reads scores where LiDAR points land.
"""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(inputs, outputs):
    layers = []
    for channels in (inputs, outputs):
        layers += [
            nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """The baseline: same layers as the old project's U-Net."""

    def __init__(self, num_classes=5, base=32):
        super().__init__()
        widths = [base * 2**i for i in range(5)]
        self.down = nn.ModuleList(
            conv_block(a, b) for a, b in zip([3, *widths[:-1]], widths)
        )
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(w, w // 2, 2, stride=2, bias=False) for w in widths[:0:-1]
        )
        self.merge = nn.ModuleList(conv_block(w, w // 2) for w in widths[:0:-1])
        self.classifier = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        skips.pop()
        for up, merge in zip(self.up, self.merge):
            x = merge(torch.cat([up(x), skips.pop()], dim=1))
        return self.classifier(x)


def conv(inputs, outputs, size=3, stride=1, groups=1, relu=True):
    layers = [
        nn.Conv2d(inputs, outputs, size, stride, size // 2, groups=groups, bias=False),
        nn.BatchNorm2d(outputs),
    ]
    return nn.Sequential(*layers, nn.ReLU(inplace=True)) if relu else nn.Sequential(*layers)


class CheapBlock(nn.Module):
    """Depthwise separable convolution.

    Step 1 looks at each channel's neighborhood on its own. Step 2 mixes the
    channels at each pixel. Together they cost far less than one normal layer.
    """

    def __init__(self, inputs, outputs, stride=1, size=3):
        super().__init__()
        self.spatial = conv(inputs, inputs, size, stride, groups=inputs)
        self.mix = conv(inputs, outputs, 1, relu=False)
        self.keep = stride == 1 and inputs == outputs

    def forward(self, x):
        y = self.mix(self.spatial(x))
        return F.relu(x + y if self.keep else y)


class CostmapNet(nn.Module):
    """Small network designed for a laptop CPU."""

    def __init__(self, num_classes=5, widths=(16, 32, 64, 128), depth=(2, 3, 4)):
        super().__init__()
        first, quarter, eighth, sixteenth = widths
        # Shrink early: most of the speed comes from here.
        self.stem = nn.Sequential(conv(3, first, stride=2), CheapBlock(first, quarter, stride=2))
        self.detail = nn.Sequential(*[CheapBlock(quarter, quarter) for _ in range(depth[0])])
        self.middle = nn.Sequential(
            CheapBlock(quarter, eighth, stride=2),
            *[CheapBlock(eighth, eighth) for _ in range(depth[1])],
        )
        # Larger 5x5 windows at 1/16 size see wide areas cheaply.
        self.scene = nn.Sequential(
            CheapBlock(eighth, sixteenth, stride=2),
            *[CheapBlock(sixteenth, sixteenth, size=5) for _ in range(depth[2])],
        )
        # One average of the whole image tells every pixel what kind of scene it is in.
        self.overview = nn.Conv2d(sixteenth, sixteenth, 1)
        # Climb back up, adding sharper detail at each step.
        self.scene_to_eighth = conv(sixteenth, eighth, 1, relu=False)
        self.fuse_eighth = CheapBlock(eighth, eighth)
        self.eighth_to_quarter = conv(eighth, quarter, 1, relu=False)
        self.fuse_quarter = nn.Sequential(CheapBlock(quarter, quarter), CheapBlock(quarter, quarter))
        self.classifier = nn.Conv2d(quarter, num_classes, 1)

    def forward(self, x):
        detail = self.detail(self.stem(x))
        middle = self.middle(detail)
        scene = self.scene(middle)
        scene = scene * torch.sigmoid(self.overview(scene.mean((2, 3), keepdim=True)))
        up = F.interpolate(self.scene_to_eighth(scene), size=middle.shape[2:], mode="bilinear")
        middle = self.fuse_eighth(F.relu(up + middle))
        up = F.interpolate(self.eighth_to_quarter(middle), size=detail.shape[2:], mode="bilinear")
        return self.classifier(self.fuse_quarter(F.relu(up + detail)))


MODELS = {
    "unet": UNet,
    "unet16": partial(UNet, base=16),
    "small": partial(CostmapNet, widths=(16, 32, 64, 128), depth=(2, 3, 4)),
    "medium": partial(CostmapNet, widths=(24, 64, 128, 224), depth=(2, 4, 6)),
    "large": partial(CostmapNet, widths=(32, 96, 192, 320), depth=(3, 5, 7)),
}


def load_model(name, checkpoint=None):
    """Build a network, with trained weights if a checkpoint is given."""
    model = MODELS[name]()
    if checkpoint:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["weights"])
    return model.eval()
