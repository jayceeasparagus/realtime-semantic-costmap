"""Segmentation networks. Input: (N, 3, H, W). Output: class scores (N, 5, H, W)."""

import torch
from torch import nn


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


MODELS = {"unet": UNet}
