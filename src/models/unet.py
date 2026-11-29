"""Standard U-Net adapted from the official FFHQ-Wrinkle reference model.

Source architecture:
https://github.com/labhai/ffhq-wrinkle-dataset/tree/main/unet

That implementation attributes https://github.com/milesial/Pytorch-UNet
(GPLv3). This local adaptation keeps the reference four-level encoder/decoder,
bilinear upsampling, and skip connections while exposing typed configuration.
No attention or other enhanced modules are added.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Extract local features with two Conv-BatchNorm-ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None) -> None:
        super().__init__()
        middle = mid_channels or out_channels
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, middle, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(middle),
            nn.ReLU(inplace=True),
            nn.Conv2d(middle, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Down(nn.Module):
    """Downsample spatially so the encoder can learn broader facial context."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Up(nn.Module):
    """Upsample and fuse encoder detail through a U-Net skip connection."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True) -> None:
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, decoder: torch.Tensor, encoder: torch.Tensor) -> torch.Tensor:
        decoder = self.up(decoder)
        diff_y = encoder.size(2) - decoder.size(2)
        diff_x = encoder.size(3) - decoder.size(3)
        decoder = F.pad(
            decoder,
            [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
        )
        return self.conv(torch.cat([encoder, decoder], dim=1))


class UNet(nn.Module):
    """Map masked RGB faces to two-class per-pixel wrinkle logits.

    The encoder compresses resolution to learn context, the decoder restores
    dense spatial predictions, and skip connections retain the fine detail
    needed for thin wrinkle structures.
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 64,
        bilinear: bool = True,
    ) -> None:
        super().__init__()
        factor = 2 if bilinear else 1
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.bilinear = bilinear
        self.inc = DoubleConv(input_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16 // factor)
        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)
        self.outc = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


def build_unet(config: dict[str, Any], device: torch.device) -> UNet:
    """Build the configured baseline U-Net without changing its state-dict layout."""
    return UNet(
        input_channels=config["input_channels"],
        num_classes=config["num_classes"],
        base_channels=config["base_channels"],
        bilinear=config["bilinear"],
    ).to(device)
