"""Compact audio CNN for SmartEars baseline (target: <100 KB int8 for ESP32-S3)."""

from __future__ import annotations

import torch
import torch.nn as nn


class SepConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, pool: bool = True):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, kernel_size=3, padding=1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return self.pool(x)


class SmallAudioCNN(nn.Module):
    """Log-mel (1,64,313) -> 3 classes. Roughly 20k parameters at width 24."""

    def __init__(self, n_classes: int = 3, width: int = 24, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block1 = SepConvBlock(width, width * 2)
        self.block2 = SepConvBlock(width * 2, width * 4)
        self.block3 = SepConvBlock(width * 4, width * 4, pool=False)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.head(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
