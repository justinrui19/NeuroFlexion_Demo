"""
EEGNet-8,2 (Lawhern et al., 2018) for a 14 × 768 window. 2,610 trainable parameters.

    stage                 output          parameters
    temporal conv         8 × 14 × 769    1,024     eight 128-sample (0.5 s) filters
    batch norm                            16
    spatial conv          16 × 1 × 769    224       two 14-channel filters per temporal filter
    batch norm, ELU                       32
    average pool 4        16 × 1 × 192
    separable conv        16 × 1 × 193    256 + 256
    batch norm, ELU                       32
    average pool 8        16 × 1 × 24
    dense                 2               770       16 × 24 = 384 features

PyTorch is only needed for training. The live system runs the exported ONNX file.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import N_CH, WIN


class EEGNet(nn.Module):
    def __init__(self, n_ch=N_CH, n_samples=WIN, n_classes=2, f1=8, depth=2, kernel=128, dropout=0.5):
        super().__init__()
        f2 = f1 * depth
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel), padding=(0, kernel // 2), bias=False),
            nn.BatchNorm2d(f1))
        self.spatial = nn.Sequential(
            nn.Conv2d(f1, f2, (n_ch, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.separable = nn.Sequential(
            nn.Conv2d(f2, f2, (1, 16), padding=(0, 8), groups=f2, bias=False),
            nn.Conv2d(f2, f2, 1, bias=False),
            nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        self.classify = nn.Linear(f2 * ((n_samples + 1) // 4 // 8), n_classes)

    def forward(self, x):                       # x: (batch, channels, samples), already scaled
        x = self.separable(self.spatial(self.temporal(x.unsqueeze(1))))
        return self.classify(x.flatten(1))

    def limit_weights(self, limit=0.25):
        """Max-norm constraint on the dense layer, as in the original paper."""
        with torch.no_grad():
            self.classify.weight.copy_(torch.renorm(self.classify.weight, 2, 0, limit))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
