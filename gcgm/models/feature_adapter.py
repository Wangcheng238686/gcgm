"""FPNLevelAdapter: SAM2's 3-level FPN (stride 4/8/16) -> mmdet 5-level pyramid
(stride 4/8/16/32/64) for RPN + RoI heads.

This replaces RSPrompter's RSFeatureAggregator + RSSimpleFPN stack
(refs/rsprompter/mmdet/rsprompter/models.py:988,1278): SAM2's neck already
emits a proper pyramid, so only the two coarse levels need synthesis.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class FPNLevelAdapter(nn.Module):
    def __init__(self, in_channels: int = 256, out_channels: int = 256,
                 strides: List[int] = (4, 8, 16)):
        super().__init__()
        self.strides = list(strides)
        self.lateral = nn.ModuleList(
            nn.Conv2d(in_channels, out_channels, 1) for _ in self.strides)
        self.downsample = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1),
                nn.GroupNorm(32, out_channels), nn.ReLU(inplace=True),
            ) for _ in range(2)  # s16 -> s32 -> s64
        ])
        self.smooth = nn.ModuleList(
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in range(len(self.strides) + 2))

    def forward(self, fpn: List[torch.Tensor]) -> List[torch.Tensor]:
        if len(fpn) != len(self.strides):
            raise ValueError(f"expected {len(self.strides)} levels, got {len(fpn)}")
        outs = [smooth(lat(x))
                for smooth, lat, x in zip(self.smooth, self.lateral, fpn)]
        x = outs[-1]
        for ds, sm in zip(self.downsample, self.smooth[len(self.strides):]):
            x = ds(x)
            if x.shape[-1] < 4:  # guard against degenerate tiny levels
                x = F.interpolate(x, scale_factor=2, mode="nearest")
            outs.append(sm(x))
        return outs  # strides [4, 8, 16, 32, 64]
