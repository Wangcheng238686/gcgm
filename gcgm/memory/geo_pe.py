"""2D geospatial positional encoding (GeoPE).

Replaces SAM2's temporal memory positional encoding (`maskmem_tpos_enc`,
refs/sam2/sam2/modeling/sam2_base.py:133) with a function of the *relative
global offset* between the current instance and a retrieved memory:

    PE_ij = MLP([Fourier(dx, dy), log d, sin/cos theta, log scale ratio])

Two heads share one feature trunk:
  - for_memory : added to maskmem spatial pos-enc   (mem_dim, default 64)
  - for_pointer: pos-enc of trailing obj_ptr tokens (mem_dim)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class GeoPositionalEncoding(nn.Module):
    def __init__(self, out_dim: int = 64, n_freq: int = 8, ref: float = 1024.0,
                 hidden_dim: int = 64):
        super().__init__()
        self.out_dim = out_dim
        self.n_freq = n_freq
        self.ref = ref
        # trunk input dims: dxy (2) + 4*n_freq (fourier dx,dy)
        #             + 4 (log d, sin th, cos th, log scale ratio)
        in_dim = 4 * n_freq + 6
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(inplace=True),
        )
        self.head_memory = nn.Linear(hidden_dim, out_dim)
        self.head_pointer = nn.Linear(hidden_dim, out_dim)

    # -- raw features -------------------------------------------------------
    def _features(self, delta_xy: torch.Tensor, scale_ratio: torch.Tensor) -> torch.Tensor:
        dxy = delta_xy.to(torch.float32) / self.ref
        feats = [dxy]
        freqs = torch.pow(2.0, torch.arange(self.n_freq, dtype=torch.float32,
                                            device=delta_xy.device)) * math.pi
        for f in freqs:
            feats += [torch.sin(f * dxy[:, 0:1]), torch.cos(f * dxy[:, 0:1]),
                      torch.sin(f * dxy[:, 1:2]), torch.cos(f * dxy[:, 1:2])]
        d = torch.linalg.norm(delta_xy.to(torch.float32), dim=-1, keepdim=True)
        theta = torch.atan2(delta_xy[:, 1:2].to(torch.float32),
                            delta_xy[:, 0:1].to(torch.float32) + 1e-8)
        feats += [torch.log1p(d) / math.log1p(self.ref),
                  torch.sin(theta), torch.cos(theta),
                  torch.log(torch.clamp(scale_ratio.to(torch.float32).unsqueeze(-1)
                                        if scale_ratio.dim() == 1
                                        else scale_ratio.to(torch.float32),
                                        0.1, 10.0))]
        return torch.cat(feats, dim=-1)

    # -- heads ----------------------------------------------------------------
    def for_memory(self, delta_xy: torch.Tensor, scale_ratio: torch.Tensor) -> torch.Tensor:
        """[N,2] global-pixel offsets -> [N, out_dim] additive PE for spatial
        memory tokens."""
        return self.head_memory(self.trunk(self._features(delta_xy, scale_ratio)))

    def for_pointer(self, delta_xy: torch.Tensor, scale_ratio: torch.Tensor) -> torch.Tensor:
        """PE for trailing object-pointer tokens (RoPE-exempt channel)."""
        return self.head_pointer(self.trunk(self._features(delta_xy, scale_ratio)))

    # convenience: single-entry helpers used by GeoSAM2Base -------------------
    def memory_pe_2d(self, pe_1d: torch.Tensor, delta_xy: torch.Tensor,
                     scale_ratio: torch.Tensor) -> torch.Tensor:
        """Broadcast a per-memory PE over its spatial token grid.

        pe_1d: [mem_dim] (e.g. per-edge PE); returns [1, mem_dim] for adding
        to a flattened [T, B, mem_dim] memory stream as `pe.view(1,1,-1)`.
        """
        return self.for_memory(delta_xy[None], scale_ratio[None])[0]
