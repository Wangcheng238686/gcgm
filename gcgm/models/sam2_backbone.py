"""SAM2 backbone wrapper for GCGM.

Wraps `build_sam2` (refs/sam2/sam2/build_sam.py:71). Two build modes:
- P0 (first pass / training): ``num_maskmem=0`` -> SAM2 runs as a pure image
  model (refs/sam2/sam2/modeling/sam2_base.py:515 skips memory fusion).
- P2+ (second pass): full memory model, wrapped as GeoSAM2Base (geo_base.py).

`forward` returns the multi-level FPN features (stride 4/8/16, 256ch, with
level-0/1 already projected by conv_s0/conv_s1 when the config enables
high-res features -- sam2_base.py:470-478) plus the stride-16 feature map and
its positional encoding, which downstream heads consume.

sam2 is imported lazily so this module stays importable without the package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn

# ImageNet-style normalisation used by SAM2's own predictors
_SAM2_PIXEL_MEAN = (123.675, 116.28, 103.53)
_SAM2_PIXEL_STD = (58.395, 57.12, 57.375)


@dataclass
class SAM2Feat:
    """Output of the SAM2 image encoder, one tile/crop."""
    fpn: List[torch.Tensor]       # [s4, s8, s16], each [B,256,H,W]
    pos: List[torch.Tensor]       # matching positional encodings
    pix: torch.Tensor             # stride-16 map [B,256,64,64] (1024 input)
    pix_pos: torch.Tensor         # pos-enc of `pix`, [B,256,64,64]

    def detach_cpu(self) -> "SAM2Feat":
        return SAM2Feat(
            fpn=[f.detach().cpu() for f in self.fpn],
            pos=[p.detach().cpu() for p in self.pos],
            pix=self.pix.detach().cpu(), pix_pos=self.pix_pos.detach().cpu())


def normalize_image_uint8(image: "np.ndarray") -> torch.Tensor:
    """HWC uint8 RGB -> [1,3,H,W] float tensor in SAM2's expected normalisation."""
    import numpy as np

    x = torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1)
    mean = torch.tensor(_SAM2_PIXEL_MEAN).view(3, 1, 1)
    std = torch.tensor(_SAM2_PIXEL_STD).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


class SAM2BackboneWrapper(nn.Module):
    """Frozen SAM2 encoder usable as an mmdet-style backbone.

    Args:
        config_file: sam2 config (relative to the sam2 package configs dir,
            e.g. "configs/sam2.1/sam2.1_hiera_b+.yaml").
        ckpt_path: checkpoint; None -> random init (tests only).
        device, num_maskmem, trainable: as described in the module docstring.
    """

    def __init__(self, config_file: str = "configs/sam2.1/sam2.1_hiera_b+.yaml",
                 ckpt_path: Optional[str] = None, device: str = "cuda",
                 num_maskmem: Optional[int] = 0, trainable: bool = False,
                 compile_encoder: bool = False):
        super().__init__()
        from sam2.build_sam import build_sam2

        overrides = []
        if num_maskmem is not None:
            overrides.append(f"++model.num_maskmem={int(num_maskmem)}")
        if compile_encoder:
            overrides.append("++model.compile_image_encoder=True")
        self.model = build_sam2(config_file, ckpt_path, device=device,
                                hydra_overrides_extra=overrides,
                                apply_postprocessing=False)
        self.trainable = trainable
        if not trainable:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

    @property
    def sam2(self):
        """The underlying SAM2Base (heads/prompt encoder live on it)."""
        return self.model

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> SAM2Feat:
        out = self.model.forward_image(images)
        return SAM2Feat(
            fpn=out["backbone_fpn"],
            pos=out["vision_pos_enc"],
            pix=out["vision_features"],
            pix_pos=out["vision_pos_enc"][-1],
        )

    # convenience for the refiner / feature caching ---------------------------
    @torch.no_grad()
    def forward_image_np(self, image_uint8: "np.ndarray", device: str) -> SAM2Feat:
        x = normalize_image_uint8(image_uint8).to(device)
        return self.forward(x)

    # SAM2 head accessors used by the prompt head (pass 1) --------------------
    @property
    def sam_mask_decoder(self):
        return self.model.sam_mask_decoder

    @property
    def sam_prompt_encoder(self):
        return self.model.sam_prompt_encoder

    @property
    def image_size(self) -> int:
        return int(self.model.image_size)
