"""Anchor prompter (pass 1): RoI features -> learned point prompts -> SAM2 mask
decoder.

Port of RSPrompter's RSPrompterAnchorMaskHead
(refs/rsprompter/mmdet/rsprompter/models.py:1597-1696) with the HuggingFace
SAM decoder swapped for SAM2's MaskDecoder (called with the same kwarg layout
as SAM2Base._forward_sam_heads, refs/sam2/sam2/modeling/sam2_base.py:340-358):

  RoI feats --conv/mlp--> 5 point embeddings (sin+cos)  == sparse prompts
  no_mask_embed                                          == dense prompt
  SAM2 sam_mask_decoder(pix per-RoI, high_res feats)     -> 256x256 mask + IoU

Torch-only (no mmdet import here) so it stays unit-testable; the mmdet head
wrappers live in gcgm/models/mmdet_heads.py.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointPromptEmbedder(nn.Module):
    """RoI features -> `per_pointset_point` prompt embeddings.

    Faithful port of the point_emb head in RSPrompterAnchorMaskHead.__init__
    (models.py:1641-1651) including the sin+cos trick (models.py:1671-1672).
    """

    def __init__(self, in_channels: int = 256, roi_feat_size: int = 14,
                 per_pointset_point: int = 5, with_sincos: bool = True):
        super().__init__()
        self.per_pointset_point = per_pointset_point
        self.with_sincos = with_sincos
        num_sincos = 2 if with_sincos else 1
        s = roi_feat_size // 2  # conv stride 2
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(in_channels * s * s, in_channels),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels, in_channels),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels, in_channels * num_sincos * per_pointset_point),
        )

    def forward(self, roi_feats: torch.Tensor) -> torch.Tensor:
        """[N, C, s, s] -> [N, per_pointset_point, C] prompt embeddings."""
        n = roi_feats.size(0)
        x = self.net(roi_feats)
        x = x.view(n, self.per_pointset_point, -1)
        if self.with_sincos:
            x = torch.sin(x[..., ::2]) + x[..., 1::2]
        return x


class SAM2MaskPromptHead(nn.Module):
    """Generates instance masks from RoI features via the frozen SAM2 decoder.

    Holds a reference to the SAM2BackboneWrapper's model (SAM2Base) and calls
    its `sam_mask_decoder` directly with learned point embeddings as sparse
    prompts -- mirroring how RSPrompter calls the HF decoder (models.py:1685).
    """

    def __init__(self, sam2_backbone, in_channels: int = 256,
                 roi_feat_size: int = 14, per_pointset_point: int = 5,
                 multimask_output: bool = False):
        super().__init__()
        self.sam2_backbone = [sam2_backbone]  # avoid registering its params
        self.point_embedder = PointPromptEmbedder(
            in_channels, roi_feat_size, per_pointset_point)
        self.multimask_output = multimask_output

    @property
    def sam2(self):
        return self.sam2_backbone[0].sam2

    def forward(self, roi_feats: torch.Tensor, pix: torch.Tensor,
                pix_high_res: Optional[List[torch.Tensor]] = None,
                roi_img_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args:
            roi_feats: [N, 256, s, s] RoIAlign output
            pix: [B, 256, 64, 64] stride-16 image feature (B = images)
            pix_high_res: optional [s4, s8] features for the decoder
            roi_img_ids: [N] image index per RoI (required when B > 1)

        Returns:
            masks: [N, 1, 256, 256] low-res mask logits
            ious: [N, 1] predicted IoU
        """
        n = roi_feats.size(0)
        b = pix.size(0)
        if n == 0:
            return roi_feats.new_zeros(0, 1, 256, 256), roi_feats.new_zeros(0, 1)
        device = roi_feats.device

        pts = self.point_embedder(roi_feats)               # [N, P, 256]
        sparse = pts                                        # [N, P, C]

        pe = self.sam2.sam_prompt_encoder
        no_mask = pe.no_mask_embed.weight.reshape(1, -1, 1, 1)
        es = pix.shape[-1]
        dense = no_mask.expand(n, -1, es, es)

        if b == 1:
            pix_per_roi = pix.expand(n, -1, -1, -1)
            hr = [f.expand(n, -1, -1, -1) for f in pix_high_res] if pix_high_res else None
        else:
            assert roi_img_ids is not None, "roi_img_ids required for B > 1"
            counts = torch.bincount(roi_img_ids.long(), minlength=b)
            pix_per_roi = pix.repeat_interleave(counts, dim=0)
            hr = None
            if pix_high_res:
                hr = [f.repeat_interleave(counts, dim=0) for f in pix_high_res]

        low_res_multimasks, ious, _tok, _osl = self.sam2.sam_mask_decoder(
            image_embeddings=pix_per_roi,
            image_pe=pe.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=self.multimask_output,
            repeat_image=False,
            high_res_features=hr,
        )
        if self.multimask_output:
            low_res_masks = low_res_multimasks[:, :1]
            ious = ious[:, :1]
        else:
            low_res_masks = low_res_multimasks  # [N, 1, 256, 256]
        return low_res_masks, ious
