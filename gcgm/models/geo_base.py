"""GeoSAM2Base: SAM2Base with graph-conditioned geospatial memory.

The second-pass core (design doc §3.5). Instead of SAM2's temporal memory
selection (`_prepare_memory_conditioned_features`,
refs/sam2/sam2/modeling/sam2_base.py:497), memories are chosen by *graph
retrieval*: the E_corr neighbours of the current instance, encoded in
aligned crops, enter the (unchanged) `memory_attention` as

  [ neighbour spatial memory tokens (mem_dim, RoPE'd) , ... ,
    ALL neighbour obj_ptr tokens split into C/mem_dim trailing tokens
    (RoPE-exempt tail, contiguous after every spatial memory) ]

The trailing-pointer layout replicates SAM2's own obj_ptr handling
(sam2_base.py:639-648): with mem_dim=64 and C=256 each pointer becomes 4
tokens, all pointers are concatenated after the spatial memories, and
`num_obj_ptr_tokens` tells RoPEAttention to exempt exactly that tail block.
With no retrievable neighbour, the native first-frame path is followed:
the learned no-memory embedding is added to the current features and memory
attention is skipped (sam2_base.py:651-657).

Everything (memory attention, mask decoder, prompt encoder, memory encoder)
stays frozen and pretrained -- the second pass is training-free memory
*reading*; only the GeoPE module is new (and itself only trained at M4+).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from gcgm.memory.geo_pe import GeoPositionalEncoding


def _split_obj_ptr(obj_ptr: torch.Tensor, mem_dim: int) -> torch.Tensor:
    """[B, C] -> [C/mem_dim, B, mem_dim]: SAM2's pointer-token split
    (sam2_base.py:639-645)."""
    b, c = obj_ptr.shape
    if mem_dim >= c:
        return obj_ptr[None]
    return obj_ptr.view(b, c // mem_dim, mem_dim).permute(1, 0, 2).contiguous()


class GeoSAM2Base(nn.Module):
    """Not a subclass (avoids hydra _target_ gymnastics): wraps a built SAM2Base
    and re-exports its parts. Construct via `build()` (hydra, ckpt-loaded) or
    `wrap()` (existing model)."""

    def __init__(self, sam2_base: nn.Module, geo_pe_kwargs: Optional[dict] = None):
        super().__init__()
        self.sam2 = sam2_base  # SAM2Base
        self.mem_dim = int(getattr(sam2_base, "mem_dim", 64))
        self.hidden_dim = int(sam2_base.hidden_dim)
        kwargs = dict(out_dim=self.mem_dim)
        kwargs.update(geo_pe_kwargs or {})
        self.geo_pe = GeoPositionalEncoding(**kwargs)

    # -- constructors ---------------------------------------------------------
    @classmethod
    def build(cls, config_file: str = "configs/sam2.1/sam2.1_hiera_b+.yaml",
              ckpt_path: Optional[str] = None, device: str = "cuda",
              geo_pe_kwargs: Optional[dict] = None) -> "GeoSAM2Base":
        """Build SAM2 via its own hydra machinery (random init if no ckpt --
        useful for shape-level tests without downloading weights)."""
        from sam2.build_sam import build_sam2

        base = build_sam2(config_file, ckpt_path, device=device,
                          hydra_overrides_extra=[], apply_postprocessing=False)
        m = cls(base, geo_pe_kwargs)
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        return m.to(device)

    @classmethod
    def wrap(cls, sam2_base: nn.Module, geo_pe_kwargs: Optional[dict] = None,
             device: Optional[str] = None) -> "GeoSAM2Base":
        m = cls(sam2_base, geo_pe_kwargs)
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        return m.to(device) if device else m

    # -- passthroughs ----------------------------------------------------------
    @property
    def image_size(self) -> int:
        return int(self.sam2.image_size)

    @property
    def device(self) -> torch.device:
        return next(self.sam2.parameters()).device

    def forward_image(self, images: torch.Tensor) -> dict:
        with torch.no_grad():
            return self.sam2.forward_image(images)

    # -- memory write (pass-1 observations -> identity memory) -----------------
    @torch.no_grad()
    def encode_identity_memory(self, pix_feat: torch.Tensor,
                               mask_hr: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Encode (aligned-crop feature, instance mask) into memory.

        pix_feat: [B,256,h,w] stride-16 features of the neighbour's aligned crop
        mask_hr:  [B,1,S,S] sigmoid-able mask logits at input resolution (S=1024)
        Returns (maskmem_features [B,mem_dim,h',w'], maskmem_pos_enc list).
        Reuses SAM2Base._encode_new_memory verbatim (sam2_base.py:678).
        """
        b = pix_feat.size(0)
        h, w = pix_feat.shape[-2:]
        feats_seq = [pix_feat.flatten(2).permute(2, 0, 1)]  # (HW,B,C)
        osl = torch.full((b,), 20.0, device=pix_feat.device)  # object present
        return self.sam2._encode_new_memory(
            current_vision_feats=feats_seq,
            feat_sizes=[(h, w)],
            pred_masks_high_res=mask_hr,
            object_score_logits=osl,
            is_mask_from_pts=False,
        )

    @torch.no_grad()
    def encode_object_pointer(self, pix_feat: torch.Tensor,
                              pix_pos: torch.Tensor, mask_hr: torch.Tensor,
                              high_res_features: Optional[List[torch.Tensor]] = None
                              ) -> torch.Tensor:
        """Object pointer in THIS model's token space (grilling Q11).

        Decodes (aligned-crop feature, mask) through the SAM head with the
        mask as the dense prompt (native mask-input path) and returns the
        projected output token [256]. Pass-2 memories must carry pointers
        computed by the pass-2 model itself; pass-1 pointers (from the
        smaller pass-1 model) only serve E_corr matching, never this path.
        """
        (_lrm, _hrm, _ious, _low, _high, obj_ptr, _osl) = \
            self.sam2._forward_sam_heads(
                backbone_features=pix_feat,
                point_inputs=None,
                mask_inputs=mask_hr,
                high_res_features=high_res_features,
                multimask_output=False)
        return obj_ptr[0]

    # -- memory read + decode (the core) ----------------------------------------
    @torch.no_grad()
    def graph_conditioned_sam_heads(
        self,
        pix_feat: torch.Tensor,           # [1,256,h,w] current instance (aligned crop)
        pix_pos: torch.Tensor,            # [1,256,h,w] its positional encoding
        entries: Sequence,                # MemoryEntry list (E_corr neighbours)
        deltas_xy: torch.Tensor,          # [N,2] global offsets (neighbour - current)
        scale_ratios: torch.Tensor,       # [N] scale_neighbour / scale_current
        point_inputs: Optional[dict],     # box prompt in crop coords
        high_res_features: Optional[List[torch.Tensor]] = None,
        use_obj_ptr: bool = True,
    ):
        """Fuse graph-retrieved identity memories into the current features via
        the *unchanged* SAM2 memory attention, then decode with the SAM head.

        Token layout (matches SAM2's native assembly, sam2_base.py:570-648):
        all spatial memories first, then ALL object-pointer tokens contiguous
        at the tail (RoPEAttention exempts exactly the last
        `num_obj_ptr_tokens` tokens from RoPE), each pointer split into
        C/mem_dim tokens as SAM2 does.

        With no neighbours, replicates the native first-frame path
        (sam2_base.py:651-657, `directly_add_no_mem_embed`): add the learned
        no-memory embedding to the current features and skip memory attention.

        Returns the `_forward_sam_heads` tuple.
        """
        device = pix_feat.device
        b, c, h, w = pix_feat.shape

        if len(entries) == 0:
            # native init-frame path (sam2_base.py:651-657): add the learned
            # no-memory embedding to the current features, skip attention
            curr = pix_feat.flatten(2).permute(2, 0, 1) + \
                self.sam2.no_mem_embed.to(device).view(1, 1, -1)
            pix_cond = curr.permute(1, 2, 0).view(b, c, h, w)
        else:
            curr = [pix_feat.flatten(2).permute(2, 0, 1)]        # [(HW,B,C)]
            curr_pos = [pix_pos.flatten(2).permute(2, 0, 1)]

            deltas_xy = deltas_xy.to(device=device, dtype=torch.float32)
            scale_ratios = scale_ratios.to(device=device, dtype=torch.float32)

            spatial_mem, spatial_pos = [], []
            ptr_tokens_list, ptr_pos_list = [], []
            num_ptr_tokens = 0
            for k, entry in enumerate(entries):
                # spatial memory tokens
                mem = entry.maskmem_features.to(device).float()[None]     # [1,Cm,h',w']
                pos = entry.maskmem_pos_enc.to(device).float()            # [1,Cm,h',w']
                mem_seq = mem.flatten(2).permute(2, 0, 1)                 # (T,B,Cm)
                pos_seq = pos.flatten(2).permute(2, 0, 1)
                geo = self.geo_pe.for_memory(
                    deltas_xy[k:k + 1], scale_ratios[k:k + 1])            # [1,Cm]
                spatial_mem.append(mem_seq)
                spatial_pos.append(pos_seq + geo.view(1, 1, -1))
                # object-pointer tokens (appended after ALL spatial memories)
                if use_obj_ptr:
                    ptr = entry.obj_ptr.to(device).float()                # [C]
                    toks = _split_obj_ptr(ptr.view(1, -1), self.mem_dim)  # [n,B,Cm]
                    ppos = self.geo_pe.for_pointer(
                        deltas_xy[k:k + 1], scale_ratios[k:k + 1]).view(1, 1, -1)
                    ppos = ppos.expand(toks.shape[0], 1, self.mem_dim)
                    ptr_tokens_list.append(toks)
                    ptr_pos_list.append(ppos)
                    num_ptr_tokens += toks.shape[0]

            to_cat_mem = spatial_mem + ptr_tokens_list
            to_cat_pos = spatial_pos + ptr_pos_list
            memory = torch.cat(to_cat_mem, dim=0)
            memory_pos = torch.cat(to_cat_pos, dim=0)

            out = self.sam2.memory_attention(
                curr=curr, curr_pos=curr_pos,
                memory=memory, memory_pos=memory_pos,
                num_obj_ptr_tokens=num_ptr_tokens,
            )
            # (HW,B,C) -> [B,C,h,w]
            pix_cond = out.permute(1, 2, 0).view(b, c, h, w)

        return self.sam2._forward_sam_heads(
            backbone_features=pix_cond,
            point_inputs=point_inputs,
            mask_inputs=None,
            high_res_features=high_res_features,
            multimask_output=False,
        )
