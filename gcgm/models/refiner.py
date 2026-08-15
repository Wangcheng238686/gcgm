"""GeoSAM2Refiner: second-pass, on-demand, aligned-crop mask refinement.

Flow for one triggered instance i (design doc §3.5):
  1. aligned crop C_i: 1024 window centred on i's bbox centre (clamped);
  2. forward_image(C_i) -> current features (+ high-res levels);
  3. for each top-k E_corr neighbour j: aligned crop C_j centred on j,
     encode (feat(C_j), mask_j in C_j) via `encode_identity_memory` --
     so current features and retrieved memories share one centred
     coordinate frame (the RoPE-alignment requirement);
  4. GeoPE(Δ centroid, scale ratio) -> graph-conditioned memory attention
     -> box prompt -> SAM decoder -> refined mask;
  5. mask pasted back into global coordinates.

Training-free: all SAM2 weights frozen; only orchestration + GeoPE forward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gcgm.graph.node import InstanceNode
from gcgm.memory.bank import MemoryEntry, SpatialMemoryBank
from gcgm.models.geo_base import GeoSAM2Base
from gcgm.models.sam2_backbone import normalize_image_uint8
from gcgm.utils.geometry import AlignedCrop, MaskFragment, make_aligned_crop


@dataclass
class RefinerConfig:
    crop_size: int = 1024
    top_k: int = 2                 # E_corr neighbours retrieved per instance
    min_edge_p: float = 0.5        # min neighbour edge score to use it
    trigger_border_ratio: float = 0.05
    trigger_edge_p: float = 0.5
    border_band: int = 64
    use_obj_ptr: bool = True
    bank_capacity: int = 4096      # cached neighbour memories (bf16, ~512KB each)
    device: str = "cuda"


@dataclass
class RefinedResult:
    nid: int
    frag: MaskFragment            # refined mask in global coordinates
    iou_score: float
    low_res_mask: np.ndarray       # [256,256] logits (debugging / eval)


class GeoSAM2Refiner:
    """Orchestrates second-pass refinement. `geo_sam2` is a GeoSAM2Base (or a
    duck-typed stub implementing forward_image / encode_identity_memory /
    graph_conditioned_sam_heads with the same signatures -- used in tests).

    `bank` (SpatialMemoryBank) caches neighbour identity memories keyed by
    node id: a neighbour's aligned-crop memory is independent of the current
    instance, so it is computed once and reused across every refinement that
    retrieves it. Admission at write time keeps untrustworthy memories out of
    the cache (neighbours reaching this point already passed `min_edge_p`,
    i.e. the "border-truncated OR high-confidence E_corr edge" write
    condition from the design doc is satisfied structurally).
    """

    def __init__(self, geo_sam2, cfg: Optional[RefinerConfig] = None,
                 bank: Optional[SpatialMemoryBank] = None):
        self.geo = geo_sam2
        self.cfg = cfg or RefinerConfig()
        self.bank = bank if bank is not None else SpatialMemoryBank(
            capacity=self.cfg.bank_capacity)
        self._device = self.cfg.device

    # -- trigger ---------------------------------------------------------------
    def should_refine(self, node: InstanceNode, edge_ps: Sequence[float]) -> bool:
        if node.border_ratio >= self.cfg.trigger_border_ratio:
            return True
        return any(p >= self.cfg.trigger_edge_p for p in edge_ps)

    # -- single instance ---------------------------------------------------------
    def refine_node(self, image: np.ndarray, node: InstanceNode,
                    neighbours: Sequence[Tuple[InstanceNode, float]],
                    image_hw: Tuple[int, int]) -> RefinedResult:
        S = self.cfg.crop_size
        device = self._device

        crop = make_aligned_crop(
            (0.5 * (node.bbox_g[0] + node.bbox_g[2]),
             0.5 * (node.bbox_g[1] + node.bbox_g[3])), S, image_hw)

        # current features
        x = normalize_image_uint8(crop.extract(image)).to(device)
        backbone_out = self.geo.forward_image(x)
        pix = backbone_out["vision_features"]                    # [1,256,64,64]
        pix_pos = backbone_out["vision_pos_enc"][-1]
        high_res = None
        if getattr(self.geo.sam2, "use_high_res_features_in_sam", False):
            high_res = list(backbone_out["backbone_fpn"][:2])    # s4, s8

        # neighbour identity memories, encoded in aligned crops (cached in
        # the spatial memory bank; a neighbour's aligned memory is reusable
        # across all instances that retrieve it). Memories rejected by the
        # bank's admission rule are neither cached NOR used (audit N5).
        entries: List[MemoryEntry] = []
        deltas: List[Tuple[float, float]] = []
        ratios: List[float] = []
        for nb, p in neighbours:
            entry = self.bank.get(nb.nid)
            if entry is None:
                ncrop = make_aligned_crop(nb.centroid_g, S, image_hw)
                nx = normalize_image_uint8(ncrop.extract(image)).to(device)
                n_backbone = self.geo.forward_image(nx)
                n_pix = n_backbone["vision_features"]
                n_mask = torch.from_numpy(
                    ncrop.paste_fragment(nb.frag, S).astype(np.float32) * 20.0 - 10.0
                ).unsqueeze(0).unsqueeze(0).to(device)            # logits ~0/1
                mem_feat, mem_pos = self.geo.encode_identity_memory(n_pix, n_mask)
                # object pointer in the PASS-2 model's own token space
                # (grilling Q11): decode the neighbour's crop+mask through
                # the pass-2 SAM head; pass-1 tokens never enter this path
                n_high = list(n_backbone["backbone_fpn"][:2]) \
                    if getattr(self.geo.sam2, "use_high_res_features_in_sam",
                               False) else None
                if hasattr(self.geo, "encode_object_pointer"):
                    n_ptr = self.geo.encode_object_pointer(
                        n_pix, n_backbone["vision_pos_enc"][-1], n_mask,
                        high_res_features=n_high)
                else:  # foreign stubs without the method
                    n_ptr = _as_tensor(nb.obj_token).to(device) \
                        if nb.obj_token is not None else None
                # _encode_new_memory returns (features[B,Cm,h,w], pos list);
                # normalise every entry to the single-level tensor [1,Cm,h,w]
                pos_tensor = mem_pos[-1] if isinstance(mem_pos, (list, tuple)) else mem_pos
                entry = MemoryEntry(
                    nid=nb.nid,
                    maskmem_features=mem_feat[0].to(torch.bfloat16),
                    maskmem_pos_enc=pos_tensor[-1:].to(torch.bfloat16),
                    obj_ptr=(n_ptr if n_ptr is not None
                             else torch.zeros(256, device=device)),
                    cls_logits=nb.cls_logits, iou_score=nb.score,
                    centroid_g=nb.centroid_g, scale=nb.scale(),
                    border_ratio=nb.border_ratio)
                if not self.bank.add(entry, num_classes=nb.num_classes):
                    continue  # untrusted memory: skip this neighbour entirely
                entries.append(entry)
            else:
                entries.append(entry)
            deltas.append((nb.centroid_g[0] - node.centroid_g[0],
                           nb.centroid_g[1] - node.centroid_g[1]))
            ratios.append(nb.scale() / max(node.scale(), 1e-6))

        # graph-conditioned decode with box prompt
        lb = crop.to_local_box(node.bbox_g)
        lb = [max(0.0, lb[0]), max(0.0, lb[1]),
              min(float(S) - 1, lb[2]), min(float(S) - 1, lb[3])]
        point_inputs = {
            "point_coords": torch.tensor([[lb[0], lb[1]], [lb[2], lb[3]]],
                                         dtype=torch.float32, device=device).unsqueeze(0),
            "point_labels": torch.tensor([[2, 3]], dtype=torch.int32, device=device),
        }
        deltas_t = torch.tensor(deltas, dtype=torch.float32, device=device) if deltas \
            else torch.zeros(0, 2, device=device)
        ratios_t = torch.tensor(ratios, dtype=torch.float32, device=device) if ratios \
            else torch.zeros(0, device=device)

        outputs = self.geo.graph_conditioned_sam_heads(
            pix_feat=pix, pix_pos=pix_pos, entries=entries,
            deltas_xy=deltas_t, scale_ratios=ratios_t,
            point_inputs=point_inputs, high_res_features=high_res,
            use_obj_ptr=self.cfg.use_obj_ptr)
        (_lrm, _hrm, ious, low_res_masks, high_res_masks, _ptr, _osl) = outputs

        mask_full = (high_res_masks[0, 0].cpu().numpy() > 0.0)     # [S,S]
        frag = crop.make_fragment(mask_full)
        return RefinedResult(nid=node.nid, frag=frag,
                             iou_score=float(ious[0, 0].item()),
                             low_res_mask=low_res_masks[0, 0].cpu().numpy())

    # -- batch ----------------------------------------------------------------
    def refine(self, image: np.ndarray, nodes: Sequence[InstanceNode],
               adj: Dict[int, List[Tuple[int, float]]],
               node_map: Optional[Dict[int, InstanceNode]] = None,
               progress: bool = False) -> Dict[int, RefinedResult]:
        """Refine every triggered node. adj: nid -> [(nbr nid, edge p)]."""
        # node ids are renumbered per image: never reuse cached memories
        # from a previous image (audit N1)
        self.bank.clear()
        node_map = node_map or {n.nid: n for n in nodes}
        image_hw = (image.shape[0], image.shape[1])
        results: Dict[int, RefinedResult] = {}
        todo = [n for n in nodes
                if self.should_refine(n, [p for _, p in adj.get(n.nid, [])])]
        for n in (tqdm(todo) if progress else todo):
            nbs = [(node_map[j], p) for j, p in adj.get(n.nid, [])
                   if p >= self.cfg.min_edge_p][: self.cfg.top_k]
            results[n.nid] = self.refine_node(image, n, nbs, image_hw)
        return results


def tqdm(x):
    try:
        from tqdm import tqdm as _t
        return _t(x)
    except Exception:
        return x


def _as_tensor(x) -> torch.Tensor:
    """numpy array or existing tensor -> float tensor on CPU."""
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu()
    return torch.from_numpy(np.asarray(x, dtype=np.float32))
