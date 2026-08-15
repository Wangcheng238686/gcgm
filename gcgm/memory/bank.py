"""Spatial memory bank: identity memories of first-pass instances + admission
control + graph-adjacency retrieval.

Storage layout follows SAM2's own compact per-object outputs
(refs/sam2/sam2/sam2_video_predictor.py:796-802): maskmem features stored as
bf16 (~512KB per entry at 64x64x64), small tensors kept on GPU.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gcgm.graph.corr_builder import CorrEdge


@dataclass
class MemoryEntry:
    """Identity memory of one first-pass instance observation."""
    nid: int
    maskmem_features: torch.Tensor   # [C_mem, h, w]  (default 64x64x64)
    maskmem_pos_enc: torch.Tensor    # [1, C_mem, h, w] (shared constant across entries)
    obj_ptr: torch.Tensor            # [256]
    cls_logits: np.ndarray           # [K+1]
    iou_score: float
    centroid_g: Tuple[float, float]
    scale: float
    border_ratio: float

    def to(self, device: str) -> "MemoryEntry":
        return MemoryEntry(
            nid=self.nid,
            maskmem_features=self.maskmem_features.to(device),
            maskmem_pos_enc=self.maskmem_pos_enc.to(device),
            obj_ptr=self.obj_ptr.to(device),
            cls_logits=self.cls_logits, iou_score=self.iou_score,
            centroid_g=self.centroid_g, scale=self.scale,
            border_ratio=self.border_ratio)


def default_admission(entry: MemoryEntry, num_classes: int,
                      min_iou: float = 0.35,
                      max_entropy_frac: float = 0.9) -> bool:
    """Write only trustworthy memories (design doc §3.4): decent predicted
    mask quality and low class entropy. Correspondence clarity is handled by
    the retrieval side (only high-P_corr neighbours are retrieved)."""
    if entry.iou_score < min_iou:
        return False
    max_ent = math.log(max(2, num_classes))
    z = np.asarray(entry.cls_logits[:-1], dtype=np.float64)
    z = z - z.max()
    p = np.exp(z)
    p = p / p.sum()
    p = np.clip(p, 1e-9, 1.0)
    ent = float(-(p * np.log(p)).sum())
    return ent <= max_entropy_frac * max_ent


class SpatialMemoryBank:
    """Stores MemoryEntries keyed by node id; retrieval driven by E_corr
    adjacency (set once via `set_adjacency`)."""

    def __init__(self, admission_fn: Optional[Callable] = None,
                 capacity: int = 20000):
        self.admission_fn = admission_fn or default_admission
        self.capacity = capacity
        self._entries: "OrderedDict[int, MemoryEntry]" = OrderedDict()
        self._adj: Dict[int, List[Tuple[int, float]]] = {}

    # -- write ---------------------------------------------------------------
    def add(self, entry: MemoryEntry, num_classes: Optional[int] = None) -> bool:
        k = entry.cls_logits.shape[0] - 1 if num_classes is None else num_classes
        if not self.admission_fn(entry, k):
            return False
        self._entries.pop(entry.nid, None)
        self._entries[entry.nid] = entry
        while len(self._entries) > self.capacity:  # FIFO eviction
            self._entries.popitem(last=False)
        return True

    def __contains__(self, nid: int) -> bool:
        return nid in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        """Drop all entries AND adjacency. Called per image by the refiner:
        node ids are renumbered per image, so cached memories must never
        leak across images (audit N1)."""
        self._entries.clear()
        self._adj = {}

    def get(self, nid: int) -> Optional[MemoryEntry]:
        return self._entries.get(nid)

    # -- graph-driven retrieval ------------------------------------------------
    def set_adjacency(self, edges: Sequence[CorrEdge]) -> None:
        adj: Dict[int, List[Tuple[int, float]]] = {}
        for e in edges:
            adj.setdefault(e.i, []).append((e.j, e.p))
            adj.setdefault(e.j, []).append((e.i, e.p))
        for v in adj.values():
            v.sort(key=lambda t: -t[1])
        self._adj = adj

    def neighbours(self, nid: int, top_k: int = 2,
                   min_p: float = 0.0) -> List[Tuple[MemoryEntry, float]]:
        """Top-k highest-confidence E_corr neighbours of a node, admission-
        filtered at write time, score-filtered at read time."""
        out: List[Tuple[MemoryEntry, float]] = []
        for nbr, p in self._adj.get(nid, [])[: top_k * 2]:
            if p < min_p:
                continue
            e = self._entries.get(nbr)
            if e is not None:
                out.append((e, p))
            if len(out) >= top_k:
                break
        return out

    def stats(self) -> Dict[str, int]:
        return {"entries": len(self._entries),
                "with_neighbours": sum(1 for n in self._entries if n in self._adj)}
