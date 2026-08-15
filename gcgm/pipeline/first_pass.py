"""First pass: per-tile detection via a pluggable detector function.

The engine is detector-agnostic: it consumes a callable
``detect_fn(tile_image_uint8) -> List[InstancePred]`` so tests can drive the
whole pipeline with a stub while production wires in the mmdet GCGMDetector
(see gcgm/tools/infer_large_image.py::make_mmdet_detect_fn).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from gcgm.graph.node import InstancePred, InstanceNode, build_nodes
from gcgm.tiling.tile_generator import TileGrid
from gcgm.utils.geometry import box_iou


@dataclass
class FirstPassConfig:
    score_thr: float = 0.3
    nms_iou: float = 0.5
    max_per_tile: int = 300
    border_band: int = 64


class FirstPassEngine:
    def __init__(self, grid: TileGrid, detect_fn: Callable,
                 cfg: Optional[FirstPassConfig] = None,
                 traversal: str = "raster", seed: int = 0):
        self.grid = grid
        self.detect_fn = detect_fn
        self.cfg = cfg or FirstPassConfig()
        self.traversal = traversal
        self.seed = seed
        # detect_fn may take (window) or (window, tile) -- support both
        import inspect

        try:
            n_params = len(inspect.signature(detect_fn).parameters)
        except (TypeError, ValueError):
            n_params = 1
        self._pass_tile = n_params >= 2

    def run(self, image: np.ndarray,
            gt_gids: Optional[Dict[int, List[int]]] = None,
            progress: bool = False
            ) -> List[InstanceNode]:
        """image: full-image uint8 RGB [H,W,3]. Returns global graph nodes."""
        tile_preds: Dict[int, List[InstancePred]] = {}
        tiles = self.grid.order(self.traversal, self.seed)
        for t in (tqdm_(tiles, "pass1") if progress else tiles):
            window = self.grid.extract_window(image, t)
            preds = self.detect_fn(window, t) if self._pass_tile \
                else self.detect_fn(window)
            preds = self._filter(preds)
            tile_preds[t.tile_id] = preds
        return build_nodes(tile_preds, self.grid, band=self.cfg.border_band,
                           gt_gids=gt_gids)

    def _filter(self, preds: Sequence[InstancePred]) -> List[InstancePred]:
        preds = [p for p in preds if p.score >= self.cfg.score_thr]
        preds = _nms(preds, self.cfg.nms_iou)
        return preds[: self.cfg.max_per_tile]


def _nms(preds: Sequence[InstancePred], iou_thr: float) -> List[InstancePred]:
    keep: List[InstancePred] = []
    for p in sorted(preds, key=lambda q: -q.score):
        if all(box_iou(p.bbox, q.bbox) < iou_thr for q in keep):
            keep.append(p)
    return keep


def tqdm_(x, desc: str = ""):
    try:
        from tqdm import tqdm as _t
        return _t(x, desc=desc)
    except Exception:
        return x
