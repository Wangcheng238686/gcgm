"""Sequential pseudo-video baseline (ablation: scan-order sensitivity).

Feeds tiles to the refiner one at a time in a chosen traversal order; when
refining the instance observed in tile t, the retrieved identity memory comes
only from the *most recent previous* tile (along that order) that observed the
same instance -- i.e. SAM2's native "last frame" recency policy mapped onto a
fabricated tile sequence. Everything else (aligned crops, GeoPE off, box
prompt) is identical to the graph method, so any accuracy gap or order
variance is attributable to the memory *topology* (temporal vs E_corr).

Expected finding (design doc §2 / evaluation): raster / reverse / snake /
random orders give visibly different results here, while GCGMPipeline is
order-invariant by construction (traversal only changes pass-1 enumeration
order, not the graph).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gcgm.graph.corr_builder import CorrEdge, build_corr_edges
from gcgm.graph.node import InstanceNode
from gcgm.graph.reconciliation import Component, reconcile
from gcgm.graph.scoring import CorrHeuristic
from gcgm.pipeline.first_pass import FirstPassConfig, FirstPassEngine
from gcgm.stitch.global_stitcher import stitch_global
from gcgm.tiling.tile_generator import TileGrid


@dataclass
class SequentialResult:
    instances: List[object]
    stats: Dict[str, float] = field(default_factory=dict)


class SequentialVideoBaseline:
    """`refiner` is a GeoSAM2Refiner-like object; neighbour selection here is
    recency-based rather than E_corr-based."""

    def __init__(self, detect_fn: Callable, refiner,
                 scorer: Optional[Callable] = None,
                 tile_size: int = 1024, overlap: int = 256, context: int = 64,
                 corr_threshold: float = 0.5, score_thr: float = 0.3,
                 nms_iou: float = 0.5, border_band: int = 64):
        self.detect_fn = detect_fn
        self.refiner = refiner
        self.scorer = scorer or CorrHeuristic()
        self.tile_size, self.overlap, self.context = tile_size, overlap, context
        self.corr_threshold = corr_threshold
        self.score_thr, self.nms_iou, self.border_band = score_thr, nms_iou, border_band

    def run(self, image: np.ndarray, order: str = "raster",
            seed: int = 0) -> SequentialResult:
        H, W = image.shape[:2]
        grid = TileGrid((H, W), tile_size=self.tile_size,
                        overlap=self.overlap, context=self.context)
        engine = FirstPassEngine(
            grid, self.detect_fn,
            cfg=FirstPassConfig(score_thr=self.score_thr, nms_iou=self.nms_iou,
                                border_band=self.border_band))
        nodes = engine.run(image)

        # full E_corr graph is still used to *identify* which observations
        # belong together (the baseline shares correspondence machinery with
        # the method; only the retrieval policy differs)
        edges = build_corr_edges(nodes, grid, scorer=self.scorer,
                                 threshold=self.corr_threshold)
        components = reconcile(nodes, edges)
        node_map = {n.nid: n for n in nodes}

        # process tiles in the given order; recency bookkeeping per component
        comp_of: Dict[int, int] = {}
        for comp in components:
            for nid in comp.members:
                comp_of[nid] = comp.cid
        last_seen: Dict[int, InstanceNode] = {}   # comp cid -> latest observation
        refined: Dict[int, object] = {}

        order_tiles = {t.tile_id: i for i, t in enumerate(grid.order(order, seed))}
        nodes_by_tile: Dict[int, List[InstanceNode]] = {}
        for n in sorted(nodes, key=lambda n: order_tiles.get(n.tile_id, 0)):
            nodes_by_tile.setdefault(n.tile_id, []).append(n)

        for tile_id in sorted(nodes_by_tile, key=lambda k: order_tiles.get(k, 0)):
            for n in nodes_by_tile[tile_id]:
                prev = last_seen.get(comp_of[n.nid])
                nbrs: List[Tuple[InstanceNode, float]] = []
                if prev is not None and prev.nid != n.nid:
                    nbrs.append((prev, 1.0))
                if self.refiner.should_refine(n, [p for _, p in nbrs]):
                    refined[n.nid] = self.refiner.refine_node(
                        image, n, nbrs, (H, W))
                last_seen[comp_of[n.nid]] = n

        instances = stitch_global(components, nodes, (H, W),
                                  refined=refined, edges=edges)
        stats = {"n_nodes": float(len(nodes)), "n_edges": float(len(edges)),
                 "n_refined": float(len(refined))}
        return SequentialResult(instances=instances, stats=stats)
