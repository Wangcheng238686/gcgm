"""GCGMPipeline: full two-pass orchestration over one large image.

  pass 1  FirstPassEngine           -> InstanceNodes (global coords)
  graph   build_corr_edges          -> E_corr (gating/scoring/Hungarian)
  recon   reconcile                 -> components
  pass 2 GeoSAM2Refiner (optional)  -> refined masks for triggered instances
  stitch fuse_posteriors + stitch_global -> final global instances

Modes:
  "refine"  : full method (design doc §3)
  "posthoc" : Remote-SAMsing-style baseline -- same graph, but NO second pass;
              best first-pass observation is stitched directly.

The result carries every intermediate artifact for evaluation/diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from gcgm.graph.corr_builder import CorrEdge, adjacency, build_corr_edges
from gcgm.graph.node import InstanceNode
from gcgm.graph.reconciliation import Component, reconcile
from gcgm.graph.scoring import CorrHeuristic
from gcgm.models.refiner import GeoSAM2Refiner
from gcgm.pipeline.first_pass import FirstPassConfig, FirstPassEngine
from gcgm.stitch.global_stitcher import GlobalInstance, stitch_global
from gcgm.tiling.tile_generator import TileGrid


@dataclass
class PipelineConfig:
    mode: str = "refine"                 # "refine" | "posthoc"
    tile_size: int = 1024
    overlap: int = 256
    context: int = 64
    traversal: str = "raster"
    seed: int = 0
    # graph
    corr_threshold: float = 0.5
    # pass 1
    score_thr: float = 0.3
    nms_iou: float = 0.5
    border_band: int = 64


@dataclass
class PipelineResult:
    nodes: List[InstanceNode]
    edges: List[CorrEdge]
    components: List[Component]
    instances: List[GlobalInstance]
    refined: Dict[int, object] = field(default_factory=dict)
    stats: Dict[str, float] = field(default_factory=dict)


class GCGMPipeline:
    def __init__(self, detect_fn: Callable,
                 refiner: Optional[GeoSAM2Refiner] = None,
                 scorer: Optional[Callable] = None,
                 cfg: Optional[PipelineConfig] = None):
        self.detect_fn = detect_fn
        self.refiner = refiner
        self.scorer = scorer or CorrHeuristic()
        self.cfg = cfg or PipelineConfig()

    def run(self, image: np.ndarray,
            gt_gids: Optional[Dict[int, List[int]]] = None,
            progress: bool = False) -> PipelineResult:
        H, W = image.shape[:2]
        grid = TileGrid((H, W), tile_size=self.cfg.tile_size,
                        overlap=self.cfg.overlap, context=self.cfg.context)
        engine = FirstPassEngine(
            grid, self.detect_fn,
            cfg=FirstPassConfig(score_thr=self.cfg.score_thr,
                                nms_iou=self.cfg.nms_iou,
                                border_band=self.cfg.border_band),
            traversal=self.cfg.traversal, seed=self.cfg.seed)
        nodes = engine.run(image, gt_gids=gt_gids, progress=progress)

        edges = build_corr_edges(nodes, grid, scorer=self.scorer,
                                 threshold=self.cfg.corr_threshold)
        components = reconcile(nodes, edges)

        refined: Dict[int, object] = {}
        if self.cfg.mode == "refine" and self.refiner is not None:
            adj = adjacency(edges)
            refined = self.refiner.refine(image, nodes, adj, progress=progress)

        instances = stitch_global(components, nodes, (H, W),
                                  refined=refined, edges=edges)

        stats = {
            "n_tiles": float(len(grid)),
            "n_nodes": float(len(nodes)),
            "n_edges": float(len(edges)),
            "n_components": float(len(components)),
            "n_refined": float(len(refined)),
            "n_instances": float(len(instances)),
        }
        return PipelineResult(nodes=nodes, edges=edges, components=components,
                              instances=instances, refined=refined,
                              stats=stats)
