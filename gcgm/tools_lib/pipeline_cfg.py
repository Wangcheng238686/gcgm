"""Pipeline-config plumbing shared by the CLI tools: builds the E_corr scorer
and PipelineConfig from the pipeline yaml (single source of defaults)."""

from __future__ import annotations

from typing import Callable, Optional

from gcgm.graph.scoring import CorrHeuristic, CorrMLP
from gcgm.pipeline.full_pipeline import PipelineConfig


def build_scorer(spec) -> Optional[Callable]:
    """'heuristic' -> CorrHeuristic; 'mlp:<ckpt.pt>' -> loaded CorrMLP."""
    if spec is None or spec == "heuristic":
        return CorrHeuristic()
    if isinstance(spec, str) and spec.startswith("mlp:"):
        return CorrMLP.load(spec[4:])
    raise ValueError(f"unknown corr_scorer spec: {spec}")


def build_pipeline_config(pcfg: dict,
                          mode_override: Optional[str] = None,
                          traversal_override: Optional[str] = None
                          ) -> PipelineConfig:
    return PipelineConfig(
        mode=mode_override or pcfg.get("mode", "refine"),
        tile_size=pcfg.get("tile_size", 1024),
        overlap=pcfg.get("overlap", 256),
        context=pcfg.get("context", 64),
        traversal=traversal_override or pcfg.get("traversal", "raster"),
        score_thr=pcfg.get("score_thr", 0.3),
        nms_iou=pcfg.get("nms_iou", 0.5),
        border_band=pcfg.get("border_band", 64),
        corr_threshold=pcfg.get("corr_threshold", 0.5))
