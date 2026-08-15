"""Scan-order sensitivity study (design doc §3.7).

Runs a pipeline factory under raster / reverse / snake / random traversals
and reports per-order metrics plus their spread. For GCGMPipeline the result
must be (near-)identical across orders -- order-invariance by construction;
for SequentialVideoBaseline it is expected to vary.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

ORDERS = ("raster", "reverse", "snake", "random")


def scan_order_variance(run_fn: Callable[[str], Dict[str, float]],
                        orders: Sequence[str] = ORDERS,
                        metrics: Sequence[str] = ("segm_mAP",)
                        ) -> Dict[str, float]:
    """run_fn(order) -> metrics dict (e.g. wraps evaluate_coco on results)."""
    per_order: Dict[str, Dict[str, float]] = {}
    for o in orders:
        per_order[o] = run_fn(o)
    out: Dict[str, float] = {}
    for m in metrics:
        vals = [per_order[o].get(m, float("nan")) for o in orders]
        for o, v in zip(orders, vals):
            out[f"{m}_{o}"] = float(v)
        out[f"{m}_mean"] = float(np.nanmean(vals))
        out[f"{m}_std"] = float(np.nanstd(vals))
        out[f"{m}_range"] = float(np.nanmax(vals) - np.nanmin(vals))
    return out
