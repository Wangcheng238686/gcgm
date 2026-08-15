"""Boundary AP and full-image COCO evaluation.

Requires pycocotools on the evaluation box (lazy import). AP_boundary keeps
only GT instances intersecting the tile boundary band and only predictions
that can match them -- a diagnostic metric, clearly not an official iSAID
number (design doc §3.7).
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

import numpy as np


def _boundary_gt_ids(gt: Dict, grid) -> set:
    """GT ids whose bbox intersects any tile-core boundary band."""
    band = getattr(grid, "context", 64)
    keep = set()
    for ann in gt["annotations"]:
        x, y, w, h = ann["bbox"]
        b = [x, y, x + w, y + h]
        for t in grid:
            cb = t.core_box
            near = (
                abs(b[0] - cb[0]) < band or abs(b[2] - cb[0]) < band
                or abs(b[0] - cb[2]) < band or abs(b[2] - cb[2]) < band
                or abs(b[1] - cb[1]) < band or abs(b[3] - cb[1]) < band
                or abs(b[1] - cb[3]) < band or abs(b[3] - cb[3]) < band
            )
            inside = not (b[2] <= cb[0] or b[0] >= cb[2]
                          or b[3] <= cb[1] or b[1] >= cb[3])
            if inside and near:
                keep.add(ann["id"])
    return keep


def evaluate_coco(pred_json: str, gt_json: str,
                  grid=None, subset: str = "all") -> Dict[str, float]:
    """COCO bbox+segm AP.

    subset='boundary': GT annotations are filtered (in-memory, via a temp
    json) to those intersecting the tile-core boundary band before running
    COCOeval, so precision/recall are computed against the boundary-GT
    population only. Note the standard subset-AP caveat: predictions that
    would match non-boundary GT remain in the DT pool and count as false
    positives; report it as a diagnostic, not an official number.
    Requires pycocotools.
    """
    import json as _json
    import os
    import tempfile

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if subset == "boundary":
        assert grid is not None, "boundary subset needs the tile grid"
        with open(gt_json, "r", encoding="utf-8") as f:
            gt = _json.load(f)
        keep = _boundary_gt_ids(gt, grid)
        gt = dict(gt)
        gt["annotations"] = [a for a in gt["annotations"] if a["id"] in keep]
        fd, tmp = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            _json.dump(gt, f)
        gt_json = tmp

    coco_gt = COCO(gt_json)
    dts = coco_gt.loadRes(pred_json)

    out: Dict[str, float] = {}
    for iou_type in ("segm", "bbox"):
        e = COCOeval(coco_gt, dts, iou_type)
        e.evaluate()
        e.accumulate()
        e.summarize()
        out[f"{iou_type}_mAP"] = float(e.stats[0])
        out[f"{iou_type}_mAP50"] = float(e.stats[1])
    return out
