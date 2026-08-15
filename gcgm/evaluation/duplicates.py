"""DuplicateRate: same GT instance captured by >=2 final instances.

A final instance is matched to the GT instance it overlaps most (mask IoU
>= iou_thr); a GT captured by multiple final instances counts as duplicated.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from gcgm.utils.geometry import MaskFragment, mask_iou_global


def duplicate_rate(pred_frags: Sequence[MaskFragment],
                   gt_frags: Sequence[MaskFragment],
                   iou_thr: float = 0.5) -> Dict[str, float]:
    """Returns duplicate rate and counts. Both sequences are global-frame
    fragments (final instances / GT instances)."""
    if len(gt_frags) == 0:
        return {"duplicate_rate": 0.0, "n_gt": 0.0, "n_duplicated_gt": 0.0,
                "n_pred": float(len(pred_frags))}
    hits = np.zeros(len(gt_frags), dtype=np.int32)
    for pf in pred_frags:
        best, best_iou = -1, iou_thr
        for g, gf in enumerate(gt_frags):
            iou = mask_iou_global(pf, gf)
            if iou >= best_iou:
                best, best_iou = g, iou
        if best >= 0:
            hits[best] += 1
    n_dup = int((hits > 1).sum())
    return {"duplicate_rate": float(n_dup / len(gt_frags)),
            "n_gt": float(len(gt_frags)),
            "n_duplicated_gt": float(n_dup),
            "n_pred": float(len(pred_frags))}
