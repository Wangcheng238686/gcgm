"""CrossTileConsistency: how well the observations of the same final instance
agree with each other (mask IoU on overlaps + class agreement)."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence

import numpy as np

from gcgm.graph.node import InstanceNode
from gcgm.graph.reconciliation import Component
from gcgm.utils.geometry import mask_iou_global


def cross_tile_consistency(components: Sequence[Component],
                           nodes: Sequence[InstanceNode],
                           node_map: Dict[int, InstanceNode] = None
                           ) -> Dict[str, float]:
    node_map = node_map or {n.nid: n for n in nodes}
    ious, cls_agree = [], []
    multi = [c for c in components if len(c) > 1]
    for comp in multi:
        obs = [node_map[nid] for nid in comp.members]
        for a, b in combinations(obs, 2):
            ious.append(mask_iou_global(a.frag, b.frag))
            cls_agree.append(float(np.argmax(a.cls_logits[:-1])
                                   == np.argmax(b.cls_logits[:-1])))
    if not ious:
        return {"cross_mask_iou": 1.0, "cross_class_agreement": 1.0,
                "n_multi_obs_components": 0.0, "n_pairs": 0.0}
    return {"cross_mask_iou": float(np.mean(ious)),
            "cross_class_agreement": float(np.mean(cls_agree)),
            "n_multi_obs_components": float(len(multi)),
            "n_pairs": float(len(ious))}
