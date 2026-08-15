"""E_corr quality metrics (design doc §3.7): correspondence precision / recall
against automatically generated GT (same global_instance_id across tiles)."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

from gcgm.graph.corr_builder import CorrEdge
from gcgm.graph.node import InstanceNode


def gt_pairs(nodes: Sequence[InstanceNode]) -> Set[Tuple[int, int]]:
    """Ground-truth same-instance pairs among nodes that carry gt_gid."""
    by_gid: Dict[int, list] = {}
    for n in nodes:
        if n.gt_gid is not None:
            by_gid.setdefault(n.gt_gid, []).append(n.nid)
    pairs: Set[Tuple[int, int]] = set()
    for members in by_gid.values():
        ids = sorted(members)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pairs.add((ids[i], ids[j]))
    return pairs


def corr_precision_recall(edges: Sequence[CorrEdge],
                          nodes: Sequence[InstanceNode]
                          ) -> Dict[str, float]:
    gt = gt_pairs(nodes)
    pred = {(min(e.i, e.j), max(e.i, e.j)) for e in edges}
    tp = len(pred & gt)
    prec = tp / len(pred) if pred else 1.0
    rec = tp / len(gt) if gt else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"corr_precision": prec, "corr_recall": rec, "corr_f1": f1,
            "n_gt_pairs": float(len(gt)), "n_pred_pairs": float(len(pred))}
