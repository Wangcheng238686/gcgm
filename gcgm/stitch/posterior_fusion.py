"""Class-posterior fusion along E_corr components.

final logits_c = sum_j w_j * logits_j ,  w_j = score_j * P_corr(j -> component)
self-observation weight: score_i * 1.0

Working on logits (not probabilities) keeps the fusion a weighted mean of
log-odds; softmax over foreground classes is applied by the caller.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from gcgm.graph.corr_builder import CorrEdge
from gcgm.graph.node import InstanceNode
from gcgm.graph.reconciliation import Component


def fuse_posteriors(components: Sequence[Component],
                    nodes: Sequence[InstanceNode],
                    edges: Optional[Sequence[CorrEdge]] = None,
                    node_map: Optional[Dict[int, InstanceNode]] = None
                    ) -> Dict[int, np.ndarray]:
    """component cid -> fused foreground class probabilities [K]."""
    node_map = node_map or {n.nid: n for n in nodes}
    edge_p: Dict[tuple, float] = {(min(e.i, e.j), max(e.i, e.j)): e.p
                                  for e in (edges or [])}
    out: Dict[int, np.ndarray] = {}
    for comp in components:
        members = set(comp.members)
        logits = None
        wsum = 0.0
        for nid in comp.members:
            n = node_map[nid]
            w = float(n.score)
            if len(members) > 1:
                p_corr = max((p for (a, b), p in edge_p.items()
                              if (a == nid and b in members)
                              or (b == nid and a in members)), default=1.0)
                w *= p_corr
            lg = np.asarray(n.cls_logits[:-1], dtype=np.float64)  # drop bg
            logits = w * lg if logits is None else logits + w * lg
            wsum += w
        fused = logits / max(wsum, 1e-8)
        # softmax
        z = fused - fused.max()
        e = np.exp(z)
        out[comp.cid] = e / e.sum()
    return out
