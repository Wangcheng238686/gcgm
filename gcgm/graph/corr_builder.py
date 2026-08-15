"""E_corr edge construction: hard gating -> pair scoring -> per-tile-pair
bipartite (Hungarian) matching -> thresholded edges.

Bipartite matching prevents many-to-one collapses; the transitive mega-segment
failure mode of contact-based merging (Remote SAMsing, arXiv:2605.00256) is
further mitigated downstream by score arbitration in the stitcher.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from gcgm.graph.node import InstanceNode
from gcgm.graph.scoring import CorrHeuristic, N_FEATURES, pair_features
from gcgm.tiling.tile_generator import TileGrid
from gcgm.utils.geometry import box_iou, expand_box


@dataclass
class CorrEdge:
    i: int  # node nid
    j: int
    p: float
    feats: np.ndarray  # [N_FEATURES]


def gate_pairs(nodes: Sequence[InstanceNode], grid: TileGrid,
               expand: float = 1.5, max_dist_scale: float = 2.0) -> List[Tuple[int, int]]:
    """Cheap candidate gating (zero learning):

    1. nodes from different tiles whose windows overlap;
    2. expanded global bboxes intersect;
    3. centroid distance < max_dist_scale * max(scale_i, scale_j).
    """
    by_tile: Dict[int, List[int]] = defaultdict(list)
    for n in nodes:
        by_tile[n.tile_id].append(n.nid)
    node_map = {n.nid: n for n in nodes}
    seen = set()
    out: List[Tuple[int, int]] = []
    for t in grid:
        for nid_a in by_tile.get(t.tile_id, []):
            a = node_map[nid_a]
            for t2 in grid:
                if t2.tile_id <= t.tile_id:
                    continue
                # window overlap?
                wa, wb = t.window_box, t2.window_box
                if (wa[0] >= wb[2] or wb[0] >= wa[2]
                        or wa[1] >= wb[3] or wb[1] >= wa[3]):
                    continue
                for nid_b in by_tile.get(t2.tile_id, []):
                    b = node_map[nid_b]
                    key = (min(nid_a, nid_b), max(nid_a, nid_b))
                    if key in seen:
                        continue
                    seen.add(key)
                    if box_iou(expand_box(a.bbox_g, expand),
                               expand_box(b.bbox_g, expand)) <= 0.0:
                        continue
                    d = float(np.hypot(a.centroid_g[0] - b.centroid_g[0],
                                       a.centroid_g[1] - b.centroid_g[1]))
                    if d > max_dist_scale * max(a.scale(), b.scale()):
                        continue
                    out.append(key)
    return out


def _match_one_to_one(cands: List[Tuple[int, int, float]]) -> List[Tuple[int, int, float]]:
    """Greedy 1-1 matching fallback (used when scipy is unavailable)."""
    matched: List[Tuple[int, int, float]] = []
    used_a, used_b = set(), set()
    for i, j, p in sorted(cands, key=lambda x: -x[2]):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((i, j, p))
    return matched


def _match_hungarian(cands: List[Tuple[int, int, float]]) -> List[Tuple[int, int, float]]:
    from scipy.optimize import linear_sum_assignment

    ids_a = sorted({i for i, _, _ in cands})
    ids_b = sorted({j for _, j, _ in cands})
    ra = {v: r for r, v in enumerate(ids_a)}
    cb = {v: c for c, v in enumerate(ids_b)}
    mat = np.zeros((len(ids_a), len(ids_b)), dtype=np.float64)
    for i, j, p in cands:
        mat[ra[i], cb[j]] = p
    row, col = linear_sum_assignment(-mat)
    out = []
    for r, c in zip(row, col):
        if mat[r, c] > 0:
            out.append((ids_a[r], ids_b[c], float(mat[r, c])))
    return out


def build_corr_edges(nodes: Sequence[InstanceNode], grid: TileGrid,
                     scorer: Callable[[np.ndarray], float] = None,
                     threshold: float = 0.5,
                     node_tile: Callable[[int], int] = None) -> List[CorrEdge]:
    """Full E_corr construction.

    scorer: callable(feature vector) -> P(same instance); default heuristic.
    threshold: minimum matched-pair score to keep an edge.
    """
    scorer = scorer or CorrHeuristic()
    node_map = {n.nid: n for n in nodes}
    node_tile = node_tile or (lambda nid: node_map[nid].tile_id)

    cand_nids = gate_pairs(nodes, grid)
    scored: List[Tuple[int, int, float, np.ndarray]] = []
    for i, j in cand_nids:
        feats = pair_features(node_map[i], node_map[j])
        p = scorer(feats)
        if p >= threshold:
            scored.append((i, j, p, feats))

    # group by unordered tile pair, enforce 1-1 matching inside each group
    groups: Dict[Tuple[int, int], List[Tuple[int, int, float, np.ndarray]]] = defaultdict(list)
    for i, j, p, f in scored:
        ta, tb = node_tile(i), node_tile(j)
        groups[(min(ta, tb), max(ta, tb))].append((i, j, p, f))

    try:
        matcher = _match_hungarian
        matcher([])  # probe availability
    except Exception:
        matcher = _match_one_to_one

    feats_map = {(i, j): f for i, j, p, f in scored}
    p_map = {(i, j): p for i, j, p, f in scored}
    edges: List[CorrEdge] = []
    for _, group in groups.items():
        triples = [(i, j, p) for i, j, p, _ in group]
        for i, j, _ in matcher(triples):
            edges.append(CorrEdge(i=i, j=j, p=p_map[(i, j)],
                                  feats=feats_map[(i, j)]))
    return edges


def adjacency(edges: Sequence[CorrEdge]) -> Dict[int, List[Tuple[int, float]]]:
    adj: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for e in edges:
        adj[e.i].append((e.j, e.p))
        adj[e.j].append((e.i, e.p))
    return dict(adj)
