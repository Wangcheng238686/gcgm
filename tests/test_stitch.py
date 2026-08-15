"""Unit tests: posterior fusion + global stitching."""

import numpy as np

from gcgm.graph.corr_builder import CorrEdge
from gcgm.graph.node import InstanceNode, node_from_global
from gcgm.graph.reconciliation import Component, reconcile
from gcgm.stitch.global_stitcher import (
    GlobalInstance, instances_to_label_map, select_best_observation,
    stitch_global)
from gcgm.stitch.posterior_fusion import fuse_posteriors
from gcgm.tiling.tile_generator import TileGrid
from gcgm.utils.geometry import MaskFragment


def _mk_nodes():
    grid = TileGrid((2048, 2048))
    t0, t1 = grid.tiles[0], grid.tiles[1]
    out = []

    def local_mask(t, gbox):
        x0, y0, x1, y1 = gbox
        m = np.zeros((t.win_h, t.win_w), dtype=bool)
        ix0, iy0 = max(x0, t.x0) - t.x0, max(y0, t.y0) - t.y0
        ix1, iy1 = min(x1, t.x0 + t.win_w) - t.x0, \
            min(y1, t.y0 + t.win_h) - t.y0
        if ix1 > ix0 and iy1 > iy0:
            m[iy0:iy1, ix0:ix1] = True
        return m

    def add(nid, tile, bbox, cls, score, br_override=None):
        logits = np.full(16, -5.0, dtype=np.float32)
        logits[cls] = 10.0
        logits[-1] = -5.0
        n = node_from_global(tile, bbox, local_mask(tile, bbox),
                             logits, score, nid)
        if br_override is not None:
            n.border_ratio = br_override
        out.append(n)

    # component 0: object A seen twice; second observation less truncated,
    # slightly noisier class (votes 3 vs 5)
    add(0, t0, [896, 100, 1088, 300], 3, 0.9, br_override=0.4)
    add(1, t1, [896, 100, 1152, 300], 5, 0.8, br_override=0.0)
    # component 1: object B single observation (row-1 tile covers its coords)
    t4 = grid.tiles[4]
    add(2, t4, [1200, 1500, 1400, 1700], 9, 0.7, br_override=0.0)
    return out


def _edges():
    return [CorrEdge(i=0, j=1, p=0.9, feats=np.zeros(7, dtype=np.float32))]


def test_fuse_posteriors():
    nodes = _mk_nodes()
    comps = reconcile(nodes, _edges())
    post = fuse_posteriors(comps, nodes, _edges())
    assert set(post.keys()) == {c.cid for c in comps}
    comp_a = next(c for c in comps if set(c.members) == {0, 1})
    p = post[comp_a.cid]
    assert p.shape == (15,)
    assert abs(p.sum() - 1.0) < 1e-5
    # both classes got weight; argmax follows the stronger observation
    assert p.argmax() in (3, 5) and p.max() > 0.5


def test_select_best_observation_prefers_refined():
    nodes = _mk_nodes()
    comps = reconcile(nodes, _edges())
    comp_a = next(c for c in comps if set(c.members) == {0, 1})

    class RR:
        def __init__(self, iou):
            self.iou_score = iou

    # no refinement: pick least truncated (nid 1)
    assert select_best_observation(comp_a, {n.nid: n for n in nodes},
                                   {}) == 1
    # refinement of the truncated observation wins by refined iou
    refined = {0: RR(0.85)}
    assert select_best_observation(comp_a, {n.nid: n for n in nodes},
                                   refined) == 0


def test_stitch_global_instances():
    nodes = _mk_nodes()
    edges = _edges()
    comps = reconcile(nodes, edges)
    instances = stitch_global(comps, nodes, (2048, 2048), edges=edges)
    assert len(instances) == 2
    lab = instances_to_label_map(instances, (2048, 2048))
    assert set(np.unique(lab)) == {0} | {i.inst_id for i in instances}
    # instance A covers the union extent via its best observation (nid 1)
    inst_a = next(i for i in instances if i.source_nid == 1)
    ys, xs = np.nonzero(lab == inst_a.inst_id)
    assert xs.max() >= 1150  # reaches the full observation extent


def test_stitch_overlap_arbitration():
    """Two overlapping different components: higher score wins on overlap."""
    grid = TileGrid((2048, 2048))
    t0 = grid.tiles[0]
    mask_hi = np.zeros((t0.win_h, t0.win_w), dtype=bool)
    mask_hi[100:400, 100:400] = True
    mask_lo = np.zeros((t0.win_h, t0.win_w), dtype=bool)
    mask_lo[300:600, 300:600] = True
    n0 = node_from_global(t0, [100, 100, 400, 400], mask_hi,
                          _logits(4), 0.9, 0)
    n1 = node_from_global(t0, [300, 300, 600, 600], mask_lo,
                          _logits(4), 0.5, 1)
    comps = [Component(cid=0, members=[0]), Component(cid=1, members=[1])]
    instances = stitch_global(comps, [n0, n1], (2048, 2048))
    lab = instances_to_label_map(instances, (2048, 2048))
    # overlap pixel (350,350): owner should be the higher-scoring instance
    hi = next(i for i in instances if i.score > 0.8)
    lo = next(i for i in instances if i.score < 0.6)
    assert hi.inst_id != lo.inst_id
    assert lab[350, 350] == hi.inst_id
    assert lab[500, 500] == lo.inst_id  # lo-only region still owned by lo


def _logits(cls, K=15):
    z = np.full(K + 1, -5.0, dtype=np.float32)
    z[cls] = 10.0
    return z


if __name__ == "__main__":
    import sys

    from run_all import run_all

    sys.exit(run_all("test_stitch"))
