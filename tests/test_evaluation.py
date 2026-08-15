"""Unit tests: evaluation metrics (corr P/R, duplicates, consistency,
scan-order aggregation)."""

import numpy as np

from gcgm.evaluation.consistency import cross_tile_consistency
from gcgm.evaluation.corr_metrics import corr_precision_recall, gt_pairs
from gcgm.evaluation.duplicates import duplicate_rate
from gcgm.evaluation.scan_order import scan_order_variance
from gcgm.graph.corr_builder import CorrEdge
from gcgm.graph.node import InstanceNode, node_from_global
from gcgm.graph.reconciliation import Component
from gcgm.tiling.tile_generator import TileGrid
from gcgm.utils.geometry import MaskFragment


def _nodes_with_gt():
    grid = TileGrid((2048, 2048))
    t0, t1 = grid.tiles[0], grid.tiles[1]

    def local_mask(t, gbox):
        x0, y0, x1, y1 = gbox
        m = np.zeros((t.win_h, t.win_w), dtype=bool)
        ix0, iy0 = max(x0, t.x0) - t.x0, max(y0, t.y0) - t.y0
        ix1, iy1 = min(x1, t.x0 + t.win_w) - t.x0, \
            min(y1, t.y0 + t.win_h) - t.y0
        if ix1 > ix0 and iy1 > iy0:
            m[iy0:iy1, ix0:ix1] = True
        return m

    def mk(nid, tile, bbox, gid, cls=3):
        logits = np.full(16, -5.0, dtype=np.float32)
        logits[cls] = 10.0
        n = node_from_global(tile, bbox, local_mask(tile, bbox),
                             logits, 0.9, nid)
        n.gt_gid = gid
        return n

    return [mk(0, t0, [896, 100, 1088, 300], gid=1),
            mk(1, t1, [896, 100, 1152, 300], gid=1),
            mk(2, t1, [1200, 1500, 1400, 1700], gid=2, cls=7)]


def test_gt_pairs():
    nodes = _nodes_with_gt()
    assert gt_pairs(nodes) == {(0, 1)}


def test_corr_precision_recall():
    nodes = _nodes_with_gt()
    perfect = [CorrEdge(0, 1, 0.9, np.zeros(7, dtype=np.float32))]
    m = corr_precision_recall(perfect, nodes)
    assert m["corr_precision"] == 1.0 and m["corr_recall"] == 1.0
    wrong = [CorrEdge(0, 2, 0.9, np.zeros(7, dtype=np.float32))]
    m2 = corr_precision_recall(wrong, nodes)
    assert m2["corr_precision"] == 0.0 and m2["corr_recall"] == 0.0
    both = wrong + perfect
    m3 = corr_precision_recall(both, nodes)
    assert m3["corr_precision"] == 0.5 and m3["corr_recall"] == 1.0


def _frag(x0, y0, x1, y1):
    return MaskFragment(mask=np.ones((y1 - y0, x1 - x0), dtype=bool),
                        x0=x0, y0=y0)


def test_duplicate_rate():
    gt = [_frag(0, 0, 100, 100), _frag(500, 500, 600, 600)]
    ok = [_frag(2, 2, 98, 98), _frag(502, 502, 598, 598)]
    assert duplicate_rate(ok, gt)["duplicate_rate"] == 0.0
    dup = ok + [_frag(5, 5, 95, 95)]  # second hit on gt#0
    m = duplicate_rate(dup, gt)
    assert m["duplicate_rate"] == 0.5


def test_cross_tile_consistency():
    nodes = _nodes_with_gt()
    comps = [Component(cid=0, members=[0, 1]), Component(cid=1, members=[2])]
    m = cross_tile_consistency(comps, nodes)
    assert m["n_multi_obs_components"] == 1.0
    # both A observations are nested rectangles: positive IoU
    assert 0.0 < m["cross_mask_iou"] <= 1.0
    assert m["cross_class_agreement"] == 1.0


def test_scan_order_variance():
    def run_fn(order):
        return {"segm_mAP": {"raster": 0.5, "reverse": 0.4,
                             "snake": 0.6, "random": 0.45}[order]}
    out = scan_order_variance(run_fn, metrics=("segm_mAP",))
    assert abs(out["segm_mAP_mean"] - 0.4875) < 1e-9
    assert abs(out["segm_mAP_range"] - 0.2) < 1e-9
    assert out["segm_mAP_std"] > 0


if __name__ == "__main__":
    import sys

    from run_all import run_all

    sys.exit(run_all("test_evaluation"))
