"""Unit tests: graph construction (gating / scoring / Hungarian /
reconciliation) on synthetic nodes with known correspondence GT."""

import numpy as np

from gcgm.graph.corr_builder import build_corr_edges, gate_pairs
from gcgm.graph.node import InstanceNode, node_from_global
from gcgm.graph.reconciliation import reconcile
from gcgm.graph.scoring import CorrHeuristic, CorrMLP, N_FEATURES, pair_features
from gcgm.tiling.tile_generator import TileGrid
from gcgm.utils.geometry import MaskFragment


def _local_mask(t, gbox):
    """Window-frame mask covering the global box (clipped to the window)."""
    x0, y0, x1, y1 = gbox
    m = np.zeros((t.win_h, t.win_w), dtype=bool)
    ix0, iy0 = max(x0, t.x0) - t.x0, max(y0, t.y0) - t.y0
    ix1, iy1 = min(x1, t.x0 + t.win_w) - t.x0, min(y1, t.y0 + t.win_h) - t.y0
    if ix1 > ix0 and iy1 > iy0:
        m[iy0:iy1, ix0:ix1] = True
    return m


def _node(nid, tile, bbox, cls=3, K=15, gid=None, tile_obj=None):
    logits = np.full(K + 1, -5.0, dtype=np.float32)
    logits[cls] = 10.0
    logits[-1] = -5.0
    n = node_from_global(tile, bbox, _local_mask(tile, bbox), logits, 0.9, nid)
    if gid is not None:
        n.gt_gid = gid
    if tile_obj is not None:
        n.obj_token = tile_obj
    return n


def _toy_scene():
    """3x3 grid on 2048^2. Object A observed in tiles 3 (clipped) and 4
    (full), crossing a core boundary; decoy C sits in tile 3 next to A-part,
    competing for A-full in the tile-pair matching; object B is far away in
    tile 1."""
    grid = TileGrid((2048, 2048), tile_size=1024, overlap=256, context=64)
    t3, t4, t1 = grid.tiles[3], grid.tiles[4], grid.tiles[1]
    tok_a = np.sin(np.linspace(0, 5, 256)).astype(np.float32)
    tok_c = np.cos(np.linspace(0, 5, 256)).astype(np.float32)
    nodes = [
        _node(0, t3, [896, 1000, 1088, 1200], gid=1, tile_obj=tok_a),   # A part
        _node(1, t4, [896, 1000, 1152, 1200], gid=1, tile_obj=tok_a),   # A full
        _node(2, t1, [150, 120, 400, 380], gid=2, tile_obj=tok_c),      # B
        _node(3, t3, [950, 1020, 1100, 1180], gid=3, cls=7, tile_obj=tok_c),  # C
    ]
    return grid, nodes


def test_pair_features():
    grid, nodes = _toy_scene()
    f = pair_features(nodes[0], nodes[1])
    assert f.shape == (N_FEATURES,)
    assert 0.5 < f[0] <= 1.0            # bbox IoU of nested A observations
    assert 0.5 < f[1] <= 1.0            # mask IoU likewise
    assert f[2] > 0.99                  # same appearance token
    assert f[4] < 1e-3                  # same class -> JS ~ 0
    f2 = pair_features(nodes[0], nodes[3])
    assert f2[4] > 0.5                  # different class -> high JS


def test_gating_excludes_far_pairs():
    grid, nodes = _toy_scene()
    pairs = gate_pairs(nodes, grid)
    assert (0, 1) in pairs              # A <-> A (cross tile 3<->4)
    assert (1, 3) in pairs              # C <-> A-full (cross tile 3<->4)
    assert (0, 3) not in pairs          # same tile: never a candidate
    assert (2, 0) not in pairs and (2, 1) not in pairs  # B far away


def test_build_edges_and_matching():
    grid, nodes = _toy_scene()
    edges = build_corr_edges(nodes, grid, threshold=0.5)
    pairs = {(min(e.i, e.j), max(e.i, e.j)) for e in edges}
    assert (0, 1) in pairs              # A observations linked
    # decoy C loses the 1-1 matching against the true A pair within tile
    # pair (3, 4), even though it gates in as a candidate
    assert (1, 3) not in pairs
    for e in edges:
        if {e.i, e.j} == {0, 1}:
            assert e.p > 0.7


def test_reconcile_components():
    grid, nodes = _toy_scene()
    edges = build_corr_edges(nodes, grid, threshold=0.5)
    comps = reconcile(nodes, edges)
    by_member = {}
    for c in comps:
        for m in c.members:
            by_member[m] = c.cid
    assert by_member[0] == by_member[1] != by_member[2]
    assert len(comps) == 3


def test_heuristic_scorer_bounds():
    s = CorrHeuristic()
    z = np.zeros(N_FEATURES, dtype=np.float32)
    assert abs(s(z) - 0.1) < 1e-6       # only the class-agreement term fires
    good = z.copy()
    good[0] = good[1] = good[2] = 1.0   # perfect iou/appearance
    assert abs(s(good) - 1.0) < 1e-6
    assert 0.0 <= s(z) <= 1.0


def test_corr_mlp_forward():
    scorer = CorrMLP.make()
    f = np.random.RandomState(0).randn(N_FEATURES).astype(np.float32)
    p = scorer(f)
    assert 0.0 <= p <= 1.0


if __name__ == "__main__":
    import sys

    from run_all import run_all

    sys.exit(run_all("test_graph"))
