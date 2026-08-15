"""Synthetic helpers shared by tests that drive the refiner with the real
SAM2 model (small image, two overlapping observations of one object)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from gcgm.graph.node import InstanceNode
from gcgm.tiling.tile_generator import TileGrid


def make_tiny_scene(H: int = 1536, W: int = 1536,
                    tile: int = 1024, overlap: int = 256):
    """Image + 2 nodes observing one object across a tile boundary, with
    adjacency linking them. Returns (image, nodes, adj)."""
    rng = np.random.RandomState(3)
    image = (rng.rand(H, W, 3) * 255).astype(np.uint8)
    grid = TileGrid((H, W), tile_size=tile, overlap=overlap, context=64)
    t0 = grid.tiles[0]
    t1 = grid.tiles[1]

    def mk(nid, t, gbox, cls=4):
        x0, y0, x1, y1 = gbox
        mask = np.zeros((t.win_h, t.win_w), dtype=bool)
        ix0, iy0 = max(x0, t.x0) - t.x0, max(y0, t.y0) - t.y0
        ix1, iy1 = min(x1, t.x0 + t.win_w) - t.x0, min(y1, t.y0 + t.win_h) - t.y0
        mask[iy0:iy1, ix0:ix1] = True
        logits = np.full(16, -5.0, dtype=np.float32)
        logits[cls] = 10.0
        # build the node directly in global coords
        from gcgm.utils.geometry import MaskFragment, border_ratio

        frag = MaskFragment(mask=mask, x0=t.x0, y0=t.y0)
        return InstanceNode(
            nid=nid, tile_id=t.tile_id, row=t.row, col=t.col,
            bbox_g=[float(x0), float(y0), float(x1), float(y1)],
            frag=frag, centroid_g=(0.5 * (x0 + x1), 0.5 * (y0 + y1)),
            cls_logits=logits, score=0.9,
            obj_token=np.sin(np.linspace(0, 6, 256)).astype(np.float32),
            border_ratio=border_ratio(frag, 64, t.core_box), gt_gid=1)

    nodes = [mk(0, t0, (700, 500, 1050, 800)), mk(1, t1, (700, 500, 1100, 800))]
    adj: Dict[int, List[Tuple[int, float]]] = {0: [(1, 0.9)], 1: [(0, 0.9)]}
    return image, nodes, adj
