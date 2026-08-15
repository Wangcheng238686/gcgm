"""Unit tests: tiling grid + coordinate transforms (pure python/numpy)."""

import numpy as np

from gcgm.tiling.tile_generator import (
    TileGrid, global_to_local, local_box_to_global, local_to_global,
    overlap_corridor, tiles_overlapping)


def make_grid(H=2048, W=2048, tile=1024, overlap=256, context=64):
    return TileGrid((H, W), tile_size=tile, overlap=overlap, context=context)


def test_grid_covers_image():
    g = make_grid()
    assert len(g) == 9  # 3x3
    covered = np.zeros((2048, 2048), dtype=int)
    for t in g:
        covered[t.cy0:t.cy0 + t.ch, t.cx0:t.cx0 + t.cw] += 1
    assert (covered >= 1).all(), "cores must cover the full image"
    # adjacent cores overlap by exactly `overlap` px: x=900 lies in the
    # overlap of col0 [0,1024) and col1 [768,1792); x=400 only in col0
    assert covered[0, 400] == 1 and covered[0, 900] == 2


def test_window_padding_clamped():
    g = make_grid()
    t0 = g.tiles[0]
    assert t0.x0 == 0 and t0.y0 == 0
    # interior tile gets context on all sides
    t4 = g.tiles[4]
    assert t4.x0 == t4.cx0 - 64 and t4.y0 == t4.cy0 - 64
    # ragged last core
    tlast = g.tiles[-1]
    assert tlast.cx0 + tlast.cw == 2048


def test_coordinate_roundtrip():
    g = make_grid()
    t = g.tiles[4]
    pts = np.array([[100.0, 200.0], [500.0, 700.0]])
    glob = local_to_global(t, pts)
    back = global_to_local(t, glob)
    assert np.allclose(pts, back)
    box = [10.0, 20.0, 300.0, 400.0]
    gbox = local_box_to_global(t, box)
    assert np.allclose(np.array(gbox) - np.array(box),
                       [t.x0, t.y0, t.x0, t.y0])


def test_extract_window_shape():
    g = make_grid()
    img = np.zeros((2048, 2048, 3), dtype=np.uint8)
    for t in g:
        w = g.extract_window(img, t)
        assert w.shape == (t.win_h, t.win_w, 3)


def test_traversal_orders():
    g = make_grid()
    r = [t.tile_id for t in g.order("raster")]
    rev = [t.tile_id for t in g.order("reverse")]
    snake = [t.tile_id for t in g.order("snake")]
    rand = [t.tile_id for t in g.order("random", seed=0)]
    assert r == list(range(9))
    assert rev == list(reversed(r))
    assert sorted(snake) == r and snake != r
    assert sorted(rand) == r


def test_overlap_corridor():
    g = make_grid()
    a, b = g.tiles[0], g.tiles[1]
    c = overlap_corridor(a, b)
    assert c and c[2] - c[0] > 0
    # non-adjacent diagonal tiles: corridor may still exist via context, but
    # far-apart tiles have none
    assert overlap_corridor(g.tiles[0], g.tiles[8]) == []


def test_tiles_overlapping_box():
    g = make_grid()
    tiles = tiles_overlapping(g, [1000.0, 1000.0, 1030.0, 1030.0])
    assert len(tiles) >= 2  # boundary region seen by multiple tiles


def test_aligned_crop_exact_centring_no_clamp():
    """Audit M2 regression: crops must be exactly centred (out-of-bounds
    origins allowed, extraction zero-pads) so current instance and neighbour
    crops share one centred coordinate frame."""
    from gcgm.utils.geometry import make_aligned_crop

    img = np.zeros((2048, 2048, 3), dtype=np.uint8)
    # instance centred near the top-left corner: crop origin must go negative
    c = make_aligned_crop((100.0, 80.0), 1024, (2048, 2048))
    assert c.x0 == int(round(100.0 - 512)) and c.y0 == int(round(80.0 - 512))
    extracted = c.extract(img)
    assert extracted.shape == (1024, 1024, 3)  # zero-padded, no crash
    assert extracted.sum() == 0  # fully outside content region here
    # interior point: still exactly centred
    c2 = make_aligned_crop((1024.0, 1024.0), 1024, (2048, 2048))
    assert (c2.x0, c2.y0) == (512, 512)
    # tiny image: centred on the image instead
    c3 = make_aligned_crop((10.0, 10.0), 1024, (600, 600))
    assert c3.x0 == (600 - 1024) // 2 and c3.y0 == (600 - 1024) // 2


if __name__ == "__main__":
    import sys

    from run_all import run_all

    sys.exit(run_all("test_tiling"))
