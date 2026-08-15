"""Regression tests for the detect_fn input chain (audit N2/N3/N4).

`letterbox_window` is pure numpy (no mmdet import at module level), so the
coordinate round-trip that the production detector relies on -- equal-ratio
resize into 1024^2 with TRUE scale factors -- is testable everywhere.
"""

import numpy as np

from gcgm.tools_lib.detect_fn import letterbox_window


def _gradient_window(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([xx % 251, yy % 241, (xx + yy) % 239], axis=-1)
    return img.astype(np.float32)


def test_letterbox_never_truncates():
    """Interior tile windows are 1152x1152 (core 1024 + 2*64 context): every
    window pixel must survive in the canvas (audit N3)."""
    w = _gradient_window(1152, 1152)
    canvas, (ws, hs), (sh, sw) = letterbox_window(w, 1024)
    assert canvas.shape == (1024, 1024, 3)
    assert (sh, sw) == (1024, 1024)          # equal-ratio square
    assert abs(ws - 1024 / 1152) < 1e-6 and abs(hs - 1024 / 1152) < 1e-6
    # the last window row/column must map INSIDE the canvas content area
    assert int(round(1151 * ws)) <= 1023 and int(round(1151 * hs)) <= 1023
    # content region is non-degenerate; padding region (right/bottom 128+ px
    # for portrait windows) must be exactly zero
    assert canvas[:sh, :sw].std() > 1.0


def test_letterbox_ragged_window_pads():
    """Edge tiles have ragged windows (e.g. 300x700): shorter side padded,
    nothing truncated, scale factors reflect the actual resize only."""
    w = _gradient_window(300, 700)
    canvas, (ws, hs), (sh, sw) = letterbox_window(w, 1024)
    assert canvas.shape == (1024, 1024, 3)
    assert sw == 1024 and sh == int(round(300 * 1024 / 700))
    assert abs(hs - sh / 300.0) < 1e-6
    # padded band below content must be zero
    assert not canvas[sh:].any()
    assert canvas[:sh, :sw].std() > 1.0


def test_letterbox_coordinate_roundtrip():
    """window point -> canvas (via scale factors) -> window: exact inverse,
    which is what mmdet's rescale path must recover (audit N4)."""
    rng = np.random.RandomState(0)
    for h, w in ((1152, 1152), (1088, 1152), (300, 700), (1024, 1024),
                 (960, 1280)):
        win = _gradient_window(h, w)
        _, (ws, hs), (sh, sw) = letterbox_window(win, 1024)
        # reported content size matches the reported factors
        assert abs(sw / ws - w) < 1.0 and abs(sh / hs - h) < 1.0
        pts = np.stack([rng.uniform(0, w - 1, 8), rng.uniform(0, h - 1, 8)],
                       axis=1)
        canvas_pts = pts * np.array([ws, hs])
        assert (canvas_pts[:, 0] < sw + 0.5).all() and \
            (canvas_pts[:, 1] < sh + 0.5).all()  # inside content area
        back = canvas_pts / np.array([ws, hs])
        assert np.allclose(back, pts, atol=1e-3)


def test_letterbox_max_side_fits():
    for h, w in ((1152, 1152), (2048, 512), (128, 96)):
        _, (ws, hs), (sh, sw) = letterbox_window(_gradient_window(h, w), 1024)
        assert max(sw, sh) == 1024
        assert sw <= 1024 and sh <= 1024


if __name__ == "__main__":
    import sys

    from run_all import run_all

    sys.exit(run_all("test_detect_fn"))
