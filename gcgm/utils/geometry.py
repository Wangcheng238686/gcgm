"""Geometry / mask helpers shared across modules.

Pure numpy + pure python. No torch here on purpose: these are used by the
orchestration layers (graph, stitch, pipeline) and must be importable without
a GPU stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# boxes
# ---------------------------------------------------------------------------

def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two xyxy boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )
    return float(inter / union) if union > 0 else 0.0


def box_area(a: Sequence[float]) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def box_center(a: Sequence[float]) -> Tuple[float, float]:
    return ((a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0)


def expand_box(a: Sequence[float], ratio: float) -> List[float]:
    """Expand box around its center by `ratio` (1.0 = unchanged)."""
    cx, cy = box_center(a)
    w = (a[2] - a[0]) * ratio / 2.0
    h = (a[3] - a[1]) * ratio / 2.0
    return [cx - w, cy - h, cx + w, cy + h]


# ---------------------------------------------------------------------------
# masks (stored as local bool arrays + global origin; "fragment" repr)
# ---------------------------------------------------------------------------

@dataclass
class MaskFragment:
    """A boolean mask living at a global offset (origin = top-left)."""
    mask: np.ndarray  # bool [h, w]
    x0: int
    y0: int

    @property
    def global_bbox(self) -> List[float]:
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            return [float(self.x0), float(self.y0), float(self.x0), float(self.y0)]
        return [float(self.x0 + xs.min()), float(self.y0 + ys.min()),
                float(self.x0 + xs.max() + 1), float(self.y0 + ys.max() + 1)]

    def centroid(self) -> Tuple[float, float]:
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            return (float(self.x0), float(self.y0))
        return (float(self.x0 + xs.mean()), float(self.y0 + ys.mean()))

    def area(self) -> int:
        return int(self.mask.sum())


def mask_iou_global(m1: MaskFragment, m2: MaskFragment) -> float:
    """IoU of two fragments in global coordinates (overlapping window only)."""
    x1 = max(m1.x0, m2.x0)
    y1 = max(m1.y0, m2.y0)
    x2 = min(m1.x0 + m1.mask.shape[1], m2.x0 + m2.mask.shape[1])
    y2 = min(m1.y0 + m1.mask.shape[0], m2.y0 + m2.mask.shape[0])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    a = m1.mask[y1 - m1.y0:y2 - m1.y0, x1 - m1.x0:x2 - m1.x0]
    b = m2.mask[y1 - m2.y0:y2 - m2.y0, x1 - m2.x0:x2 - m2.x0]
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def border_ratio(mask: MaskFragment, band: int, tile_box: Sequence[float]) -> float:
    """Fraction of mask pixels inside the boundary band of the tile's core area.

    tile_box: xyxy of the tile *core* (useful) area in global coordinates.
    band: width in pixels of the boundary band.
    """
    area = mask.area()
    if area == 0:
        return 0.0
    x1 = max(mask.x0, int(tile_box[0]))
    y1 = max(mask.y0, int(tile_box[1]))
    x2 = min(mask.x0 + mask.mask.shape[1], int(tile_box[2]))
    y2 = min(mask.y0 + mask.mask.shape[0], int(tile_box[3]))
    if x2 <= x1 or y2 <= y1:
        return 1.0  # completely outside the core: treat as fully truncated
    inner = mask.mask[y1 - mask.y0:y2 - mask.y0, x1 - mask.x0:x2 - mask.x0]
    h, w = inner.shape
    yy, xx = np.mgrid[0:h, 0:w]
    gx = xx + x1
    gy = yy + y1
    in_band = (
        (gx - tile_box[0] < band)
        | (tile_box[2] - 1 - gx < band)
        | (gy - tile_box[1] < band)
        | (tile_box[3] - 1 - gy < band)
    )
    touched = np.logical_and(inner, in_band).sum()
    return float(touched / area)


# ---------------------------------------------------------------------------
# aligned crops (refiner coordinate frames)
# ---------------------------------------------------------------------------

@dataclass
class AlignedCrop:
    """A fixed-size crop frame anchored in global coordinates.

    The frame may extend beyond the image on any side; `extract` zero-pads.
    This is the coordinate frame used by the second-pass refiner so that the
    current instance features and retrieved neighbour memories live in the
    same centred local coordinate system (required for RoPE alignment).
    """
    x0: int
    y0: int
    size: int  # square, e.g. 1024

    def to_local(self, pts_xy: np.ndarray) -> np.ndarray:
        """Global points [N,2] -> local pixel coords in this crop frame."""
        pts = np.asarray(pts_xy, dtype=np.float64).copy()
        pts[:, 0] -= self.x0
        pts[:, 1] -= self.y0
        return pts

    def to_local_box(self, box_xyxy: Sequence[float]) -> List[float]:
        return [box_xyxy[0] - self.x0, box_xyxy[1] - self.y0,
                box_xyxy[2] - self.x0, box_xyxy[3] - self.y0]

    def extract(self, image: np.ndarray) -> np.ndarray:
        """image: [H,W,C] uint8. Returns [size,size,C], zero-padded outside."""
        h, w = image.shape[:2]
        c = image.shape[2] if image.ndim == 3 else 1
        out = np.zeros((self.size, self.size, c), dtype=image.dtype)
        sx1 = max(0, self.x0)
        sy1 = max(0, self.y0)
        sx2 = min(w, self.x0 + self.size)
        sy2 = min(h, self.y0 + self.size)
        if sx2 > sx1 and sy2 > sy1:
            out[sy1 - self.y0:sy2 - self.y0, sx1 - self.x0:sx2 - self.x0] = \
                image[sy1:sy2, sx1:sx2]
        return out

    def paste_fragment(self, mask_global: MaskFragment, size: int) -> np.ndarray:
        """Rasterise a global mask fragment into a [size,size] bool array in
        this crop frame (resampled to `size` if requested)."""
        canvas = np.zeros((self.size, self.size), dtype=bool)
        x1 = max(self.x0, mask_global.x0)
        y1 = max(self.y0, mask_global.y0)
        x2 = min(self.x0 + self.size, mask_global.x0 + mask_global.mask.shape[1])
        y2 = min(self.y0 + self.size, mask_global.y0 + mask_global.mask.shape[0])
        if x2 > x1 and y2 > y1:
            canvas[y1 - self.y0:y2 - self.y0, x1 - self.x0:x2 - self.x0] = \
                mask_global.mask[y1 - mask_global.y0:y2 - mask_global.y0,
                                 x1 - mask_global.x0:x2 - mask_global.x0]
        if size != self.size:
            canvas = _resample_bool(canvas, size)
        return canvas

    def make_fragment(self, mask_local: np.ndarray) -> MaskFragment:
        return MaskFragment(mask=mask_local.astype(bool), x0=self.x0, y0=self.y0)


def make_aligned_crop(center_xy: Sequence[float], size: int,
                      image_hw: Tuple[int, int]) -> AlignedCrop:
    """Crop of `size` **exactly centred** on the given point.

    The origin may lie outside the image -- `AlignedCrop.extract` zero-pads
    any out-of-bounds region. Exact centring (no clamping) is required by the
    second pass: the current instance and its retrieved neighbour memories
    must live in the same centred coordinate frame for the RoPE-aligned
    cross-attention. Only when the whole image is smaller than `size` is the
    frame centred on the image.
    """
    H, W = image_hw
    cx, cy = float(center_xy[0]), float(center_xy[1])
    if W <= size:
        x0 = (W - size) // 2
    else:
        x0 = int(round(cx - size / 2.0))
    if H <= size:
        y0 = (H - size) // 2
    else:
        y0 = int(round(cy - size / 2.0))
    return AlignedCrop(x0=x0, y0=y0, size=size)


def _resample_bool(mask: np.ndarray, size: int) -> np.ndarray:
    """Index-based resampling of a bool mask to [size,size]."""
    h, w = mask.shape
    if h == size and w == size:
        return mask
    ys = (np.arange(size) * h / size).astype(int).clip(0, h - 1)
    xs = (np.arange(size) * w / size).astype(int).clip(0, w - 1)
    return mask[np.ix_(ys, xs)]


# ---------------------------------------------------------------------------
# rasterisation on the global canvas (stitcher)
# ---------------------------------------------------------------------------

def paint_fragment(canvas_owner: np.ndarray, canvas_score: np.ndarray,
                   frag: MaskFragment, score: float, next_id: int) -> Tuple[int, int]:
    """Paint a fragment on id/score canvases with score arbitration.

    canvas_owner: int32 [H,W], 0 = background, else instance id.
    canvas_score: float32 [H,W], score of the current owner at each pixel.
    Each call allocates a fresh id (callers paint each logical instance
    exactly once; a pixel owned by a higher-scoring instance is never
    overwritten).
    Returns (used_id, updated_next_id).
    """
    h, w = canvas_owner.shape
    x1 = max(frag.x0, 0)
    y1 = max(frag.y0, 0)
    x2 = min(frag.x0 + frag.mask.shape[1], w)
    y2 = min(frag.y0 + frag.mask.shape[0], h)
    used = next_id
    if x2 <= x1 or y2 <= y1:
        return used, next_id
    sub = frag.mask[y1 - frag.y0:y2 - frag.y0, x1 - frag.x0:x2 - frag.x0]
    own = canvas_owner[y1:y2, x1:x2]
    sco = canvas_score[y1:y2, x1:x2]
    repaint = sub & ((own == 0) | (sco < score))
    own[repaint] = used
    sco[repaint] = score
    return used, next_id + 1
