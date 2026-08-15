"""Sliding-window tiling with overlap and global coordinate bookkeeping.

Design (GCGM-technical-design.md §3.1):
- square tiles of `tile_size` (default 1024, matching SAM2 input), stride =
  tile_size - overlap (default overlap 256 = 25%).
- each tile has a *core* (useful area, disjoint across tiles) and an outer
  padded window that supplies context, mirroring Remote SAMsing's contextual
  padding (refs/sam-mosaic/src/sam_mosaic/io/reader.py).
- all instance coordinates live in the global image frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TileWindow:
    """A tile: padded extraction window + core (useful) area, global coords."""
    tile_id: int
    x0: int  # padded window origin
    y0: int
    win_w: int  # padded window size (<= tile_size + 2*context)
    win_h: int
    cx0: int  # core origin (disjoint useful area)
    cy0: int
    cw: int  # core size
    ch: int
    row: int
    col: int

    @property
    def core_box(self) -> List[float]:
        """Core area as xyxy in global coords."""
        return [float(self.cx0), float(self.cy0),
                float(self.cx0 + self.cw), float(self.cy0 + self.ch)]

    @property
    def window_box(self) -> List[float]:
        return [float(self.x0), float(self.y0),
                float(self.x0 + self.win_w), float(self.y0 + self.win_h)]


class TileGrid:
    """Sliding tile grid over a large image.

    Cores are placed every `tile_size - overlap` pixels and each extends the
    full `tile_size`, so ADJACENT CORES OVERLAP by `overlap` pixels (both
    tiles predict the overlap zone; E_corr deduplicates). Cores jointly
    cover the whole image, with the last row/column ragged (smaller core).
    The extraction window around each core adds `context` pixels on every
    side, clamped to the image, so neighbouring-tile context enters the
    network input.
    """

    def __init__(self, image_hw: Tuple[int, int], tile_size: int = 1024,
                 overlap: int = 256, context: int = 64):
        H, W = image_hw
        if tile_size <= 0 or overlap < 0 or overlap >= tile_size:
            raise ValueError("require 0 <= overlap < tile_size")
        self.image_hw = (int(H), int(W))
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.context = int(context)
        self.stride = self.tile_size - self.overlap
        self._tiles = self._build()

    # -- construction ------------------------------------------------------
    def _build(self) -> List[TileWindow]:
        H, W = self.image_hw
        starts_x = self._axis_starts(W)
        starts_y = self._axis_starts(H)
        tiles: List[TileWindow] = []
        tid = 0
        for r, cy in enumerate(starts_y):
            ch = min(self.tile_size, H - cy)
            for c, cx in enumerate(starts_x):
                cw = min(self.tile_size, W - cx)
                x0 = max(0, cx - self.context)
                y0 = max(0, cy - self.context)
                x1 = min(W, cx + cw + self.context)
                y1 = min(H, cy + ch + self.context)
                tiles.append(TileWindow(
                    tile_id=tid, x0=x0, y0=y0, win_w=x1 - x0, win_h=y1 - y0,
                    cx0=cx, cy0=cy, cw=cw, ch=ch, row=r, col=c))
                tid += 1
        return tiles

    def _axis_starts(self, length: int) -> List[int]:
        """Core origins along one axis; covers [0, length) exactly, cores
        disjoint except at shared edges (cores may be smaller at the end)."""
        starts = list(range(0, max(0, length - self.overlap), self.stride))
        if not starts or starts[-1] + self.tile_size < length:
            # ensure coverage of the tail
            last = max(0, length - self.tile_size)
            if not starts or last > starts[-1]:
                starts.append(last)
        return starts if starts else [0]

    # -- access -------------------------------------------------------------
    @property
    def tiles(self) -> List[TileWindow]:
        return self._tiles

    def __len__(self) -> int:
        return len(self._tiles)

    def __iter__(self) -> Iterator[TileWindow]:
        return iter(self._tiles)

    def core_slice(self, t: TileWindow) -> Tuple[slice, slice]:
        """(ys, xs) slices of the core inside the padded window array."""
        return (slice(t.cy0 - t.y0, t.cy0 - t.y0 + t.ch),
                slice(t.cx0 - t.x0, t.cx0 - t.x0 + t.cw))

    def extract_window(self, image: np.ndarray, t: TileWindow) -> np.ndarray:
        """Padded window pixels [win_h, win_w, C] from a global image."""
        return image[t.y0:t.y0 + t.win_h, t.x0:t.x0 + t.win_w]

    # -- traversal orders (scan-order-invariance study) ---------------------
    def order(self, mode: str = "raster", seed: int = 0) -> List[TileWindow]:
        if mode == "raster":
            return list(self._tiles)
        if mode == "reverse":
            return list(reversed(self._tiles))
        if mode == "snake":
            rows: List[TileWindow] = []
            by_rc = {(t.row, t.col): t for t in self._tiles}
            for r in sorted({t.row for t in self._tiles}):
                cols = sorted({t.col for t in self._tiles})
                cols = cols if r % 2 == 0 else list(reversed(cols))
                rows.extend(by_rc[(r, c)] for c in cols)
            return rows
        if mode == "random":
            rng = np.random.RandomState(seed)
            idx = rng.permutation(len(self._tiles))
            return [self._tiles[i] for i in idx]
        raise ValueError(f"unknown traversal mode: {mode}")


# ---------------------------------------------------------------------------
# coordinate transforms
# ---------------------------------------------------------------------------

def local_to_global(t: TileWindow, pts_xy: np.ndarray) -> np.ndarray:
    """Window-local points [N,2] -> global."""
    pts = np.asarray(pts_xy, dtype=np.float64).copy()
    pts[:, 0] += t.x0
    pts[:, 1] += t.y0
    return pts


def global_to_local(t: TileWindow, pts_xy: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_xy, dtype=np.float64).copy()
    pts[:, 0] -= t.x0
    pts[:, 1] -= t.y0
    return pts


def local_box_to_global(t: TileWindow, box_xyxy: Sequence[float]) -> List[float]:
    return [box_xyxy[0] + t.x0, box_xyxy[1] + t.y0,
            box_xyxy[2] + t.x0, box_xyxy[3] + t.y0]


def tiles_overlapping(grid: TileGrid, box_xyxy: Sequence[float]) -> List[TileWindow]:
    """Tiles whose *window* overlaps a global box (candidate gating support)."""
    out = []
    for t in grid:
        if (box_xyxy[0] < t.window_box[2] and box_xyxy[2] > t.window_box[0]
                and box_xyxy[1] < t.window_box[3] and box_xyxy[3] > t.window_box[1]):
            out.append(t)
    return out


def overlap_corridor(a: TileWindow, b: TileWindow) -> List[float]:
    """xyxy of the overlapping region of two tile *windows*; empty if none."""
    x1 = max(a.window_box[0], b.window_box[0])
    y1 = max(a.window_box[1], b.window_box[1])
    x2 = min(a.window_box[2], b.window_box[2])
    y2 = min(a.window_box[3], b.window_box[3])
    if x2 <= x1 or y2 <= y1:
        return []
    return [x1, y1, x2, y2]
