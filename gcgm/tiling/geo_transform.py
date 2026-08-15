"""Tile-local <-> global coordinate transforms (kept here so callers can
import a single small module; implementations live in tile_generator)."""

from gcgm.tiling.tile_generator import (
    TileGrid,
    TileWindow,
    global_to_local,
    local_box_to_global,
    local_to_global,
    overlap_corridor,
    tiles_overlapping,
)

__all__ = [
    "TileGrid",
    "TileWindow",
    "local_to_global",
    "global_to_local",
    "local_box_to_global",
    "tiles_overlapping",
    "overlap_corridor",
]
