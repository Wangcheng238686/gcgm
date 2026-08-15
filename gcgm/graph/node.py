"""Graph nodes: first-pass per-tile predictions -> global instance nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from gcgm.tiling.tile_generator import TileGrid, TileWindow
from gcgm.utils.geometry import MaskFragment, border_ratio, box_center


@dataclass
class InstancePred:
    """One instance prediction in *tile-window-local* coordinates (pass 1)."""
    bbox: List[float]              # xyxy, window-local pixels
    score: float                   # detection score (cls prob * det score)
    cls_logits: np.ndarray         # [K+1], background expected LAST (mmdet conv)
    mask: np.ndarray               # bool [h, w], window-local
    obj_token: Optional[np.ndarray] = None  # [D] appearance token (RoI feat / obj_ptr)

    def to_coco(self) -> Dict:
        from pycocotools import mask as mask_utils  # lazy
        rle = mask_utils.encode(np.asfortranarray(self.mask))
        rle["counts"] = rle["counts"].decode("utf-8")
        return {"bbox": list(map(float, self.bbox)), "score": float(self.score),
                "cls_logits": self.cls_logits.tolist(), "segmentation": rle}


@dataclass
class InstanceNode:
    """Graph node: an instance observation in *global* coordinates."""
    nid: int
    tile_id: int
    row: int
    col: int
    bbox_g: List[float]            # xyxy global
    frag: MaskFragment             # mask at global origin
    centroid_g: Tuple[float, float]
    cls_logits: np.ndarray         # [K+1]
    score: float
    obj_token: Optional[np.ndarray]
    border_ratio: float
    gt_gid: Optional[int] = None   # ground-truth global instance id (eval only)

    @property
    def num_classes(self) -> int:
        return int(self.cls_logits.shape[0]) - 1

    def class_probs(self) -> np.ndarray:
        """Softmax over the K foreground classes (background logit dropped)."""
        z = np.asarray(self.cls_logits[:-1], dtype=np.float64)
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def scale(self) -> float:
        return float(np.sqrt(max(1.0, (self.bbox_g[2] - self.bbox_g[0])
                                 * (self.bbox_g[3] - self.bbox_g[1]))))

    def entropy(self) -> float:
        p = self.class_probs()
        p = np.clip(p, 1e-9, 1.0)
        return float(-(p * np.log(p)).sum())


def build_nodes(tile_preds: Dict[int, List[InstancePred]],
                grid: TileGrid, band: int = 64,
                gt_gids: Optional[Dict[int, List[int]]] = None) -> List[InstanceNode]:
    """Convert per-tile local predictions into global graph nodes.

    tile_preds: {tile_id: [InstancePred,...]} in window-local coordinates.
    gt_gids: optional parallel structure of ground-truth global instance ids
             (only available on evaluation data prepared by gcgm tiling prep).
    """
    nodes: List[InstanceNode] = []
    nid = 0
    for t in grid:
        preds = tile_preds.get(t.tile_id, [])
        gids = (gt_gids or {}).get(t.tile_id, [])
        for k, p in enumerate(preds):
            gx0 = p.bbox[0] + t.x0
            gy0 = p.bbox[1] + t.y0
            frag = MaskFragment(mask=p.mask.astype(bool), x0=t.x0, y0=t.y0)
            nodes.append(InstanceNode(
                nid=nid, tile_id=t.tile_id, row=t.row, col=t.col,
                bbox_g=[gx0, gy0, p.bbox[2] + t.x0, p.bbox[3] + t.y0],
                frag=frag,
                centroid_g=(0.5 * (gx0 + p.bbox[2] + t.x0),
                            0.5 * (gy0 + p.bbox[3] + t.y0)),
                cls_logits=np.asarray(p.cls_logits, dtype=np.float32),
                score=float(p.score),
                obj_token=(None if p.obj_token is None
                           else np.asarray(p.obj_token, dtype=np.float32)),
                border_ratio=border_ratio(frag, band, t.core_box),
                gt_gid=(gids[k] if k < len(gids) else None),
            ))
            nid += 1
    return nodes


def node_from_global(tile: TileWindow, bbox_g: Sequence[float],
                     mask_local: np.ndarray, cls_logits: np.ndarray,
                     score: float, nid: int,
                     obj_token: Optional[np.ndarray] = None,
                     band: int = 64) -> InstanceNode:
    """Direct constructor for a node already expressed in global coordinates
    (mask_local lives in the tile window frame)."""
    frag = MaskFragment(mask=mask_local.astype(bool), x0=tile.x0, y0=tile.y0)
    return InstanceNode(
        nid=nid, tile_id=tile.tile_id, row=tile.row, col=tile.col,
        bbox_g=list(map(float, bbox_g)), frag=frag,
        centroid_g=(box_center(bbox_g)[0], box_center(bbox_g)[1]),
        cls_logits=np.asarray(cls_logits, dtype=np.float32), score=float(score),
        obj_token=obj_token, border_ratio=border_ratio(frag, band, tile.core_box))
