"""Global stitching: E_corr components -> final global instances.

Per component, exactly ONE observation is chosen as the final mask
("best observation" policy, design doc §3.6):

  1. prefer a refined mask (pass 2) with the highest refined IoU score;
  2. else the first-pass observation with the lowest border_ratio
     (least truncated), ties broken by detection score;

The component's other observations are DISCARDED (not unioned) -- unions of
misaligned fragments create seams and mega-segments (the failure mode Remote
SAMsing documented). Completeness across the seam is the job of the
identity-memory refinement, not of geometric union.

Overlap between different components is arbitrated per-pixel by score
(utils.geometry.paint_fragment).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from gcgm.graph.node import InstanceNode
from gcgm.graph.reconciliation import Component
from gcgm.stitch.posterior_fusion import fuse_posteriors
from gcgm.utils.geometry import MaskFragment, paint_fragment


@dataclass
class GlobalInstance:
    inst_id: int
    cls_id: int                # argmax over fused foreground classes
    cls_prob: float
    score: float
    frag: MaskFragment
    source_nid: int            # which observation produced the mask
    refined: bool


def select_best_observation(comp: Component,
                            node_map: Dict[int, InstanceNode],
                            refined: Dict[int, "object"]) -> Optional[int]:
    """nid of the observation whose mask becomes the component's output."""
    if not comp.members:
        return None
    refined_nids = [nid for nid in comp.members if nid in refined]
    if refined_nids:
        return max(refined_nids,
                   key=lambda nid: refined[nid].iou_score)
    return min(comp.members,
               key=lambda nid: (node_map[nid].border_ratio,
                                -node_map[nid].score))


def stitch_global(components: Sequence[Component],
                  nodes: Sequence[InstanceNode],
                  image_hw: Sequence[int],
                  refined: Optional[Dict[int, object]] = None,
                  edges: Optional[Sequence] = None,
                  score_of=None) -> List[GlobalInstance]:
    """Assemble final global instances on the full-image canvas.

    refined: {nid: RefinedResult} from the second pass (optional).
    score_of: callable(node, refined_result) -> paint score; default:
              refined iou if refined else detection score.
    """
    node_map = {n.nid: n for n in nodes}
    refined = refined or {}
    posteriors = fuse_posteriors(components, nodes, edges, node_map)
    H, W = int(image_hw[0]), int(image_hw[1])
    canvas_owner = np.zeros((H, W), dtype=np.int32)
    canvas_score = np.zeros((H, W), dtype=np.float32)
    inst_id = 1
    results: List[GlobalInstance] = []

    for comp in components:
        nid = select_best_observation(comp, node_map, refined)
        if nid is None:
            continue
        node = node_map[nid]
        rr = refined.get(nid)
        frag = rr.frag if rr is not None else node.frag
        if rr is not None:
            score = float(rr.iou_score)
        else:
            score = float(node.score)
        if score_of is not None:
            score = float(score_of(node, rr))
        probs = posteriors[comp.cid]
        cls_id = int(np.argmax(probs))
        used, inst_id = paint_fragment(canvas_owner, canvas_score,
                                       frag, score, inst_id)
        results.append(GlobalInstance(
            inst_id=used, cls_id=cls_id, cls_prob=float(probs[cls_id]),
            score=score, frag=frag, source_nid=nid,
            refined=rr is not None))
    return results


def instances_to_label_map(instances: Sequence[GlobalInstance],
                           image_hw: Sequence[int]) -> np.ndarray:
    """instance-id map [H,W] int32 (0 = background).

    Painted in ascending-score order so that, on overlaps between different
    instances, the higher-scoring instance is written last (consistent with
    the score arbitration in stitch_global).
    """
    H, W = int(image_hw[0]), int(image_hw[1])
    out = np.zeros((H, W), dtype=np.int32)
    for inst in sorted(instances, key=lambda i: i.score):
        x1 = max(0, inst.frag.x0)
        y1 = max(0, inst.frag.y0)
        x2 = min(W, inst.frag.x0 + inst.frag.mask.shape[1])
        y2 = min(H, inst.frag.y0 + inst.frag.mask.shape[0])
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = np.where(
                inst.frag.mask[y1 - inst.frag.y0:y2 - inst.frag.y0,
                               x1 - inst.frag.x0:x2 - inst.frag.x0],
                inst.inst_id, out[y1:y2, x1:x2])
    return out
