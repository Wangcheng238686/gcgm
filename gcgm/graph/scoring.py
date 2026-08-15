"""E_corr edge scoring: heuristic (v1) and learned MLP (v2).

Feature vector g_ij (design doc §3.3):
    [IoU(bbox), IoU(mask), cos(obj_i, obj_j), d_ij / max(scale), JS(cls), br_i, br_j]

Class agreement is NEVER a hard condition -- it only enters via JS divergence.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from gcgm.graph.node import InstanceNode
from gcgm.utils.geometry import box_iou, mask_iou_global

N_FEATURES = 7


def pair_features(a: InstanceNode, b: InstanceNode) -> np.ndarray:
    iou_box = box_iou(a.bbox_g, b.bbox_g)
    iou_mask = mask_iou_global(a.frag, b.frag)
    if a.obj_token is not None and b.obj_token is not None:
        cos = float(np.dot(a.obj_token, b.obj_token)
                    / (np.linalg.norm(a.obj_token) * np.linalg.norm(b.obj_token) + 1e-8))
    else:
        cos = 0.5  # neutral when appearance tokens unavailable
    d = float(np.hypot(a.centroid_g[0] - b.centroid_g[0],
                       a.centroid_g[1] - b.centroid_g[1]))
    dist_scale = d / max(a.scale(), b.scale())
    js = _js_divergence(a.class_probs(), b.class_probs())
    return np.array([iou_box, iou_mask, cos, dist_scale, js,
                     a.border_ratio, b.border_ratio], dtype=np.float32)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1.0)
    q = np.clip(q, 1e-9, 1.0)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * (np.log(p) - np.log(m))))
    kl_qm = float(np.sum(q * (np.log(q) - np.log(m))))
    return 0.5 * (kl_pm + kl_qm)


class CorrHeuristic:
    """Weighted heuristic scorer (v1, training-free).

    p = w_iou_box * IoU + w_iou_mask * IoU_mask + w_cos * cos + w_cls * (1 - JS)
    Distances only gate candidates (see corr_builder.gate_pairs); they are not
    in the score so that heavily truncated (low-IoU) same-instance pairs can
    still be linked via appearance + class evidence.
    """

    def __init__(self, w_iou_box: float = 0.35, w_iou_mask: float = 0.35,
                 w_cos: float = 0.2, w_cls: float = 0.1):
        self.w = (w_iou_box, w_iou_mask, w_cos, w_cls)

    def __call__(self, feats: np.ndarray) -> float:
        iou_box, iou_mask, cos, _dist, js, _br_i, _br_j = feats
        w = self.w
        return float(np.clip(
            w[0] * iou_box + w[1] * iou_mask + w[2] * cos + w[3] * (1.0 - js),
            0.0, 1.0))


class CorrMLP:
    """Learned scorer wrapper around a small torch MLP (v2).

    Kept behind a thin facade so the graph layer does not need torch at
    import time. Trained by tools/train_corr_scorer.py on automatically
    generated correspondence GT (same global_instance_id across tiles).
    """

    def __init__(self, torch_module, device: str = "cpu"):
        self.module = torch_module.to(device).eval()
        self.device = device

    @classmethod
    def make(cls, hidden: int = 32, device: str = "cpu") -> "CorrMLP":
        import torch
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(N_FEATURES, hidden), nn.ReLU(inplace=True),
                    nn.Linear(hidden, hidden // 2), nn.ReLU(inplace=True),
                    nn.Linear(hidden // 2, 1),
                )

            def forward(self, x):
                return torch.sigmoid(self.net(x)).squeeze(-1)

        return cls(_Net(), device=device)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "CorrMLP":
        """Load a scorer checkpoint saved by tools/train_corr_scorer.py."""
        import torch

        scorer = cls.make(device=device)
        ckpt = torch.load(path, map_location=device)
        scorer.module.load_state_dict(ckpt["state_dict"])
        return scorer

    def __call__(self, feats: np.ndarray) -> float:
        import torch

        with torch.no_grad():
            x = torch.as_tensor(np.asarray(feats, dtype=np.float32),
                                device=self.device).unsqueeze(0)
            return float(self.module(x).item())
