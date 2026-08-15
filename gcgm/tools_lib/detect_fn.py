"""Glue between the mmdet detector and the GCGM pipeline.

`make_mmdet_detect_fn` wraps a trained GCGMDetector into the detector-
agnostic callable consumed by FirstPassEngine:

- builds the model via `mmdet.apis.init_detector` (registers our modules via
  the config's custom_imports and LOADS THE CHECKPOINT);
- letterboxes each tile window to the network input square (equal-ratio
  resize + pad, never truncation) via the pure `letterbox_window` helper,
  and reports the TRUE scale_factor so mmdet maps boxes/masks back to
  window coordinates correctly;
- feeds BGR float [0,255] (mmdet convention; the pipeline windows are RGB,
  we flip here, the data_preprocessor's bgr_to_rgb flips back);
- emits InstancePred with FIXED-LENGTH cls_logits [num_classes+1]
  (background last), so downstream posterior fusion keeps a stable layout.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np


def letterbox_window(window: np.ndarray, net_size: int = 1024
                     ) -> Tuple[np.ndarray, Tuple[float, float],
                                Tuple[int, int]]:
    """Equal-ratio resize into a net_size x net_size canvas, zero-padded on
    right/bottom (content anchored top-left). Never truncates.

    Returns (canvas float32 [net,net,3] BGR-order as given, (w_scale, h_scale)
    mapping window -> canvas, (scaled_h, scaled_w) content size in canvas).
    """
    h, w = window.shape[:2]
    s = net_size / float(max(h, w))
    new_w, new_h = max(1, int(round(w * s))), max(1, int(round(h * s)))
    resized = np.zeros((new_h, new_w, window.shape[2]), dtype=np.float32)
    # bilinear via simple indexing fallback if cv2 unavailable
    try:
        import cv2

        resized = cv2.resize(window.astype(np.float32), (new_w, new_h),
                             interpolation=cv2.INTER_LINEAR)
    except ImportError:
        ys = (np.arange(new_h) * (h / new_h)).astype(int).clip(0, h - 1)
        xs = (np.arange(new_w) * (w / new_w)).astype(int).clip(0, w - 1)
        resized = window[np.ix_(ys, xs)].astype(np.float32)
    canvas = np.zeros((net_size, net_size, window.shape[2]), dtype=np.float32)
    canvas[:new_h, :new_w] = resized
    return canvas, (new_w / float(w), new_h / float(h)), (new_h, new_w)


def make_mmdet_detect_fn(config: str, checkpoint: str,
                         device: str = "cuda",
                         score_thr: float = 0.05,
                         num_classes: int = 15) -> Callable:
    """Returns detect_fn(window_rgb_uint8) -> List[InstancePred].

    Window coordinates are preserved: mmdet's rescale path divides boxes by
    scale_factor and interpolates masks via ori_rescaled_size -> ori_shape,
    which exactly inverts `letterbox_window`.
    """
    import torch
    from mmdet.apis import init_detector
    from mmdet.structures import DetDataSample
    from mmengine.structures import InstanceData

    from gcgm.graph.node import InstancePred

    model = init_detector(config, checkpoint, device=device)
    net_size = 1024  # network input square (must match the test pipeline)

    @torch.no_grad()
    def detect_fn(window: np.ndarray) -> List[InstancePred]:
        h, w = window.shape[:2]
        window_bgr = np.ascontiguousarray(window[..., ::-1])  # RGB -> BGR
        canvas, (ws, hs), (sh, sw) = letterbox_window(window_bgr, net_size)
        x = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).to(device)

        data_sample = DetDataSample()
        data_sample.set_metainfo({
            "img_id": 0, "img_path": "",
            "ori_shape": (h, w, 3),
            "img_shape": (sh, sw, 3),
            "batch_input_shape": (net_size, net_size),
            "scale_factor": (ws, hs),
            "pad_shape": (net_size, net_size, 3),
        })
        preds = model.test_step([{"inputs": x, "data_samples": data_sample}])
        out: List[InstancePred] = []
        if not preds:
            return out
        inst: InstanceData = preds[0].pred_instances
        masks = inst.get("masks", None)
        for k in range(len(inst.scores)):
            if float(inst.scores[k]) < score_thr:
                continue
            cls = int(inst.labels[k])
            logits = np.full(num_classes + 1, -10.0, dtype=np.float32)
            logits[cls] = 20.0  # one-hot stand-in; real soft logits can be
            # threaded through by extending the bbox head output
            m = masks[k].cpu().numpy() if masks is not None else np.zeros(
                (h, w), dtype=bool)
            out.append(InstancePred(
                bbox=[float(v) for v in inst.bboxes[k].cpu().numpy()],
                score=float(inst.scores[k]),
                cls_logits=logits,
                mask=m.astype(bool)))
        return out

    return detect_fn
