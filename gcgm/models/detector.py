"""GCGMDetector: pass-1 mmdet detector (RSPrompterAnchor port on SAM2).

backbone = frozen SAM2 encoder (num_maskmem=0 image mode)
neck     = FPNLevelAdapter (3 -> 5 levels)
rpn/roi  = standard mmdet + GeoPromptRoIHead (bbox classes + SAM2 mask prompts)

The SAM2Feat (stride-16 map + high-res levels) is threaded into the roi head
alongside the FPN pyramid, mirroring how RSPrompter threads image_embeddings
(refs/rsprompter/mmdet/rsprompter/models.py:116-170).
"""

from __future__ import annotations

from typing import Tuple

import torch

try:
    from mmdet.models import MaskRCNN
    from mmdet.registry import MODELS
    from mmdet.structures import SampleList
    _MMDET = True
except ImportError:  # pragma: no cover
    _MMDET = False


if _MMDET:

    @MODELS.register_module()
    class GCGMDetector(MaskRCNN):
        """Mask R-CNN whose mask branch is SAM2 prompted by learned points."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

        def extract_feat(self, batch_inputs: torch.Tensor):
            sam2_feat = self.backbone(batch_inputs)      # SAM2Feat
            x = self.neck(sam2_feat.fpn)                 # 5-level pyramid
            return x, sam2_feat

        def loss(self, batch_inputs: torch.Tensor,
                 batch_data_samples: SampleList) -> dict:
            x, sam2_feat = self.extract_feat(batch_inputs)
            losses = dict()
            proposal_cfg = self.train_cfg.get('rpn_proposal',
                                              self.test_cfg.rpn)
            rpn_data_samples = self._reset_cls_labels(batch_data_samples)
            rpn_losses, rpn_results_list = self.rpn_head.loss_and_predict(
                x, rpn_data_samples, proposal_cfg=proposal_cfg)
            for key in list(rpn_losses.keys()):
                if 'loss' in key and 'rpn' not in key:
                    rpn_losses[f'rpn_{key}'] = rpn_losses.pop(key)
            losses.update(rpn_losses)
            roi_losses = self.roi_head.loss(
                x, rpn_results_list, batch_data_samples, sam2_feat=sam2_feat)
            losses.update(roi_losses)
            return losses

        def predict(self, batch_inputs: torch.Tensor,
                    batch_data_samples: SampleList,
                    rescale: bool = True) -> SampleList:
            x, sam2_feat = self.extract_feat(batch_inputs)
            if batch_data_samples[0].get('proposals', None) is None:
                rpn_results_list = self.rpn_head.predict(
                    x, batch_data_samples, rescale=False)
            else:
                rpn_results_list = [
                    ds.proposals for ds in batch_data_samples
                ]
            results_list = self.roi_head.predict(
                x, rpn_results_list, batch_data_samples, rescale=rescale,
                sam2_feat=sam2_feat)
            batch_data_samples = self.add_pred_to_datasample(
                batch_data_samples, results_list)
            return batch_data_samples

        @staticmethod
        def _reset_cls_labels(batch_data_samples):
            """RPN is class-agnostic: set gt labels to 0 (RSPrompter port)."""
            import copy

            rpn_data_samples = copy.deepcopy(batch_data_samples)
            for data_sample in rpn_data_samples:
                data_sample.gt_instances.labels = \
                    torch.zeros_like(data_sample.gt_instances.labels)
            return rpn_data_samples
