"""mmdet integration heads (training stack, pass 1).

Ports of RSPrompter's anchor prompter
(refs/rsprompter/mmdet/rsprompter/models.py:1367-1700) with HuggingFace SAM
swapped for SAM2:

  GeoPromptRoIHead  ~ RSPrompterAnchorRoIPromptHead(StandardRoIHead)
      - bbox branch: standard mmdet Shared2FCBBoxHead (classes live here)
      - mask branch: GeoPromptMaskHead (below)
  GeoPromptMaskHead ~ RSPrompterAnchorMaskHead(FCNMaskHead)
      - point_emb port (RoI feats -> 5 point embeddings, sin+cos)
      - calls the frozen SAM2 mask decoder with learned point prompts

Requires mmdet >= 3.x at import time (training box); never imported by the
torch-only tests.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

try:
    from mmdet.models import MaskRCNN, StandardRoIHead, FCNMaskHead
    from mmdet.models.utils import unpack_gt_instances
    from mmdet.registry import MODELS
    from mmdet.structures import SampleList
    from mmdet.structures.bbox import bbox2roi
    from mmdet.models.task_modules import SamplingResult
    from mmdet.utils import ConfigType, InstanceList, OptConfigType
    _MMDET = True
except ImportError:  # pragma: no cover - training box dependency
    _MMDET = False

from gcgm.models.anchor_prompter import SAM2MaskPromptHead


if _MMDET:

    @MODELS.register_module()
    class GeoPromptMaskHead(FCNMaskHead):
        """RoI -> point prompts -> SAM2 decoder. Inherits FCNMaskHead only for
        its loss_and_target / predict_by_feat plumbing (mask target pasting,
        per-RoI mask cropping); its conv stack is unused (num_convs=0)."""

        def __init__(self,
                     sam2_backbone: ConfigType,
                     in_channels: int = 256,
                     roi_feat_size: int = 14,
                     per_pointset_point: int = 5,
                     multimask_output: bool = False,
                     class_agnostic: bool = True,
                     loss_mask: ConfigType = dict(type='CrossEntropyLoss',
                                                  use_mask=True, loss_weight=1.0),
                     *args, **kwargs):
            kwargs.update(dict(num_convs=0, in_channels=in_channels,
                               class_agnostic=class_agnostic,
                               loss_mask=loss_mask))
            super().__init__(*args, **kwargs)
            backbone = MODELS.build(sam2_backbone)
            self.prompt_head = SAM2MaskPromptHead(
                backbone, in_channels=in_channels,
                roi_feat_size=roi_feat_size,
                per_pointset_point=per_pointset_point,
                multimask_output=multimask_output)

        def init_weights(self) -> None:
            # everything heavy is pretrained; nothing to init here
            pass

        def forward(self, mask_feats: torch.Tensor, sam2_feat,
                    roi_img_ids: Optional[torch.Tensor] = None
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
            """mask_feats: [N,256,s,s] RoI features; sam2_feat: SAM2Feat of the
            batch (pix + fpn high-res levels)."""
            pix = sam2_feat.pix
            high_res = None
            if getattr(self.prompt_head.sam2, "use_high_res_features_in_sam",
                       False):
                high_res = list(sam2_feat.fpn[:2])
            masks, ious = self.prompt_head(mask_feats, pix, high_res,
                                           roi_img_ids)
            return masks, ious

        # ------------------------------------------------------------------
        # The SAM decoder predicts masks in the FULL-IMAGE view (its image
        # embedding is the whole tile), not in the RoI frame. The stock
        # FCNMaskHead targets/decode assume RoI-local masks, so -- exactly as
        # RSPrompter does (refs/rsprompter/mmdet/rsprompter/models.py:
        # 1700-1784) -- we override target construction, the mask loss, and
        # per-image mask decoding to operate in the full-image view.
        # ------------------------------------------------------------------
        def get_targets(self, sampling_results, batch_gt_instances,
                        rcnn_train_cfg):
            pos_assigned_gt_inds = [
                res.pos_assigned_gt_inds for res in sampling_results]
            gt_masks = [res.masks for res in batch_gt_instances]
            mask_targets_list = []
            mask_size = rcnn_train_cfg.mask_size
            device = sampling_results[0].pos_priors.device \
                if len(sampling_results) else 'cpu'
            for pos_gt_inds, gt_mask in zip(pos_assigned_gt_inds, gt_masks):
                if len(pos_gt_inds) == 0:
                    mask_targets = torch.zeros(
                        (0,) + tuple(mask_size), device=device,
                        dtype=torch.float32)
                else:
                    mask_targets = gt_mask[pos_gt_inds.cpu()].to_tensor(
                        dtype=torch.float32, device=device)
                mask_targets_list.append(mask_targets)
            return torch.cat(mask_targets_list)

        def loss_and_target(self, mask_preds, sampling_results,
                            batch_gt_instances, rcnn_train_cfg):
            import torch.nn.functional as F

            mask_targets = self.get_targets(
                sampling_results=sampling_results,
                batch_gt_instances=batch_gt_instances,
                rcnn_train_cfg=rcnn_train_cfg)
            pos_labels = torch.cat(
                [res.pos_gt_labels for res in sampling_results])
            # mask_preds are full-image-view; align with GT target size
            mask_preds = F.interpolate(
                mask_preds, size=mask_targets.shape[-2:], mode='bilinear',
                align_corners=False)
            loss = dict()
            if mask_preds.size(0) == 0:
                loss_mask = mask_preds.sum()
            elif self.class_agnostic:
                loss_mask = self.loss_mask(mask_preds, mask_targets,
                                           torch.zeros_like(pos_labels))
            else:
                loss_mask = self.loss_mask(mask_preds, mask_targets,
                                           pos_labels)
            loss['loss_mask'] = loss_mask
            return dict(loss_mask=loss, mask_targets=mask_targets)

        def _predict_by_feat_single(self, mask_preds, bboxes, labels,
                                    img_meta, rcnn_test_cfg, rescale=False,
                                    activate_map=False):
            import numpy as np
            import torch.nn.functional as F

            scale_factor = bboxes.new_tensor(
                img_meta['scale_factor']).repeat((1, 2))
            img_h, img_w = img_meta['ori_shape'][:2]
            if not activate_map:
                mask_preds = mask_preds.sigmoid()
            else:
                mask_preds = bboxes.new_tensor(mask_preds)

            if rescale:
                bboxes /= scale_factor
            else:
                w_scale, h_scale = scale_factor[0, 0], scale_factor[0, 1]
                img_h = np.round(img_h * h_scale.item()).astype(np.int32)
                img_w = np.round(img_w * w_scale.item()).astype(np.int32)
            threshold = rcnn_test_cfg.mask_thr_binary
            # full-image-view logits -> network input frame -> original frame
            im_mask = F.interpolate(
                mask_preds, size=img_meta['batch_input_shape'],
                mode='bilinear', align_corners=False).squeeze(1)
            scale_factor_w, scale_factor_h = img_meta['scale_factor']
            ori_rescaled_size = (img_h * scale_factor_h, img_w * scale_factor_w)
            im_mask = im_mask[:, :int(ori_rescaled_size[0]),
                              :int(ori_rescaled_size[1])]
            h, w = img_meta['ori_shape']
            im_mask = F.interpolate(im_mask.unsqueeze(1), size=(h, w),
                                    mode='bilinear', align_corners=False
                                    ).squeeze(1)
            if threshold >= 0:
                im_mask = im_mask >= threshold
            else:
                im_mask = (im_mask * 255).to(dtype=torch.uint8)
            return im_mask

    @MODELS.register_module()
    class GeoPromptRoIHead(StandardRoIHead):
        """StandardRoIHead with the mask branch replaced by the SAM2 prompt
        head; threads `sam2_feat` through loss/predict (port of
        RSPrompterAnchorRoIPromptHead)."""

        def _mask_forward(self, x, rois=None, pos_inds=None, bbox_feats=None,
                          sam2_feat=None):
            assert ((rois is not None) ^
                    (pos_inds is not None and bbox_feats is not None))
            if rois is not None:
                mask_feats = self.mask_roi_extractor(
                    x[:self.mask_roi_extractor.num_inputs], rois)
                roi_img_ids = rois[:, 0].long()
            else:
                mask_feats = bbox_feats[pos_inds]
                roi_img_ids = None
            mask_preds, ious = self.mask_head(
                mask_feats, sam2_feat, roi_img_ids=roi_img_ids)
            return dict(mask_preds=mask_preds, ious=ious)

        def mask_loss(self, x: Tuple[torch.Tensor],
                      sampling_results: List[SamplingResult],
                      bbox_feats: torch.Tensor,
                      batch_gt_instances: InstanceList,
                      sam2_feat=None) -> dict:
            pos_rois = bbox2roi([res.pos_priors for res in sampling_results])
            if pos_rois.shape[0] == 0:
                return dict(loss_mask={
                    'loss_mask': 0 * x[0].sum()})
            mask_results = self._mask_forward(x, pos_rois, sam2_feat=sam2_feat)
            mask_loss_and_target = self.mask_head.loss_and_target(
                mask_preds=mask_results['mask_preds'],
                sampling_results=sampling_results,
                batch_gt_instances=batch_gt_instances,
                rcnn_train_cfg=self.train_cfg)
            mask_results.update(loss_mask=mask_loss_and_target['loss_mask'])
            return mask_results

        def loss(self, x, rpn_results_list, batch_data_samples, sam2_feat=None):
            assert len(rpn_results_list) == len(batch_data_samples)
            outputs = unpack_gt_instances(batch_data_samples)
            batch_gt_instances, batch_gt_instances_ignore, _ = outputs
            # assign gts and sample proposals
            num_imgs = len(batch_data_samples)
            sampling_results = []
            for i in range(num_imgs):
                rpn_results = rpn_results_list[i]
                rpn_results.priors = rpn_results.pop('bboxes')
                assign_result = self.bbox_assigner.assign(
                    rpn_results, batch_gt_instances[i],
                    batch_gt_instances_ignore[i])
                sampling_result = self.bbox_sampler.sample(
                    assign_result, rpn_results, batch_gt_instances[i],
                    feats=[lvl_feat[i][None] for lvl_feat in x])
                sampling_results.append(sampling_result)

            losses = dict()
            bbox_results = self.bbox_loss(x, sampling_results)
            losses.update(bbox_results['loss_bbox'])
            mask_results = self.mask_loss(
                x, sampling_results, bbox_results['bbox_feats'],
                batch_gt_instances, sam2_feat=sam2_feat)
            losses.update(mask_results['loss_mask'])
            return losses

        def predict(self, x, rpn_results_list, batch_data_samples,
                    rescale=False, sam2_feat=None):
            from mmdet.models.utils import empty_instances
            batch_img_metas = [ds.metainfo for ds in batch_data_samples]
            bbox_rescale = rescale if not self.with_mask else False
            results_list = self.predict_bbox(
                x, batch_img_metas, rpn_results_list,
                rcnn_test_cfg=self.test_cfg, rescale=bbox_rescale)
            if self.with_mask:
                bboxes = [res.bboxes for res in results_list]
                mask_rois = bbox2roi(bboxes)
                if mask_rois.shape[0] == 0:
                    results_list = empty_instances(
                        batch_img_metas, mask_rois.device, task_type='mask',
                        instance_results=results_list,
                        mask_thr_binary=self.test_cfg.mask_thr_binary)
                else:
                    mask_results = self._mask_forward(
                        x, mask_rois, sam2_feat=sam2_feat)
                    mask_preds = mask_results['mask_preds']
                    num_per_img = [len(res) for res in results_list]
                    mask_preds = mask_preds.split(num_per_img, 0)
                    results_list = self.mask_head.predict_by_feat(
                        mask_preds=mask_preds, results_list=results_list,
                        batch_img_metas=batch_img_metas,
                        rcnn_test_cfg=self.test_cfg, rescale=rescale)
            return results_list
