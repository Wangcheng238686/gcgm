# GCGM pass-1 training config (P0): anchor prompter on SAM2.
# Port of refs/rsprompter/configs/rsprompter/_base_/rsprompter_anchor.py with
# HuggingFace SAM ViT-H swapped for SAM2 hiera-b+ (image mode, num_maskmem=0).
#
# Dataset paths are PLACEHOLDERS (data prep out of scope for this milestone):
# point them at your iSAID COCO-format tile annotations.

work_dir = './work_dirs/gcgm/p0-anchor'
default_scope = 'mmdet'
custom_imports = dict(
    imports=['gcgm.models.detector', 'gcgm.models.mmdet_heads',
             'gcgm.models.sam2_backbone', 'gcgm.models.feature_adapter'],
    allow_failed_imports=False)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=20),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=5,
                    save_best=['coco/bbox_mAP', 'coco/segm_mAP'],
                    rule='greater', save_last=True),
    sampler_seed=dict(type='DistSamplerSeedHook'))

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

visualizer = dict(
    type='DetLocalVisualizer', vis_backends=[dict(type='LocalVisBackend')],
    name='visualizer')
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False

crop_size = (1024, 1024)
num_classes = 15  # iSAID
prompt_shape = (100, 5)  # (per-img pointsets, per-pointset points)

# SAM2 checkpoint (download from SAM2 releases; path placeholder)
sam2_cfg_file = 'configs/sam2.1/sam2.1_hiera_b+.yaml'
sam2_ckpt = 'pretrain/sam2.1_hiera_base_plus.pt'

batch_augments = [
    dict(type='BatchFixedSizePad', size=crop_size, img_pad_value=0,
         pad_mask=True, mask_pad_value=0, pad_seg=False)]

data_preprocessor = dict(
    type='DetDataPreprocessor',
    # SAM2's own normalisation (RGB order; bgr_to_rgb flips the dataloader's
    # BGR first, then these stats apply) -- must match what the SAM2 encoder
    # was trained with; the wrapper does NOT re-normalise.
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_mask=True, pad_size_divisor=32, batch_augments=batch_augments)

model = dict(
    type='GCGMDetector',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='SAM2BackboneWrapper',
        config_file=sam2_cfg_file,
        ckpt_path=sam2_ckpt,
        num_maskmem=0,           # P0: pure image mode (no memory)
        trainable=False),        # Hiera frozen (LoRA later, per PEFT config)
    neck=dict(type='FPNLevelAdapter', in_channels=256, out_channels=256),
    rpn_head=dict(
        type='RPNHead',
        in_channels=256, feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator', scales=[4, 8], ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64]),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[.0, .0, .0, .0], target_stds=[1.0, 1.0, 1.0, 1.0]),
        loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', loss_weight=1.0)),
    roi_head=dict(
        type='GeoPromptRoIHead',
        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256, featmap_strides=[4, 8, 16, 32]),
        bbox_head=dict(
            type='Shared2FCBBoxHead',
            in_channels=256, fc_out_channels=1024, roi_feat_size=7,
            num_classes=num_classes,
            bbox_coder=dict(
                type='DeltaXYWHBBoxCoder',
                target_means=[0., 0., 0., 0.],
                target_stds=[0.1, 0.1, 0.2, 0.2]),
            reg_class_agnostic=False,
            loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=False,
                          loss_weight=1.0),
            loss_bbox=dict(type='SmoothL1Loss', loss_weight=1.0)),
        mask_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=14, sampling_ratio=0),
            out_channels=256, featmap_strides=[4, 8, 16, 32]),
        mask_head=dict(
            type='GeoPromptMaskHead',
            sam2_backbone=dict(
                type='SAM2BackboneWrapper',
                config_file=sam2_cfg_file, ckpt_path=sam2_ckpt,
                num_maskmem=0, trainable=False),
            in_channels=256, roi_feat_size=14,
            per_pointset_point=prompt_shape[1],
            multimask_output=False, class_agnostic=True)),
    train_cfg=dict(
        rpn=dict(
            assigner=dict(type='MaxIoUAssigner', pos_iou_thr=0.7,
                          neg_iou_thr=0.3, min_pos_iou=0.3,
                          match_low_quality=True, ignore_iof_thr=-1),
            sampler=dict(type='RandomSampler', num=256, pos_fraction=0.5,
                         neg_pos_ub=-1, add_gt_as_proposals=False),
            allowed_border=-1, pos_weight=-1, debug=False),
        rpn_proposal=dict(nms_pre=2000, max_per_img=1000,
                          nms=dict(type='nms', iou_threshold=0.7),
                          min_bbox_size=0),
        rcnn=dict(
            assigner=dict(type='MaxIoUAssigner', pos_iou_thr=0.5,
                          neg_iou_thr=0.5, min_pos_iou=0.5,
                          match_low_quality=True, ignore_iof_thr=-1),
            sampler=dict(type='RandomSampler', num=256, pos_fraction=0.25,
                         neg_pos_ub=-1, add_gt_as_proposals=True),
            mask_size=(256, 256), pos_weight=-1, debug=False)),
    test_cfg=dict(
        rpn=dict(nms_pre=1000, max_per_img=1000,
                 nms=dict(type='nms', iou_threshold=0.7), min_bbox_size=0),
        rcnn=dict(score_thr=0.05, nms=dict(type='nms', iou_threshold=0.5),
                  max_per_img=100, mask_thr_binary=0.5)))

# ---------------- dataset (PLACEHOLDERS) ----------------
dataset_type = 'CocoDataset'
data_root = 'data/iSAID/'  # <- point at your COCO-format tile annotations
backend_args = None

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args, to_float32=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomResize', scale=crop_size, ratio_range=(0.1, 2.0),
         resize_type='Resize', keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, crop_type='absolute',
         recompute_bbox=True, allow_negative_crop=True),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-5, 1e-5), by_mask=True),
    dict(type='PackDetInputs')]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args, to_float32=True),
    dict(type='Resize', scale=crop_size, keep_ratio=True),
    dict(type='Pad', size=crop_size,
         pad_val=dict(img=(0, 0, 0), masks=0)),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'pad_shape', 'scale_factor'))]

batch_size = 2
num_workers = 8
train_dataloader = dict(
    batch_size=batch_size, num_workers=num_workers, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type, data_root=data_root,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='train/'), pipeline=train_pipeline,
        backend_args=backend_args))
val_dataloader = dict(
    batch_size=1, num_workers=num_workers, persistent_workers=True,
    drop_last=False, sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type, data_root=data_root,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='val/'), test_mode=True,
        pipeline=test_pipeline, backend_args=backend_args))
test_dataloader = val_dataloader

val_evaluator = dict(type='CocoMetric', metric=['bbox', 'segm'],
                     format_only=False, backend_args=backend_args)
test_evaluator = val_evaluator

max_epochs = 100  # RSPrompter used 300; 100 first, extend if underfit
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs,
                 val_interval=3)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

base_lr = 1e-4
optim_wrapper = dict(
    type='OptimWrapper', optimizer=dict(type='AdamW', lr=base_lr,
                                        weight_decay=0.05))
find_unused_parameters = True
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.001, begin=1,
         end=max_epochs, T_max=max_epochs, by_epoch=True)]
auto_scale_lr = dict(enable=False, base_batch_size=batch_size)
