"""Spatial-Mamba-Tiny instance segmentation for a single laptop GPU."""
import os

_base_ = ['../_base_/models/mask-rcnn_r50_fpn.py']
default_scope = 'mmdet'
custom_imports = dict(imports=['segmentation.model'], allow_failed_imports=False)
data_root = os.environ['CRACK_DATA_ROOT']
annotation_root = os.environ['CRACK_COCO_ROOT']
model = dict(
    backbone=dict(
        _delete_=True, type='MM_SpatialMamba', dims=64, depths=(2, 4, 8, 4),
        d_state=1, out_indices=(0, 1, 2, 3), drop_path_rate=0.2,
        use_checkpoint=True, pretrained=os.environ.get('CRACK_PRETRAINED')),
    neck=dict(in_channels=[64, 128, 256, 512]),
    roi_head=dict(bbox_head=dict(num_classes=1), mask_head=dict(num_classes=1)))
metainfo = dict(classes=('crack',), palette=[(255, 0, 0)])
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))]
train_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='CocoDataset', data_root=data_root,
        ann_file=annotation_root + '/instances_train.json', data_prefix=dict(img='images/'),
        metainfo=metainfo, filter_cfg=dict(filter_empty_gt=False), pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset', data_root=data_root,
        ann_file=annotation_root + '/instances_val.json', data_prefix=dict(img='images/'),
        metainfo=metainfo, test_mode=True, pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset', data_root=data_root,
        ann_file=annotation_root + '/instances_test.json', data_prefix=dict(img='images/'),
        metainfo=metainfo, test_mode=True, pipeline=test_pipeline))
val_evaluator = dict(type='CocoMetric', ann_file=annotation_root + '/instances_val.json',
                     metric=['bbox', 'segm'], classwise=True)
test_evaluator = dict(type='CocoMetric', ann_file=annotation_root + '/instances_test.json',
                      metric=['bbox', 'segm'], classwise=True)
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=1000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
optim_wrapper = dict(
    type='AmpOptimWrapper', loss_scale=dict(init_scale=128.0, growth_interval=2000),
    accumulative_counts=4,
    optimizer=dict(type='AdamW', lr=0.0001, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)}),
    clip_grad=dict(max_norm=1.0, norm_type=2))
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='PolyLR', eta_min=0.0, power=0.9, by_epoch=False, begin=500, end=20000)]
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=100, max_keep_ckpts=3,
                    save_best=['coco/bbox_mAP', 'coco/segm_mAP'], rule='greater',
                    save_optimizer=True, save_param_scheduler=True),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'))
env_cfg = dict(cudnn_benchmark=False,
               mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
               dist_cfg=dict(backend='nccl'))
visualizer = dict(type='DetLocalVisualizer', vis_backends=[dict(type='LocalVisBackend')], name='visualizer')
log_processor = dict(by_epoch=False)
log_level = 'INFO'
randomness = dict(seed=42, deterministic=False)
load_from = None
resume = False
launcher = 'none'
