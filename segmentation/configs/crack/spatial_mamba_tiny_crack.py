"""Single RTX 4060 8GB baseline; launched by train_crack.py from project root."""
import os

default_scope = 'mmseg'
custom_imports = dict(imports=['segmentation.model'], allow_failed_imports=False)
data_root = os.environ['CRACK_DATA_ROOT']
pretrained = os.environ.get('CRACK_PRETRAINED')
crop_size = (416, 416)
norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor', mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375], bgr_to_rgb=True,
        pad_val=0, seg_pad_val=255, size=crop_size),
    backbone=dict(
        type='MM_SpatialMamba', dims=64, depths=(2, 4, 8, 4), d_state=1,
        out_indices=(0, 1, 2, 3), drop_path_rate=0.2,
        use_checkpoint=True, pretrained=pretrained),
    decode_head=dict(
        type='UPerHead', in_channels=[64, 128, 256, 512], in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6), channels=256, dropout_ratio=0.1,
        num_classes=2, norm_cfg=norm_cfg, align_corners=False,
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            dict(type='DiceLoss', loss_weight=1.0)]),
    auxiliary_head=dict(
        type='FCNHead', in_channels=256, in_index=2, channels=128,
        num_convs=1, concat_input=False, dropout_ratio=0.1,
        num_classes=2, norm_cfg=norm_cfg, align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
    train_cfg=dict(), test_cfg=dict(mode='whole'))

metainfo = dict(classes=('background', 'crack'), palette=[[0, 0, 0], [255, 255, 255]])
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='RandomResize', scale=crop_size, ratio_range=(0.75, 1.25), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=1.0),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs')]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=crop_size, keep_ratio=True),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='PackSegInputs')]
train_dataloader = dict(
    batch_size=2, num_workers=2, persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='BaseSegDataset', data_root=data_root,
        data_prefix=dict(img_path='images/train', seg_map_path='masks/train'),
        ann_file='splits/train.txt', img_suffix='.jpg', seg_map_suffix='.png',
        metainfo=metainfo, reduce_zero_label=False, pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='BaseSegDataset', data_root=data_root,
        data_prefix=dict(img_path='images/val', seg_map_path='masks/val'),
        ann_file='splits/val.txt', img_suffix='.jpg', seg_map_suffix='.png',
        metainfo=metainfo, reduce_zero_label=False, test_mode=True,
        pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='BaseSegDataset', data_root=data_root,
        data_prefix=dict(img_path='images/test', seg_map_path='masks/test'),
        ann_file='splits/test.txt', img_suffix='.jpg', seg_map_suffix='.png',
        metainfo=metainfo, reduce_zero_label=False, test_mode=True,
        pipeline=test_pipeline))
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mDice', 'mFscore'])
test_evaluator = val_evaluator
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=1000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
optim_wrapper = dict(
    type='AmpOptimWrapper', loss_scale=dict(init_scale=128.0, growth_interval=2000),
    accumulative_counts=4,
    optimizer=dict(type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)}),
    clip_grad=dict(max_norm=1.0, norm_type=2))
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='PolyLR', eta_min=0.0, power=0.9, by_epoch=False, begin=500, end=20000)]
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=100,
                    max_keep_ckpts=3, save_best='mIoU', rule='greater',
                    save_optimizer=True, save_param_scheduler=True),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))
env_cfg = dict(cudnn_benchmark=False,
               mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
               dist_cfg=dict(backend='nccl'))
visualizer = dict(type='SegLocalVisualizer', vis_backends=[dict(type='LocalVisBackend')], name='visualizer')
log_processor = dict(by_epoch=False)
log_level = 'INFO'
randomness = dict(seed=42, deterministic=False)
load_from = None
resume = False
launcher = 'none'
