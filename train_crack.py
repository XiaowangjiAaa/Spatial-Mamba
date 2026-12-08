"""Fine-tune Spatial-Mamba-Tiny: instance segmentation by default."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
OFFICIAL_ID = '19kXoqGSTuKKs4AHbdUSrdKZTwTWenLIW'


def prepare(source, destination):
    import cv2
    import numpy as np
    from PIL import Image

    inventories = {}
    fingerprint = hashlib.sha256(b'yolo-polygons-to-semantic-v1')
    for split in ('train', 'val', 'test'):
        files = sorted(p for p in (source / 'images' / split).iterdir()
                       if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        if not files:
            raise ValueError(f'Empty split: {split}')
        if len({p.stem for p in files}) != len(files):
            raise ValueError(f'Duplicate image stems: {split}')
        inventories[split] = files
        for image in files:
            label = source / 'labels' / split / (image.stem + '.txt')
            for p in (image, label):
                stat = p.stat()  # A missing label is an error, not background.
                fingerprint.update(f'{p}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    marker = destination / 'summary.json'
    digest = fingerprint.hexdigest()
    if marker.exists() and json.loads(marker.read_text()).get('fingerprint') == digest:
        print('Prepared dataset is current:', marker, flush=True)
        return
    summary = dict(fingerprint=digest, classes={'0': 'background', '1': 'crack'}, splits={})
    for split, files in inventories.items():
        image_dir = destination / 'images' / split
        mask_dir = destination / 'masks' / split
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        foreground = total = polygons = 0
        for index, image in enumerate(files):
            with Image.open(image) as im:
                width, height = im.size
                mask = np.zeros((height, width), dtype=np.uint8)
                label = source / 'labels' / split / (image.stem + '.txt')
                for line_no, line in enumerate(label.read_text().splitlines(), 1):
                    if not line.strip():
                        continue
                    values = np.array([float(x) for x in line.split()])
                    if not np.isfinite(values).all() or values[0] != 0 or len(values) < 7 or len(values) % 2 != 1:
                        raise ValueError(f'Invalid crack polygon: {label}:{line_no}')
                    xy = values[1:].reshape(-1, 2)
                    if (xy < -1e-6).any() or (xy > 1.000001).any():
                        raise ValueError(f'Coordinates out of range: {label}:{line_no}')
                    points = np.rint(xy * [width, height]).astype(np.int32)
                    points[:, 0] = points[:, 0].clip(0, width - 1)
                    points[:, 1] = points[:, 1].clip(0, height - 1)
                    cv2.fillPoly(mask, [points], 1)
                    polygons += 1
                output_image = image_dir / (image.stem + '.jpg')
                if image.suffix.lower() in ('.jpg', '.jpeg'):
                    shutil.copyfile(image, output_image)
                else:
                    im.convert('RGB').save(output_image, quality=95)
            Image.fromarray(mask).save(mask_dir / (image.stem + '.png'))
            foreground += int(mask.sum())
            total += mask.size
            if (index + 1) % 500 == 0:
                print(f'Preparing {split}: {index + 1}/{len(files)}', flush=True)
        splits_dir = destination / 'splits'
        splits_dir.mkdir(exist_ok=True)
        (splits_dir / f'{split}.txt').write_text(''.join(p.stem + '\n' for p in files))
        summary['splits'][split] = dict(images=len(files), polygons=polygons,
                                       foreground_fraction=foreground / total)
        print(split, summary['splits'][split], flush=True)
    marker.write_text(json.dumps(summary, indent=2))


def pretrained(path, download):
    import torch
    if not path.exists() and download:
        import gdown
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.download')
        if not gdown.download(id=OFFICIAL_ID, output=str(temporary), quiet=False):
            raise RuntimeError('Official weight download failed; supply --weights manually.')
        # Check the payload before giving it the final filename.
        torch.load(temporary, map_location='cpu', weights_only=False)
        temporary.replace(path)
    if not path.exists():
        raise FileNotFoundError(f'{path}\nUse --download-pretrained or --weights /path/to/official-tiny.pth')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    normalized = {}
    for key, tensor in state.items():
        key = key.removeprefix('module.').removeprefix('backbone.')
        if isinstance(tensor, torch.Tensor):
            normalized[key] = tensor
    from classification.models.spatialmamba import SpatialMamba
    expected = SpatialMamba(dims=64, depths=[2, 4, 8, 4], d_state=1).state_dict()
    required = {k: v for k, v in expected.items() if k.startswith(('patch_embed.', 'layers.'))}
    bad = [k for k, v in required.items() if k not in normalized or normalized[k].shape != v.shape]
    if bad:
        raise ValueError(f'Weights do not match the Tiny backbone. Missing/mismatched: {bad[:10]}')
    output = ROOT / 'pretrained' / 'crack_tiny_backbone.pth'
    output.parent.mkdir(exist_ok=True)
    torch.save({'model': {k: normalized[k] for k in required}}, output)
    print(f'Pretrained backbone validated: {len(required)}/{len(required)} tensors', flush=True)
    return output, normalized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('instance', 'semantic'), default='instance',
                        help='instance: Mask R-CNN with Box/Mask mAP (default); semantic: UPerNet with IoU/Dice')
    parser.add_argument('--data', type=Path, default=ROOT / 'crack-seg')
    parser.add_argument('--pretrain', choices=('coco', 'imagenet'),
                        help='Default: full COCO model for instance segmentation, ImageNet backbone for semantic')
    parser.add_argument('--weights', type=Path, help='Override the selected pretrained checkpoint path')
    parser.add_argument('--download-pretrained', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--smoke-test', action='store_true', help='Two training iterations and two validation images')
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument('--resume', nargs='?', const='auto', metavar='CHECKPOINT',
                         help='Require resume, optionally from a specific checkpoint. Default: auto-resume if available.')
    restart.add_argument('--fresh', action='store_true', help='Start a new run; use a new work directory if checkpoints exist')
    parser.add_argument('--save-interval', type=int, default=100, help='Save every N iterations (multiple of 4, default 100)')
    parser.add_argument('--max-iters', type=int, help='Total iteration target, including resumed progress')
    parser.add_argument('--test', type=Path, help='Evaluate a trained checkpoint on the held-out test split')
    parser.add_argument('--work-dir', type=Path)
    args = parser.parse_args()
    args.pretrain = args.pretrain or ('coco' if args.task == 'instance' else 'imagenet')
    if args.task == 'semantic' and args.pretrain == 'coco':
        parser.error('--pretrain coco is for instance segmentation; use imagenet for semantic')
    if args.weights is None:
        filename = 'spatial_mamba_tiny_coco_1x.pth' if args.pretrain == 'coco' else 'spatial_mamba_tiny.pth'
        args.weights = ROOT / 'pretrained' / filename
    if args.test and (args.resume or args.fresh or args.smoke_test):
        parser.error('--test cannot be combined with --resume, --fresh or --smoke-test')
    if args.save_interval <= 0 or (args.max_iters is not None and args.max_iters <= 0):
        parser.error('Iteration counts must be positive')
    os.chdir(ROOT)
    if args.smoke_test and args.work_dir is None:
        from datetime import datetime
        args.work_dir = ROOT / 'work_dirs' / (f'crack_{args.task}_{args.pretrain}_smoke_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    default_run = ('crack_instance_tiny_coco' if args.pretrain == 'coco' else 'crack_instance_tiny') if args.task == 'instance' else 'crack_tiny'
    work_dir = (args.work_dir or ROOT / 'work_dirs' / default_run).resolve()
    from segmentation.laptop_training import training_lock
    with training_lock(work_dir):
        run(args, work_dir)


def run(args, work_dir):
    from segmentation.laptop_training import AtomicRunner, LaptopPauseHook, close_dataloaders, resolve_checkpoint
    destination = ROOT / ('crack-seg-coco' if args.task == 'instance' else 'crack-seg-mmseg')
    if args.task == 'instance':
        from detection.crack_data import prepare_instances
        prepare_instances(args.data.resolve(), destination)
    else:
        prepare(args.data.resolve(), destination)
    if args.prepare_only:
        return
    checkpoint, checkpoint_meta = (None, None) if args.test else resolve_checkpoint(
        work_dir, explicit=args.resume if args.resume not in (None, 'auto') else None)
    if args.fresh and checkpoint:
        raise RuntimeError('This directory already contains checkpoints. Select a new --work-dir for --fresh.')
    if args.resume and checkpoint is None:
        raise FileNotFoundError(f'No full checkpoint found in {work_dir}')
    if checkpoint:
        previous_task = checkpoint_meta.get('laptop_training', {}).get('task')
        if previous_task is None:
            previous_task = 'instance' if 'MaskRCNN' in checkpoint_meta.get('cfg', '') else 'semantic'
        if previous_task != args.task:
            raise ValueError(f'This is a {previous_task} checkpoint; it cannot resume {args.task} training. Use the pretrained backbone for a new run.')
        print(f'Resuming {checkpoint} at iteration {checkpoint_meta["iter"]}', flush=True)
    normalized = None
    coco_weights = None
    if not args.test and checkpoint is None and args.pretrain == 'coco':
        from detection.coco_transfer import download_coco_weights
        coco_weights = download_coco_weights(args.weights.resolve(), args.download_pretrained)
        os.environ.pop('CRACK_PRETRAINED', None)
    elif not args.test and checkpoint is None:
        weights, normalized = pretrained(args.weights.resolve(), args.download_pretrained)
        os.environ['CRACK_PRETRAINED'] = str(weights)
    else:
        os.environ.pop('CRACK_PRETRAINED', None)
    os.environ['CRACK_DATA_ROOT'] = str(args.data.resolve() if args.task == 'instance' else destination)
    os.environ['CRACK_COCO_ROOT'] = str(destination)
    from mmengine.config import Config
    config = ('detection/configs/crack/mask_rcnn_spatial_mamba_tiny_crack.py' if args.task == 'instance'
              else 'segmentation/configs/crack/spatial_mamba_tiny_crack.py')
    cfg = Config.fromfile(ROOT / config)
    cfg.work_dir = str(work_dir)
    cfg.pretraining = dict(mode=args.pretrain, source=str(args.weights.resolve()))
    cfg.resume = checkpoint is not None
    cfg.load_from = str(checkpoint) if checkpoint else None
    cfg.default_hooks.checkpoint.interval = args.save_interval
    if args.smoke_test:
        cfg.train_cfg.max_iters = (checkpoint_meta['iter'] if checkpoint else 0) + 2
        cfg.train_cfg.val_interval = 2
        cfg.optim_wrapper.accumulative_counts = 1
        cfg.default_hooks.logger.interval = 1
        cfg.default_hooks.checkpoint.interval = 2
        cfg.val_dataloader.dataset.indices = [0, 1]
    if args.max_iters is not None:
        cfg.train_cfg.max_iters = args.max_iters
    accumulation = cfg.optim_wrapper.accumulative_counts
    if cfg.default_hooks.checkpoint.interval % accumulation:
        raise ValueError(f'--save-interval must be a multiple of gradient accumulation ({accumulation})')
    settings = dict(task=args.task, batch_size=cfg.train_dataloader.batch_size, accumulation=accumulation)
    prior = checkpoint_meta.get('laptop_training', {}) if checkpoint_meta else {}
    if any(prior.get(key, settings[key]) != settings[key] for key in settings):
        raise ValueError('Keep the same batch size and accumulation when resuming this run.')
    # A resume uses the saved model and optimizer, never reinitializes from
    # another pretraining source. Legacy runs used ImageNet initialization.
    settings['pretraining'] = prior.get('pretraining', 'imagenet') if checkpoint else args.pretrain
    if checkpoint:
        cfg.pretraining = dict(mode=settings['pretraining'], resume_from=str(checkpoint))
    if checkpoint and checkpoint_meta['iter'] >= cfg.train_cfg.max_iters:
        print(f'Training already reached {checkpoint_meta["iter"]} iterations; nothing to resume.', flush=True)
        return
    for loader in (cfg.train_dataloader, cfg.val_dataloader, cfg.test_dataloader):
        loader.worker_init_fn = dict(type='laptop_worker_init', num_workers=loader.num_workers, seed=42)
    if args.test:
        cfg.load_from = str(args.test.resolve())
        if not args.test.is_file():
            raise FileNotFoundError(args.test)
    runner = AtomicRunner.from_cfg(cfg)
    if coco_weights is not None:
        from detection.coco_transfer import CocoTransferHook
        runner.register_hook(CocoTransferHook(coco_weights))
    elif checkpoint_meta and checkpoint_meta.get('coco_pretraining'):
        from detection.coco_transfer import CocoTransferHook
        runner.register_hook(CocoTransferHook(report=checkpoint_meta['coco_pretraining']))
    pause = LaptopPauseHook(settings, verify_updates=args.smoke_test)
    runner.register_hook(pause)
    if normalized is not None:
        import torch
        for name, value in runner.model.backbone.state_dict().items():
            if name in normalized:
                torch.testing.assert_close(value.cpu(), normalized[name], rtol=0, atol=0)
        print('Actual model backbone matches pretrained weights exactly.', flush=True)
    if args.test:
        runner.test()
    else:
        with pause.signals():
            try:
                runner.train()
            finally:
                close_dataloaders(runner)
        if args.smoke_test and not pause.paused:
            import torch
            assert runner.optim_wrapper.optimizer.state, 'AMP skipped every optimizer step'
            assert not torch.equal(pause.before_head, pause.head_weights(runner.model)), 'Head weights did not update'
            print('SMOKE TEST PASSED: pretrained backbone, finite optimizer updates and validation.', flush=True)


if __name__ == '__main__':
    main()
