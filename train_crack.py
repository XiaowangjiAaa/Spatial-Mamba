"""Prepare YOLO polygon masks and fine-tune Spatial-Mamba-Tiny with MMSeg."""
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
    parser.add_argument('--data', type=Path, default=ROOT / 'crack-seg')
    parser.add_argument('--weights', type=Path, default=ROOT / 'pretrained/spatial_mamba_tiny.pth')
    parser.add_argument('--download-pretrained', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--smoke-test', action='store_true', help='Two training iterations and two validation images')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--test', type=Path, help='Evaluate a trained checkpoint on the held-out test split')
    parser.add_argument('--work-dir', type=Path)
    args = parser.parse_args()
    if args.resume and (args.smoke_test or args.test):
        parser.error('--resume cannot be combined with --smoke-test or --test')
    os.chdir(ROOT)
    destination = ROOT / 'crack-seg-mmseg'
    prepare(args.data.resolve(), destination)
    if args.prepare_only:
        return
    normalized = None
    if not args.test and not args.resume:
        weights, normalized = pretrained(args.weights.resolve(), args.download_pretrained)
        os.environ['CRACK_PRETRAINED'] = str(weights)
    else:
        os.environ.pop('CRACK_PRETRAINED', None)
    os.environ['CRACK_DATA_ROOT'] = str(destination)
    from mmengine.config import Config
    from mmengine.runner import Runner
    cfg = Config.fromfile(ROOT / 'segmentation/configs/crack/spatial_mamba_tiny_crack.py')
    cfg.work_dir = str((args.work_dir or ROOT / 'work_dirs' / ('crack_tiny_smoke' if args.smoke_test else 'crack_tiny')).resolve())
    cfg.resume = args.resume
    if args.smoke_test:
        cfg.train_cfg.max_iters = 2
        cfg.train_cfg.val_interval = 2
        cfg.optim_wrapper.accumulative_counts = 1
        cfg.default_hooks.logger.interval = 1
        cfg.default_hooks.checkpoint.interval = 2
        cfg.val_dataloader.dataset.indices = [0, 1]
    if args.test:
        cfg.load_from = str(args.test.resolve())
        if not args.test.is_file():
            raise FileNotFoundError(args.test)
    if args.resume and not (Path(cfg.work_dir) / 'last_checkpoint').is_file():
        raise FileNotFoundError(f'No training checkpoint to resume in {cfg.work_dir}')
    runner = Runner.from_cfg(cfg)
    if normalized is not None:
        import torch
        for name, value in runner.model.backbone.state_dict().items():
            if name in normalized:
                torch.testing.assert_close(value.cpu(), normalized[name], rtol=0, atol=0)
        print('Actual model backbone matches pretrained weights exactly.', flush=True)
    if args.test:
        runner.test()
    else:
        before = runner.model.decode_head.conv_seg.weight.detach().clone() if args.smoke_test else None
        runner.train()
        if args.smoke_test:
            import torch
            assert runner.optim_wrapper.optimizer.state, 'AMP skipped every optimizer step'
            assert not torch.equal(before, runner.model.decode_head.conv_seg.weight), 'Head weights did not update'
            print('SMOKE TEST PASSED: pretrained backbone, finite optimizer updates and validation.', flush=True)


if __name__ == '__main__':
    main()
