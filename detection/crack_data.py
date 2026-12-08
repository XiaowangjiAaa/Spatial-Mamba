"""Convert each YOLO polygon row into a separate COCO instance."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


def prepare_instances(source, destination):
    source, destination = Path(source), Path(destination)
    fingerprint = hashlib.sha256(b'yolo-to-coco-instances-v1')
    inventories = {}
    for split in ('train', 'val', 'test'):
        files = sorted(p for p in (source / 'images' / split).iterdir()
                       if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        if not files:
            raise ValueError(f'Empty split: {split}')
        inventories[split] = files
        for image in files:
            for path in (image, source / 'labels' / split / (image.stem + '.txt')):
                stat = path.stat()
                fingerprint.update(f'{path}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / 'summary.json'
    digest = fingerprint.hexdigest()
    if marker.is_file() and json.loads(marker.read_text()).get('fingerprint') == digest:
        print('Instance annotations are current:', marker, flush=True)
        return
    summary = dict(fingerprint=digest, splits={})
    for split, files in inventories.items():
        coco = dict(info=dict(description='Crack instances from YOLO polygon rows'),
                    images=[], annotations=[], categories=[dict(id=1, name='crack')])
        for image_id, image in enumerate(files, 1):
            with Image.open(image) as im:
                width, height = im.size
            coco['images'].append(dict(id=image_id, file_name=f'{split}/{image.name}', width=width, height=height))
            label = source / 'labels' / split / (image.stem + '.txt')
            for number, line in enumerate(label.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                values = np.asarray([float(v) for v in line.split()])
                if not np.isfinite(values).all() or values[0] != 0 or len(values) < 7 or len(values) % 2 != 1:
                    raise ValueError(f'Invalid instance polygon: {label}:{number}')
                xy = values[1:].reshape(-1, 2)
                if (xy < -1e-6).any() or (xy > 1.000001).any():
                    raise ValueError(f'Coordinates out of range: {label}:{number}')
                xy = np.clip(xy, 0, 1) * [width, height]
                polygon = xy.reshape(-1).tolist()
                rles = mask_utils.frPyObjects([polygon], height, width)
                area = float(mask_utils.area(rles).sum())
                left, top = xy.min(axis=0)
                right, bottom = xy.max(axis=0)
                if area <= 0 or right <= left or bottom <= top:
                    raise ValueError(f'Empty instance polygon: {label}:{number}')
                coco['annotations'].append(dict(
                    id=len(coco['annotations']) + 1, image_id=image_id, category_id=1,
                    segmentation=[polygon], bbox=[float(left), float(top), float(right-left), float(bottom-top)],
                    area=area, iscrowd=0))
        output = destination / f'instances_{split}.json'
        temporary = output.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(coco))
        temporary.replace(output)
        summary['splits'][split] = dict(images=len(files), instances=len(coco['annotations']))
        print(split, summary['splits'][split], flush=True)
    marker.write_text(json.dumps(summary, indent=2))
