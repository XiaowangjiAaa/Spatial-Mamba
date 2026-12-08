import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
from detection.crack_data import prepare_instances


class InstanceConversionTests(unittest.TestCase):
    def test_two_polygons_stay_two_instances_with_boxes_and_masks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / 'source', root / 'coco'
            for split in ('train', 'val', 'test'):
                images = source / 'images' / split
                labels = source / 'labels' / split
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                Image.new('RGB', (20, 20)).save(images / 'example.png')
                (labels / 'example.txt').write_text(
                    '0 .1 .1 .4 .1 .4 .4 .1 .4\n'
                    '0 .6 .6 .9 .6 .9 .9 .6 .9\n')
            prepare_instances(source, output)
            for split in ('train', 'val', 'test'):
                data = json.loads((output / f'instances_{split}.json').read_text())
                self.assertEqual(len(data['images']), 1)
                self.assertEqual(data['images'][0]['file_name'], f'{split}/example.png')
                self.assertEqual(len(data['annotations']), 2)
                self.assertEqual(data['annotations'][0]['bbox'], [2., 2., 6., 6.])
                self.assertEqual(data['annotations'][1]['bbox'], [12., 12., 6., 6.])
                self.assertEqual(data['annotations'][0]['area'], 36.)
                self.assertEqual([a['id'] for a in data['annotations']], [1, 2])
                self.assertTrue(all(a['category_id'] == 1 and a['segmentation'] for a in data['annotations']))


if __name__ == '__main__':
    unittest.main()
