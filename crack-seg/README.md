# Crack segmentation data

This directory includes the original images, YOLO polygon labels and existing COCO annotations used for this project's crack segmentation experiments.

| Split | Images | Notes |
| --- | ---: | --- |
| train | 3719 | 3717 JPEGs plus two locally added annotated PNGs |
| val | 200 | Used for model selection |
| test | 112 | Reserved for final evaluation |

The base dataset is documented at <https://docs.ultralytics.com/datasets/segment/crack-seg/>; preserve its attribution and applicable license terms. The two additional training PNGs and their YOLO labels were supplied locally. The existing COCO training JSON covers only the 3717 JPEGs; `train_crack.py` uses the YOLO labels to include all 3719 training images.

By default, `train_crack.py` converts each YOLO label row into a separate COCO instance with its own polygon, bbox and area, in the ignored directory `crack-seg-coco/`. Training uses Mask R-CNN and reports Box/Mask mAP. Instances are not merged. Original labels and images are not modified; cached label indexes are omitted from version control.

The optional `--task semantic` mode generates binary masks in `crack-seg-mmseg/`, with background=0 and crack=1. This legacy mode merges all foreground instances and reports IoU/Dice instead of instance AP.
