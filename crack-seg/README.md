# Crack segmentation data

This directory includes the original images, YOLO polygon labels and existing COCO annotations used for this project's crack segmentation experiments.

| Split | Images | Notes |
| --- | ---: | --- |
| train | 3719 | 3717 JPEGs plus two locally added annotated PNGs |
| val | 200 | Used for model selection |
| test | 112 | Reserved for final evaluation |

The base dataset is documented at <https://docs.ultralytics.com/datasets/segment/crack-seg/>; preserve its attribution and applicable license terms. The two additional training PNGs and their YOLO labels were supplied locally. The existing COCO training JSON covers only the 3717 JPEGs; `train_crack.py` uses the YOLO labels to include all 3719 training images.

`train_crack.py` generates binary semantic masks in the separate ignored directory `crack-seg-mmseg/`, with background=0 and crack=1. Multiple crack polygons are combined into one foreground mask. Original labels and images are not modified. Cached label indexes are omitted from version control.
