## Linux 一键配置与裂缝实例分割训练

本仓库保留原始 Spatial-Mamba 项目，并加入 Linux/WSL2 环境安装、裂缝数据转换和预训练微调入口。

支持 Ubuntu 22.04 / 24.04 x86_64。已在 Ubuntu 22.04 WSL2 + RTX 4060 Laptop 8GB 上验证；原生 Linux 和 Ubuntu 24.04 尚未实机验证。先确保 NVIDIA 驱动正常，`nvidia-smi` 能识别 GPU。此基线使用 CUDA 11.8，支持计算能力 7.x–9.x 的 GPU；RTX 50 系列等更新架构需要另配工具链。

```bash
git clone https://github.com/XiaowangjiAaa/Spatial-Mamba.git
cd Spatial-Mamba
bash setup_linux.sh
source ~/.local/share/spatial-mamba/activate.sh
python train_crack.py --download-pretrained --smoke-test
python train_crack.py
```

`bash setup_linux.sh` 默认安装分割/检测所需 OpenMMLab 依赖，包括 Python 3.10、PyTorch 2.0.1+cu118、CUDA Toolkit 11.8、GCC 11、两个本地 CUDA 扩展及预训练权重下载工具。首次安装需要网络和数 GB 空间；普通用户会被提示输入 sudo 密码，Ubuntu GPU 容器也可用 root 执行。驱动需要提前就绪，脚本只安装用户环境中的 CUDA Toolkit。

```bash
bash setup_linux.sh --base    # 仅安装基础模型环境
bash setup_linux.sh --check   # 检查已有环境，不重新安装
python train_crack.py          # 有断点则自动继续；没有则从预训练权重开始
python train_crack.py --resume # 要求从当前目录的最新完整断点继续
python train_crack.py --resume work_dirs/crack_instance_tiny_coco/iter_1200.pth # 指定新方案断点
python train_crack.py --test work_dirs/crack_instance_tiny_coco/best_coco_segm_mAP_iter_1000.pth # 替换为实际权重路径
```

原始 `crack-seg` 数据随仓库提供：训练 3719 张、验证 200 张、测试 112 张。默认任务是实例分割：YOLO 标签每一行保留为独立实例，转换为包含独立 polygon、bbox、area 的 COCO 标注，结果保存在 `crack-seg-coco/`。不把不同实例合并为语义掩码，原始图片和标注保持不变；新增的两张训练 PNG 也会纳入。

默认加载作者发布的完整 **COCO Spatial-Mamba-Tiny + Mask R-CNN 1x 权重**（官方报告 COCO Box AP 47.6 / Mask AP 42.9）。迁移包括骨干、FPN、RPN、RoI 框特征层和掩码特征层；只重新初始化 `fc_cls`、`fc_reg`、`conv_logits` 三个类别输出层的权重与偏置，共 6 个张量。保持官方 Mask R-CNN 结构、28×28 掩码和原有损失，不增加 Dice 或更改掩码阈值。

微调在模型默认初始化完成后执行，防止初始化覆盖 COCO 参数；逐项验证全部共享张量的名称、形状和实际加载值，缺失任一共享层即报错。日志显示 `COCO TRANSFER VERIFIED`，详细报告保存在训练目录的 `coco-transfer-report.json`。作者权重中的 COCO 优化器、迭代进度和学习率不会用于新裂缝任务，新任务从第 0 步建立自己的优化器。

笔记本配置为单个前景类别 crack，恢复官方 `Resize(scale=(1333, 800), keep_ratio=True)`（416×416 的方图缩放为 800×800），batch size 1、梯度累积 4 次、AMP、梯度检查点、20000 次迭代，每 1000 次验证、每 100 次迭代保存完整断点。模型结构、输入尺度和损失沿用官方方案；裂缝数据、单卡批量和微调计划仍与 COCO 实验不同，不把本实验称作 COCO 论文分数复现。验证输出 Box/Mask mAP@[0.50:0.95]、mAP50、mAP75，日志键分别以 `coco/bbox_` 和 `coco/segm_` 开头。`--smoke-test` 运行两次迭代和两张验证图，并检查掩码输出层是否实际更新参数；每次默认试训使用独立的带时间戳目录。

```bash
python train_crack.py --download-pretrained # 首次下载官方完整 COCO 权重并启动正式微调
python train_crack.py                       # 使用新目录的断点自动续训
python train_crack.py --pretrain imagenet --work-dir work_dirs/imagenet_comparison # 保留原 ImageNet 骨干对照
```

COCO 权重保存在 `pretrained/spatial_mamba_tiny_coco_1x.pth`。也可通过 `--weights /path/to/official-coco.pth` 指定已下载的完整模型。新方案使用 `work_dirs/crack_instance_tiny_coco/`，旧 ImageNet 方案仍在 `work_dirs/crack_instance_tiny/`，不会自动续训旧实验。使用 `--resume` 时始终恢复该断点的模型和优化器，不会再执行 COCO 初始化。

笔记本暂停与恢复：按一次 **Ctrl+C**，程序会完成当前梯度累积周期、保存断点，显示 `PAUSED SAFELY` 后退出；也支持 Linux `SIGTERM`。下次激活环境并运行同一条命令即可自动继续。恢复包含模型、AdamW 优化器、学习率调度器、AMP 缩放及迭代进度；随机增强/数据加载的顺序不保证与从不中断的运行逐位一致。验证过程中暂停会等待当前验证阶段结束。

断点先写临时文件、同步完成后再替换目标文件，最近 3 个常规断点与最佳验证模型会保留。若最新断点不可读取，会回退到前一个完整断点；移动项目后也能从当前训练目录查找断点。同一训练目录只允许一个训练进程。突然断电、强制结束或系统崩溃只能恢复到之前已保存的断点。

```bash
python train_crack.py --save-interval 40 # 更频繁保存，间隔必须是梯度累积次数 4 的倍数
python train_crack.py --fresh --work-dir work_dirs/crack_instance_run2 # 新建一轮训练，保留旧结果
```

自定义 `--work-dir` 的任务恢复时要继续使用相同目录。`--fresh` 不覆盖已有断点；`--resume` 找不到完整断点时会报错。已完成目标迭代次数的任务再次启动会提示已完成。

实例分割配置：[`detection/configs/crack/mask_rcnn_spatial_mamba_tiny_crack.py`](detection/configs/crack/mask_rcnn_spatial_mamba_tiny_crack.py)。新方案正式训练结果在 `work_dirs/crack_instance_tiny_coco/`，分别保存最佳 Box mAP 和 Mask mAP 模型；测试集用于最终评估。

旧的 UPerNet 语义分割入口仍可通过 `python train_crack.py --task semantic` 使用，对应 `work_dirs/crack_tiny/` 和 IoU/Dice 指标。语义分割断点不能直接续训 Mask R-CNN；默认实例任务使用独立目录，并拒绝恢复不匹配任务的断点。两种任务共享预训练骨干和笔记本安全暂停功能。

训练日志、模型权重、环境、缓存和自动生成的 COCO 标注/语义掩码已由 `.gitignore` 排除。下载或训练产生的文件仍保留在本地。

---

<div align="center">

<h1>Spatial-Mamba: Effective Visual State Space Models via Structure-Aware State Fusion</h1>

<div>
    <a href='https://github.com/EdwardChasel' target='_blank'>Chaodong Xiao<sup>1,2,*</sup></a>,
    <a href='https://scholar.google.com/citations?user=LhdBgMAAAAAJ' target='_blank'>Minghan Li<sup>1,3,*</sup></a>,
    <a href='https://scholar.google.com.hk/citations?hl=zh-CN&user=UX26wSMAAAAJ' target='_blank'>Zhengqiang Zhang<sup>1,2</sup></a>,
    <a href='https://gr.xjtu.edu.cn/en/web/dymeng/1' target='_blank'>Deyu Meng<sup>4</sup></a>,
    <a href='https://www4.comp.polyu.edu.hk/~cslzhang/' target='_blank'>Lei Zhang<sup>1,2,† </sup></a>
</div>
<div>
    <sup>1</sup>The Hong Kong Polytechnic University, <sup>2</sup>OPPO Research Institute,<br><sup>3</sup>Harvard Medical School, <sup>4</sup>Xi'an Jiaotong University
</div>
<div>
	(*) equal contribution, (†) corresponding author
</div>

[[📝 arXiv paper]](https://arxiv.org/abs/2410.15091)

---

</div>

#### 🚩Accepted by ICLR2025

## Abstaract

Selective state space models (SSMs), such as Mamba, highly excel at capturing long-range dependencies in 1D sequential data, while their applications to 2D vision tasks still face challenges. Current visual SSMs often convert images into 1D sequences and employ various scanning patterns to incorporate local spatial dependencies. However, these methods are limited in effectively capturing the complex image spatial structures and the increased computational cost caused by the lengthened scanning paths. To address these limitations, we propose Spatial-Mamba, a novel approach that establishes neighborhood connectivity directly in the state space. Instead of relying solely on sequential state transitions, we introduce a structure-aware state fusion equation, which leverages dilated convolutions to capture image spatial structural dependencies, significantly enhancing the flow of visual contextual information. Spatial-Mamba proceeds in three stages: initial state computation in a unidirectional scan, spatial context acquisition through structure-aware state fusion, and final state computation using the observation equation. Our theoretical analysis shows that Spatial-Mamba unifies the original Mamba and linear attention under the same matrix multiplication framework, providing a deeper understanding of our method. Experimental results demonstrate that Spatial-Mamba, even with a single scan, attains or surpasses the state-of-the-art SSM-based models in image classification, detection and segmentation.

## 🎬 Overview

<p align="center">
  <img src="assets/main.png" alt="main" width="80%">
</p>

<p align="center">
  <img src="assets/sasf.png" alt="sasf" width="80%">
</p>

## 🎯 Main Results

* ### Image Classification on ImageNet-1K

<p align="center">
  <img src="assets/classification.png" alt="classification" width="80%">
</p>

* ### Object Detection and Instance Segmentation on COCO

<p align="center">
  <img src="assets/detection.png" alt="detection" width="80%">
</p>

* ### Semantic Segmentation on ADE20K

<p align="center">
  <img src="assets/segmentation.png" alt="segmentation" width="80%">
</p>

## 🛠️ Getting Started

1. Clone repo
   
   ```bash
   git clone https://github.com/EdwardChasel/Spatial-Mamba.git
   cd Spatial-Mamba
   ```
2. Create and activate a new conda environment
   
   ```bash
   conda create -n Spatial-Mamba python=3.10
   conda activate Spatial-Mamba
   ```
3. Install dependent packages
   
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   cd kernels/selective_scan && pip install .
   cd kernels/dwconv2d && python3 setup.py install --user
   ```
4. Dependencies for detection and segmentation (optional)
   
   ```bash
   pip install mmengine==0.10.1 mmcv==2.1.0 opencv-python-headless ftfy regex
   pip install mmdet==3.3.0 mmsegmentation==1.2.2 mmpretrain==1.2.0
   ```

## ✨ Pre-trained Models

<details>
<summary> ImageNet-1k Image Classification </summary>
<br>

<div>

|      name      |   pretrain   | resolution | acc@1 | #param | FLOPs |                                                                             download                                                                              |
| :------------: | :----------: | :--------: | :---: | :----: | :---: | :---------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| Spatial-Mamba-T  | ImageNet-1K  |  224x224   | 83.5  |  27M   |  4.5G   |       [ckpt](https://drive.google.com/file/d/19kXoqGSTuKKs4AHbdUSrdKZTwTWenLIW/view?usp=drive_link) \| [config](classification/configs/spatialmamba/spatialmamba_tiny.yaml)       |
| Spatial-Mamba-S  | ImageNet-1K  |  224x224   | 84.6  |  43M   |  7.1G   |       [ckpt](https://drive.google.com/file/d/1Wb3sYoWLpgmWrmHMYKwdgDwGPZaqM28O/view?usp=drive_link) \| [config](classification/configs/spatialmamba/spatialmamba_small.yaml)       |
| Spatial-Mamba-B  | ImageNet-1K  |  224x224   | 85.3  |  96M   |  15.8G  |       [ckpt](https://drive.google.com/file/d/1k8dHp2QRCOqBSgAi36YkhZp_O8LqOPjM/view?usp=drive_link) \| [config](classification/configs/spatialmamba/spatialmamba_base.yaml)       |

</div>

</details>

<details>
<summary> COCO Object Detection and Instance Segmentation </summary>
<br>
<div>

|    backbone    |   method   | schedule  | mAP (box/mask)  | #param | FLOPs |                                                                                     download                                                                                      |
| :------------: | :--------: | :---: | :-----: | :----: | :---: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| Spatial-Mamba-T  | Mask R-CNN |  1x   |  47.6   /   42.9   |  46M   | 261G  | [ckpt](https://drive.google.com/file/d/1lmA0_pBQbvuMkJD1R5m3oS_2jXaSy3N3/view?usp=drive_link) \| [config](detection/configs/spatialmamba/mask_rcnn_spatialmamba_fpn_coco_tiny.py) |
| Spatial-Mamba-S  | Mask R-CNN |  1x   |  49.2   /   44.0   |  63M   | 315G  | [ckpt](https://drive.google.com/file/d/1pzjz1A6nWA9W2FW2Ymg5JSAMbvxmc2hP/view?usp=drive_link) \| [config](detection/configs/spatialmamba/mask_rcnn_spatialmamba_fpn_coco_small.py) |
| Spatial-Mamba-B  | Mask R-CNN |  1x   |  50.4   /   45.1   |  115M   | 494G  | [ckpt](https://drive.google.com/file/d/1oTyT0q88ernqc1_IyqBWHrVJJPGNRN8r/view?usp=drive_link) \| [config](detection/configs/spatialmamba/mask_rcnn_spatialmamba_fpn_coco_base.py) |
| Spatial-Mamba-T  | Mask R-CNN |  3x   |  49.3   /   43.8   |  46M   | 261G  | [ckpt](https://drive.google.com/file/d/1U86t0wQ0ovgAGmnsuLu9YZgBcOQu6wVm/view?usp=drive_link) \| [config](detection/configs/spatialmamba/mask_rcnn_spatialmamba_fpn_coco_tiny_3x.py) |
| Spatial-Mamba-S  | Mask R-CNN |  3x   |  50.5   /   44.6   |  63M   | 315G  | [ckpt](https://drive.google.com/file/d/19fDAk8cyMplgVRKqU0BC_3l1NxXzHYl_/view?usp=drive_link) \| [config](detection/configs/spatialmamba/mask_rcnn_spatialmamba_fpn_coco_small_3x.py) |

</div>

</details>

<details>
<summary> ADE20K Semantic Segmentation </summary>
<br>
<div>

|    backbone    |   method    | resolution | mIoU (ss/ms) | #param | FLOPs |                                                                                           download                                                                                           |
| :------------: | :---------: | :--------: | :----------: | :----: | :---: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| Spatial-Mamba-T  |   UPerNet   |  512x512   | 48.6 / 49.4  |  57M   | 936G  |  [ckpt](https://drive.google.com/file/d/1ngRweMh6vLjfZ43fb_o_ZyHs6psxb6Ix/view?usp=drive_link) \| [config](segmentation/configs/spatialmamba/upernet_spatialmamba_4xb4-160k_ade20k-512x512_tiny.py)  |
| Spatial-Mamba-S  |   UPerNet   |  512x512   | 50.6 / 51.4  |  73M   | 992G |  [ckpt](https://drive.google.com/file/d/1Ve07Um4dIPCcdg0mdNLjGxJtxKNWB_Sy/view?usp=drive_link) \| [config](segmentation/configs/spatialmamba/upernet_spatialmamba_4xb4-160k_ade20k-512x512_small.py)  |
| Spatial-Mamba-B  |   UPerNet   |  512x512   | 51.8 / 52.6  |  127M   | 1176G |  [ckpt](https://drive.google.com/file/d/1DLSC20TiSfzWrdgLRSdgrhnDn79nruB6/view?usp=drive_link) \| [config](segmentation/configs/spatialmamba/upernet_spatialmamba_4xb4-160k_ade20k-512x512_base.py)  |

</div>
</details>

## 📚 Data Preparation

* ImageNet is an image database organized according to the WordNet hierarchy. Download and extract ImageNet train and val images from http://image-net.org/. Organize the data into the following directory structure:
  
  ```
  imagenet/
  ├── train/
  │   ├── n01440764/  (Example synset ID)
  │   │   ├── image1.JPEG
  │   │   ├── image2.JPEG
  │   │   └── ...
  │   ├── n01443537/  (Another synset ID)
  │   │   └── ...
  │   └── ...
  └── val/
      ├── n01440764/  (Example synset ID)
      │   ├── image1.JPEG
      │   └── ...
      └── ...
  ```
* COCO is a large-scale object detection, segmentation, and captioning dataset. Please visit http://cocodataset.org/ for more information, including for the data, paper, and tutorials. [COCO API](https://github.com/cocodataset/cocoapi) also provides a concise and efficient way to process the data.
* ADE20K is composed of more than 27K images from the SUN and Places databases. Please visit https://ade20k.csail.mit.edu/ for more information and see the [GitHub Repository](https://github.com/CSAILVision/ADE20K) for an overview of how to access and explore ADE20K.

## 🚀 Quick Start

* **Image Classification**
  
  To train Spatial-Mamba models for classification on ImageNet, use the following commands for different configurations:
  
  ```bash
  cd classification 
  python -m torch.distributed.launch --nnodes=1 --node_rank=0 --nproc_per_node=8 --master_addr="127.0.0.1" --master_port=29501 main.py --cfg </path/to/config> --batch-size 128 --data-path </path/of/dataset> --output /tmp
  ```
  
  To evaluate the performance with pre-trained weights:
  
  ```bash
  cd classification 
  python -m torch.distributed.launch --nnodes=1 --node_rank=0 --nproc_per_node=1 --master_addr="127.0.0.1" --master_port=29501 main.py --cfg </path/to/config> --batch-size 128 --data-path </path/of/dataset> --output /tmp --pretrained </path/of/checkpoint>
  ```
* **Detection and Segmentation**
  
  To train with mmdetection or mmsegmentation:
  
  ```bash
  cd detection
  bash ./tools/dist_train.sh </path/to/detection/config> 8
  ```
  
  ```bash
  cd segmentation
  bash ./tools/dist_train.sh </path/to/segmentation/config> 8
  ```
  
  To evaluate with mmdetection or mmsegmentation:
  
  ```bash
  cd detection
  bash ./tools/dist_test.sh </path/to/detection/config> </path/to/detection/checkpoint> 1
  ```
  
  ```bash
  cd segmentation
  bash ./tools/dist_test.sh </path/to/segmentation/config> </path/to/segmentation/checkpoint> 1
  ```
  
  use `--tta` to get the `mIoU(ms)` in segmentation.

## 🖊️ Citation

```BibTeX
@inproceedings{
  xiao2025spatialmamba,
  title={Spatial-Mamba: Effective Visual State Space Models via Structure-Aware State Fusion},
  author={Chaodong Xiao and Minghan Li and Zhengqiang Zhang and Deyu Meng and Lei Zhang},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025}
}
```

## 💌 Acknowledgments

This project is largely based on [Mamba](https://github.com/state-spaces/mamba), [VMamba](https://github.com/MzeroMiko/VMamba), [MLLA](https://github.com/LeapLabTHU/MLLA), [Swin-Transformer](https://github.com/microsoft/Swin-Transformer), [RepLKNet](https://arxiv.org/abs/2203.06717) and [OpenMMLab](https://github.com/open-mmlab). We are truly grateful for their excellent work.

## 🎫 License
This project is released under the [Apache 2.0 license](LICENSE).

