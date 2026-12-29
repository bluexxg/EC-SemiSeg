# SemiEarth-CEER

基于 SemiEarth-master 的 Potsdam 1% CEE-R 实验代码。
![semiearth](docs/semiearth.png)

## Potsdam 1% paired experiment

从仓库根目录运行。将 Potsdam 数据放到 `datasets/Potsdam`，将 DINOv2-Small 权重放到 `pretrained/dinov2_small.pth`。这两个目录可以链接到已有文件。

```bash
bash scripts/train_pot_ceer_1_100.sh 4 29501 e0
bash scripts/train_pot_ceer_1_100.sh 4 29502 e1
```

E0 和 E1 共用 [Potsdam 配置](configs/potsdam_ceer.yaml)，包括 32 张有标注图、DINOv2-Small + DPT、50 个 epoch、seed 0 和训练 AMP。两组均关闭原 Qwen/SAM 预处理。该预处理在原 Potsdam 配置中只改动置信度低于 0.70 的像素，改动后仍达不到 0.95 的基线监督门槛。日志与检查点分别写到 `exp/potsdam/ceer_pair/e0` 和 `exp/potsdam/ceer_pair/e1`。同一路径的已有检查点会被用于续训。

E1 从第 6 个 epoch 开始作用于有效四邻域语义边缘的 3×3 扩张带。模块在 11×11 窗口内以高置信度内部像素估计边界两侧的 Lab 外观，沿两侧锚点的连线方向匹配平滑图像的梯度峰。匹配允许 1 像素对齐误差，最大搜索距离为 3 像素。对于可支持的像素，E1 按证据调整无监督损失。

| 证据 | 调整 |
| --- | --- |
| 置信度 ≥ 0.95，仅外观支持另一侧 | 保留原标签，权重 0.25 |
| 置信度 ≥ 0.95，几何支持边界移位，外观无法确认替代类别 | 权重 0 |
| 置信度 ≥ 0.70，位于移位带内，几何与外观都支持替代类别 | 混合原类别 0.3 和新类别 0.7，权重 0.5 |
| 置信度在 [0.70, 0.95)，外观与对齐边界均支持原类别 | 恢复原标签，权重 0.5 |
| 多类交汇、两侧锚点不足、有效窗口不完整或其余像素 | 沿用基线决策 |

所有目标在 CutMix 之前生成，标签、替代类别、权重和有效掩码与强增强图像同步混合。无监督损失按混合后的有效像素数归一化。

首要指标为学生模型最后 10 个 epoch 的验证 mIoU 均值。另记录 mIoU-5、逐类 IoU、2 像素内边界带计算的逐类 Boundary IoU 和训练吞吐量。E1 额外记录过滤、降权、纠正、恢复和权重比例。需要正式测试集结果时，对 E0/E1 各自的 `best.pth` 使用相同命令协议。

```bash
python test.py --config configs/potsdam_ceer.yaml --split test --weights student --checkpoint exp/potsdam/ceer_pair/e0/best.pth
python test.py --config configs/potsdam_ceer.yaml --split test --weights student --checkpoint exp/potsdam/ceer_pair/e1/best.pth
```

### Environment
---
Please run the following script to install the SemiEarth runtime environment.
```
pip install -r requirements.txt
```

### Dataset
---
Download the processed [Datasets](https://pan.baidu.com/s/1DD_RUXiIcwBsJyCtPYkzRA). Code = ``yny6``.
Your file structure will be like:
```
├── [Your Dataset Path]
    ├── JPEGImages
        ├── img_001.jpg
        ├── img_002.jpg
        └── ...
    ├── SegmentationClass
        ├── label_001.png
        ├── label_002.png
        └── ...
```

### Pretrained Backbone
---
Download the pretrained [Checkpoints](https://github.com/facebookresearch/dinov2).
Your file structure will be like:
```
├── pretrained
    └── dinov2_small.pth
    └── ...
```

### Training and validation
---
Please run the following script to train the model and obtain the training metrics.
```
bash scripts/train_love_1_100.sh 4 29501
```
### Testing
---
Please run the following script to test the model and obtain the evaluation metrics.
```
python test.py --config configs/dataset.yaml --checkpoint 'best.pth'
python profile_model.py --config configs/dataset.yaml --checkpoint 'best.pth' --input-size 'size'
```

### Hugging Face
---
Download the processed [Datasets](https://huggingface.co/datasets/fluorites/SemiEarth/tree/main).\
Download the [Checkpoints.pth](https://huggingface.co/fluorites/SemiEarth/tree/main).

### Citation
---
If you find it useful, please consider citing:
```
@ARTICLE{11612938,
  author={Wang, Shanwen and Sun, Xin and Hong, Danfeng and Zhou, Fei},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={Vision-Language Model Purified Semi-Supervised Semantic Segmentation for Remote Sensing Images}, 
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Labeling;Modeling;Training;Remote sensing;Semantic segmentation;Pixel;Visualization;Conferences;Computers;Purification;Remote Sensing;Vision-Language Model;Semi-Supervised Semantic Segmentation},
  doi={10.1109/TGRS.2026.3714367}}
```

### Acknowledgments
---
We sincerely thank the authors of [Qwen-VL](https://github.com/QwenLM/Qwen3-VL) and [UniMatch](https://github.com/LiheYoung/UniMatch) for their excellent open‑source work.
