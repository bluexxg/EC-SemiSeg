# SemiEarth 消融实验

按顺序筛选 Potsdam 1% 划分，再在 Potsdam 和 LoveDA 的 1% 划分上以至少三组配对种子复验。启动前进入服务器的 `SemiEarth` 虚拟环境。数据和 DINOv2、Qwen、SAM 权重路径由数据集配置提供。每组使用独立的 `--save-path`。同一组的断点恢复应复用原始命令及输出目录。

```bash
dataset=potsdam
group=b3
seed=0
torchrun --nnodes=1 --nproc-per-node=1 --master-addr=127.0.0.1 --master-port=29500 semiearth.py \
  --config "configs/$dataset.yaml" \
  --ablation-config "configs/ablation/$group.yaml" \
  --labeled-id-path "splits/$dataset/1_100/labeled.txt" \
  --unlabeled-id-path "splits/$dataset/1_100/unlabeled.txt" \
  --seed "$seed" --save-path "exp/$dataset/$group/$seed"
```

B0 为单强视图，B1 为双强视图，B2 再加入互补通道扰动，B3 再加入软概率一致性，B4 从 B0 关闭 VLM-PP。批量为 1 时自动关闭 CutMix。修改每卡批量时，同一配对的所有组沿用相同批量与 CutMix 设置。

输出目录的 `ablation.yaml` 记录配置、种子、代码提交和三份划分的 SHA-256。TensorBoard 的 `primary/` 记录学生和 EMA 的末五轮均值、峰值、末轮值、回落及逐类 IoU，`eval/` 保留仓库指标。Potsdam 的主指标平均 ID 0–4，LoveDA 平均 ID 1–7，LoveDA 的有效真值预测为 0 仍算漏检。类序以原始 LoveDA 编号为准，训练日志中的仓库旧类名保留用于核对。[SemiEarth 评价协议](https://arxiv.org/html/2602.00202v1#S4.SS2) · [LoveDA 类别编号](https://github.com/Junjue-Wang/LoveDA#dataset-and-contest)

对每个种子用候选与对照的学生末五轮 mIoU 相减，汇报差值、样本标准差及正负方向。训练成本使用同硬件、同输入尺寸和同精度下的 `cost/` 指标。学生最佳、EMA 最佳和末轮断点分别写入 `best.pth`、`best_ema.pth` 和 `latest.pth`。

## VLM-PP 核查

`purification/` 记录改标、跨阈值、改标后跨阈值、实际进入硬损失的改标像素和缓存对齐情况。使用 `python -m scripts.diagnose_purification --help` 对独立留出集比较净化前后的覆盖率及入选像素准确率。每次用三条 `--exclude-list` 指定有标注训练、无标注训练和最终评价清单。若观察到缓存错位，保留同一组 B0 配置，在离线诊断的配置副本设置 `qwen_inference_interval: 1` 做配对检查。原始 VLM-PP 将空间分数做类别 softmax，默认检测分数 0.95 并不等于净化后的类别概率。

## 文本原型

在 `SemiEarth` 环境可导入 OpenAI CLIP 时，用本地 ViT-B/16 权重离线生成原型。

```bash
python -m scripts.generate_text_prototypes --dataset loveda \
  --clip-weights "$HOME/.cache/clip/ViT-B-16.pt" --encoder ViT-B/16 \
  --output pretrained/loveda-prototypes.pth
```

T1 使用可学习原型，T2 冻结相同初值的原型，T3 冻结正确类序的 CLIP 原型，T3a 对类序循环移位。T3、T3a、T4 和 T5 需用 `--text-prototypes` 指定原型文件。T4 在文本对照通过后测无标注辅助交叉熵。T5 组合按顺序叠加选中的增强配置和 `configs/ablation/t5.yaml`，并与同种子的 B0、仅增强和 T3 配对。比较 `(组合 − 仅文本) − (仅增强 − B0)` 以估计交互增益。

`python -m scripts.export_visual --help` 导出学生或 EMA 的 DPT 主头权重，检查相同输入的 logits 逐元素相等，并报告参数量、吞吐和延迟。

## 方案三启动条件

在 1% 有标注预算内预先划分训练、校准和诊断，最终评价清单独立保留。用 `python -m scripts.check_head_complementarity --help` 对选中的文本组检查至少三个同配置独立种子。工具在校准集分别拟合两头温度，在诊断集报告逐类共同错误率、分歧像素的两头正确率、仲裁纠正和引入的错误数。只有各个种子按图像配对 bootstrap 得到的 95% 区间下界均大于零时，才进入双向仲裁训练。
