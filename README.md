# SemiEarth-master2

This branch archives the Potsdam 5% experiment that replaces the online Qwen and SAM pseudo-label purification in [SemiEarth](https://github.com/wangshanwen001/SemiEarth) with offline SAM region maps and labeled DINOv2 class prototypes. It keeps the DINOv2-Small and DPT student, EMA teacher, original augmentations, and the original evaluation code.

## Reproduce the Potsdam 5% experiment

Use a CUDA-enabled Python environment with the dependencies in `requirements.txt`. Place the processed Potsdam data under `datasets/Potsdam` and the DINOv2-Small and SAM ViT-B checkpoints at `pretrained/dinov2_small.pth` and `pretrained/sam_vit_b_01ec64.pth`.

```bash
python scripts/precompute_sam_regions.py \
    --data-root datasets/Potsdam \
    --split splits/potsdam/5_100/unlabeled.txt \
    --output exp/potsdam/5_100/sam_regions \
    --checkpoint pretrained/sam_vit_b_01ec64.pth
bash scripts/train_pot_5_100.sh 1 29621
```

The 50-epoch experiment uses 164 labeled and 3,119 unlabeled tiles. To compare with the paper's five-class metric, average the logged IoUs for class IDs 0 through 4. The training script's original six-class mIoU also includes class ID 5, the background or clutter class.

Data, weights, generated masks, TensorBoard files, and training results are kept outside version control.
