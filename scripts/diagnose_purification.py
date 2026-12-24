"""Evaluate the existing VLM-PP on labeled images withheld from training."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

from dataset.semi import SemiDataset
from model.semseg.dpt import DPT, DPT_CONFIGS
from model.semseg.vlm_pp import QwenVLPurifiedSemi
from util.classes import CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--diagnostic-list', required=True)
    parser.add_argument('--exclude-list', action='append', required=True,
                        help='Repeat for labeled, unlabeled and final evaluation lists')
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    diagnostic = SemiDataset(cfg['dataset'], cfg['data_root'], 'val', id_path=args.diagnostic_list)
    image_ids = [line.split()[0] for line in diagnostic.ids]
    excluded = {line.split()[0] for path in args.exclude_list
                for line in Path(path).read_text().splitlines() if line.strip()}
    if not image_ids or len(set(image_ids)) != len(image_ids) or excluded.intersection(image_ids):
        parser.error('Diagnostic images must be nonempty, unique, and withheld from all excluded splits')

    model = DPT(nclass=cfg['nclass'], **DPT_CONFIGS[cfg['backbone'].split('_')[-1]]).cuda().eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict({key.removeprefix('module.'): value for key, value in checkpoint['model_ema'].items()})
    purifier = QwenVLPurifiedSemi({**cfg, 'ablation': 'diagnostic'}, model, model, CLASSES[cfg['dataset']])
    threshold = cfg['conf_thresh']
    valid_count = changed = corrected = spoiled = crossed = changed_accepted = reused = misaligned = 0
    accepted = [0, 0]
    correct = [0, 0]
    with torch.inference_mode():
        for image, mask, _ in DataLoader(diagnostic, batch_size=1, num_workers=1):
            mask = mask.cuda()
            height, width = image.shape[-2:]
            size = (max(14, round(height / 14) * 14), max(14, round(width / 14) * 14))
            image = F.interpolate(image.cuda(), size, mode='bilinear', align_corners=True)
            confidence, labels = model(image).softmax(dim=1).max(dim=1)
            result = purifier.get_qwen_purify(image, labels, confidence)
            after_conf, after_labels = result if isinstance(result, tuple) else (result, labels)

            def resize_nearest(values):
                return F.interpolate(values[:, None].float(), (height, width), mode='nearest')[:, 0]

            valid = (mask < cfg['nclass']) & (mask >= (cfg['dataset'] == 'loveda'))
            before_ok, after_ok = resize_nearest(labels) == mask, resize_nearest(after_labels) == mask
            before_sel = valid & (resize_nearest(confidence) >= threshold)
            after_sel = valid & (resize_nearest(after_conf) >= threshold)
            relabeled = valid & (resize_nearest(labels) != resize_nearest(after_labels))
            valid_count += valid.sum().item()
            changed += relabeled.sum().item()
            corrected += (valid & ~before_ok & after_ok).sum().item()
            spoiled += (valid & before_ok & ~after_ok).sum().item()
            crossed += (~before_sel & after_sel).sum().item()
            changed_accepted += (relabeled & after_sel).sum().item()
            for index, (selected, accurate) in enumerate(((before_sel, before_ok), (after_sel, after_ok))):
                accepted[index] += selected.sum().item()
                correct[index] += (selected & accurate).sum().item()
            batch_reused, batch_misaligned = purifier.cache_audit.tolist()
            reused += batch_reused
            misaligned += batch_misaligned

    print(json.dumps({
        'valid': valid_count, 'changed': changed, 'corrected': corrected, 'spoiled': spoiled,
        'crossed': crossed, 'changed_accepted': changed_accepted,
        'reused_cache_images': reused, 'misaligned_cache_images': misaligned,
        'before': {'accepted': accepted[0], 'coverage': accepted[0] / max(valid_count, 1),
                   'accuracy': correct[0] / accepted[0] if accepted[0] else None},
        'after': {'accepted': accepted[1], 'coverage': accepted[1] / max(valid_count, 1),
                  'accuracy': correct[1] / accepted[1] if accepted[1] else None},
    }, indent=2))


if __name__ == '__main__':
    main()
