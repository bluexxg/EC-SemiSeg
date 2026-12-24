"""Fit held-out temperatures and check the prerequisite for dual-head training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

from dataset.semi import SemiDataset
from model.semseg.dpt import DPT, DPT_CONFIGS
from util.text_prototypes import CLASS_DESCRIPTIONS, semantic_targets, visual_probabilities


def image_ids(path):
    entries = [line.split()[0] for line in Path(path).read_text().splitlines() if line.strip()]
    if len(set(entries)) != len(entries):
        raise ValueError(f'Duplicate image IDs in {path}')
    return set(entries)


def predict(model, loader, dataset, device):
    with torch.inference_mode():
        for image, target, _ in loader:
            height, width = image.shape[-2:]
            size = (max(14, round(height / 14) * 14), max(14, round(width / 14) * 14))
            inputs = F.interpolate(image.to(device), size, mode='bilinear', align_corners=True)
            visual, semantic = model(inputs, aux_samples=len(inputs))
            visual = F.interpolate(visual, (height, width), mode='bilinear', align_corners=True)
            semantic = F.interpolate(semantic, (height, width), mode='bilinear', align_corners=True)
            yield visual, semantic, semantic_targets(target.to(device), dataset)


def temperature(logits, labels):
    log_temp = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], max_iter=50, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temp.clamp(-4, 4).exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temp.detach().clamp(-4, 4).exp())


def calibrate(model, loader, dataset, device):
    visual_samples, semantic_samples, labels = [], [], []
    for visual, semantic, target in predict(model, loader, dataset, device):
        valid = (target != 255)
        if dataset == 'loveda':
            valid &= visual.argmax(1) != 0
            visual = visual[:, 1:]
        stride = max(1, (int(valid.sum()) + 8191) // 8192)
        visual_samples.append(visual.movedim(1, -1)[valid][::stride].cpu())
        semantic_samples.append(semantic.movedim(1, -1)[valid][::stride].cpu())
        labels.append(target[valid][::stride].cpu())
    target = torch.cat(labels)
    if not len(target):
        raise ValueError('No valid calibration pixels')
    return temperature(torch.cat(visual_samples), target), temperature(torch.cat(semantic_samples), target)


def disagreement_counts(visual, semantic, target, dataset, temperatures, threshold):
    visual_probs, valid_visual = visual_probabilities(visual, dataset, temperatures[0])
    semantic_probs = (semantic.float() / temperatures[1]).softmax(dim=1)
    v_conf, v_pred = visual_probs.max(1)
    s_conf, s_pred = semantic_probs.max(1)
    valid = (target != 255) & valid_visual
    v_right, s_right = v_pred == target, s_pred == target
    disagree = valid & (v_pred != s_pred)
    use_semantic = disagree & (s_conf >= threshold) & (s_conf > v_conf)
    indicators = (valid, valid & ~v_right & ~s_right, disagree,
                  disagree & v_right, disagree & s_right,
                  use_semantic & s_right & ~v_right, use_semantic & v_right & ~s_right)
    ids = target[valid]
    return torch.stack([torch.bincount(ids, weights=flag[valid].double(), minlength=semantic.shape[1])
                        for flag in indicators]).to(torch.int64).cpu().numpy()


def summarize(counts, seed):
    by_class = counts.sum(axis=0)
    valid, both_wrong, disagree, visual_right, semantic_right, corrected, spoiled = by_class
    if valid.sum() == 0:
        raise ValueError('No valid diagnostic pixels')
    per_image = counts.sum(axis=2)
    deltas = per_image[:, -2] - per_image[:, -1]
    sizes = per_image[:, 0]
    rng = np.random.default_rng(seed)
    bootstrap = rng.integers(0, len(counts), (2000, len(counts)))
    den = sizes[bootstrap].sum(axis=1)
    gains = deltas[bootstrap].sum(axis=1) / np.maximum(den, 1)
    lcl, ucl = (float(x) for x in np.quantile(gains, (0.025, 0.975)))

    def rates(numerator, denominator):
        return [int(n) / int(d) if d else None for n, d in zip(numerator, denominator)]

    return {
        'valid': valid.tolist(), 'common_error_rate': rates(both_wrong, valid),
        'disagree': disagree.tolist(), 'visual_accuracy_on_disagreement': rates(visual_right, disagree),
        'semantic_accuracy_on_disagreement': rates(semantic_right, disagree),
        'corrected': corrected.tolist(), 'introduced_errors': spoiled.tolist(),
        'accuracy_gain': float((corrected.sum() - spoiled.sum()) / valid.sum()),
        'image_bootstrap_95ci': [lcl, ucl],
        'passes': bool(len(counts) >= 2 and lcl > 0 and corrected.sum() > spoiled.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True, type=Path)
    parser.add_argument('--label-budget', required=True)
    parser.add_argument('--train-list', required=True)
    parser.add_argument('--unlabeled-list', required=True)
    parser.add_argument('--calibration-list', required=True)
    parser.add_argument('--diagnostic-list', required=True)
    parser.add_argument('--final-list', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    paths = [args.train_list, args.unlabeled_list, args.calibration_list, args.diagnostic_list, args.final_list]
    splits = [image_ids(path) for path in paths]
    if any(not split for split in splits) or sum(map(len, splits)) != len(set().union(*splits)):
        parser.error('All five splits must be nonempty and mutually disjoint')
    if not (splits[0] | splits[2] | splits[3]) <= image_ids(args.label_budget):
        parser.error('Training, calibration and diagnosis must stay within the labeled budget')

    required_splits = {
        hashlib.sha256(Path(split).read_bytes()).hexdigest()
        for split in (args.train_list, args.unlabeled_list, args.final_list)
    }
    reports = []
    used_seeds = set()
    reference_cfg = None
    for path in args.checkpoint:
        manifest = yaml.safe_load((path.parent / 'ablation.yaml').read_text())
        cfg, seed = manifest['config'], manifest['seed']
        if cfg.get('semantic_mode') != 'text' or seed in used_seeds:
            parser.error('Provide independent seeds of the selected trained text group')
        if reference_cfg is not None and cfg != reference_cfg:
            parser.error('All checkpoints must use identical configurations')
        reference_cfg = cfg
        if set(manifest['splits'].values()) != required_splits:
            parser.error('Checkpoint manifest must match the training, unlabeled and final lists')
        used_seeds.add(seed)
        dataset = cfg['dataset']
        model = DPT(nclass=cfg['nclass'], **DPT_CONFIGS[cfg['backbone'].split('_')[-1]])
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        expected_epochs = {'potsdam': 50, 'loveda': 20}[dataset]
        if cfg['crop_size'] != 518 or cfg['epochs'] != expected_epochs or checkpoint['epoch'] + 1 != expected_epochs:
            parser.error('Use the final latest.pth from each complete run with the planned crop and epoch budget')
        state = {key.removeprefix('module.'): value for key, value in checkpoint['model'].items()}
        model.enable_semantic_head(state['semantic_head.prototypes'], scale=cfg.get('text_scale', 10.0))
        model.load_state_dict(state)
        model.to(args.device).eval()
        calibration = DataLoader(SemiDataset(dataset, cfg['data_root'], 'val', id_path=args.calibration_list))
        diagnostics = DataLoader(SemiDataset(dataset, cfg['data_root'], 'val', id_path=args.diagnostic_list))
        temperatures = calibrate(model, calibration, dataset, args.device)
        counts = [disagreement_counts(visual, semantic, target, dataset, temperatures, cfg['conf_thresh'])
                  for visual, semantic, target in predict(model, diagnostics, dataset, args.device)]
        reports.append({'seed': seed, 'temperatures': temperatures, **summarize(np.stack(counts), seed)})

    print(json.dumps({
        'class_ids': list(CLASS_DESCRIPTIONS[reference_cfg['dataset']]),
        'passes_start_condition': len(reports) >= 3 and all(report['passes'] for report in reports),
        'checkpoints': reports,
    }, indent=2))


if __name__ == '__main__':
    main()
