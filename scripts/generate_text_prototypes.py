"""Encode and save class prototypes with a local OpenAI CLIP checkpoint."""

import argparse
import hashlib
from pathlib import Path

import torch
from torch.nn.functional import normalize

from util.text_prototypes import CLASS_DESCRIPTIONS


def main():
    import clip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=CLASS_DESCRIPTIONS)
    parser.add_argument('--clip-weights', required=True, type=Path)
    parser.add_argument('--encoder', required=True, help='CLIP version, for example ViT-B/16')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if not args.clip_weights.is_file():
        parser.error('--clip-weights must point to a local OpenAI CLIP checkpoint')

    descriptions = CLASS_DESCRIPTIONS[args.dataset]
    prompts = {
        label: [f'An aerial remote sensing image of {description}.' for description in phrases]
        for label, phrases in descriptions.items()
    }
    model, _ = clip.load(str(args.clip_weights), device=args.device)
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        prototypes = torch.stack([
            normalize(model.encode_text(clip.tokenize(phrases).to(args.device)).float(), dim=-1).mean(dim=0)
            for phrases in prompts.values()
        ]).cpu()
        prototypes = normalize(prototypes, dim=-1)
    digest = hashlib.sha256()
    with args.clip_weights.open('rb') as weights:
        for chunk in iter(lambda: weights.read(1024 * 1024), b''):
            digest.update(chunk)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'dataset': args.dataset, 'class_ids': list(prompts), 'prompts': prompts,
        'encoder': args.encoder, 'encoder_sha256': digest.hexdigest(), 'prototypes': prototypes,
    }, args.output)


if __name__ == '__main__':
    main()
