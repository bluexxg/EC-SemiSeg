"""Export a visual-only DPT state dict and verify its main-head predictions."""

import argparse
import json
from pathlib import Path
import time

import torch
import yaml

from model.semseg.dpt import DPT, DPT_CONFIGS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--weights', choices=('model', 'model_ema'), default='model')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--size', type=int, default=518)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--runs', type=int, default=30)
    args = parser.parse_args()
    if args.size < 14 or args.size % 14 or args.runs < 1 or args.warmup < 0:
        parser.error('Use a positive multiple of 14 for --size, and at least one timed run')
    cfg = yaml.safe_load(Path(args.config).read_text())
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    state = {key.removeprefix('module.'): value for key, value in checkpoint[args.weights].items()}
    model_config = DPT_CONFIGS[cfg['backbone'].split('_')[-1]]
    full = DPT(nclass=cfg['nclass'], **model_config)
    if 'semantic_head.prototypes' in state:
        full.enable_semantic_head(state['semantic_head.prototypes'])
    full.load_state_dict(state, strict=True)
    full.to(args.device).eval()
    visual = DPT(nclass=cfg['nclass'], **model_config)
    visual.load_state_dict({key: value for key, value in state.items() if not key.startswith('semantic_head.')},
                           strict=True)
    visual.to(args.device).eval()
    sample = torch.randn(1, 3, args.size, args.size, device=args.device)

    def synchronize():
        if sample.is_cuda:
            torch.cuda.synchronize(sample.device)

    with torch.inference_mode():
        prediction = visual(sample)
        torch.testing.assert_close(prediction, full(sample), rtol=0, atol=0)
        for _ in range(args.warmup):
            visual(sample)
        synchronize()
        start = time.perf_counter()
        for _ in range(args.runs):
            visual(sample)
        synchronize()
        elapsed = time.perf_counter() - start

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({key: value.cpu() for key, value in visual.state_dict().items()}, args.output)
    print(json.dumps({
        'parameters': sum(parameter.numel() for parameter in visual.parameters()),
        'device': args.device, 'dtype': str(sample.dtype), 'crop': args.size,
        'latency_ms': 1000 * elapsed / args.runs, 'images_per_second': args.runs / elapsed,
        'main_logits_identical': True,
    }, indent=2))


if __name__ == '__main__':
    main()
