"""Generate category-agnostic SAM region IDs for the unlabeled split."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()

    start = perf_counter()
    paths = sorted({Path(line.split()[0]) for line in args.split.read_text().splitlines() if line.strip()})
    pending = [path for path in paths if not (args.output / path.with_suffix('.png')).is_file()]
    print(f'SAM ViT-B | {len(paths)} images | {len(pending)} to process', flush=True)
    if not pending:
        return

    sam = sam_model_registry['vit_b'](checkpoint=str(args.checkpoint)).cuda().eval()
    generator = SamAutomaticMaskGenerator(sam, points_per_side=32, points_per_batch=64)
    for index, path in enumerate(pending, 1):
        with Image.open(args.data_root / path) as image:
            rgb = np.asarray(image.convert('RGB'))
        regions = np.zeros(rgb.shape[:2], dtype=np.uint16)
        proposals = sorted(generator.generate(rgb), key=lambda mask: mask['area'], reverse=True)
        if len(proposals) > np.iinfo(np.uint16).max:
            raise ValueError(f'Too many masks for uint16: {path}')
        for region_id, proposal in enumerate(proposals, 1):
            regions[proposal['segmentation']] = region_id

        destination = args.output / path.with_suffix('.png')
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.tmp')
        Image.fromarray(regions).save(temporary, format='PNG')
        temporary.replace(destination)
        if index == 1 or index % 25 == 0 or index == len(pending):
            elapsed = perf_counter() - start
            print(f'{index}/{len(pending)} | {elapsed:.1f} s elapsed | '
                  f'{elapsed / index * (len(pending) - index):.1f} s estimated remaining', flush=True)


if __name__ == '__main__':
    main()
