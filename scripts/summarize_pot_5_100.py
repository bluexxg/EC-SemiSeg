"""Summarize the new experiment and the local historical baseline."""
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'exp/potsdam/5_100'
BASELINE = ROOT.parent / 'SemiEarth-master/exp/potsdam/semiearth/dinov2_small/5_100/out.log'
TRAIN = RUN / 'train_wall_seconds.txt'
EVALUATION = re.compile(r'MeanIoU: ([\d.]+), EMA: ([\d.]+)')
TRAIN_AUDIT = re.compile(
    r'\[Epoch (\d+)\] Train seconds: ([\d.]+) \| SAM recovered: (\d+) \| corrected: (\d+) \| valid: (\d+)'
)


def scores(log):
    results = [(float(student), float(ema)) for student, ema in EVALUATION.findall(log)]
    if len(results) != 50:
        raise ValueError(f'Expected 50 validation results, found {len(results)}')
    student, ema = zip(*results)
    return {
        'student_last5_miou_pct': mean(student[-5:]),
        'student_best_miou_pct': max(student),
        'student_final_miou_pct': student[-1],
        'ema_last5_miou_pct': mean(ema[-5:]),
        'ema_final_miou_pct': ema[-1],
    }


def main():
    log = (RUN / 'train.log').read_text()
    audit = {int(epoch): (float(seconds), int(recovered), int(corrected), int(valid))
             for epoch, seconds, recovered, corrected, valid in TRAIN_AUDIT.findall(log)}
    if sorted(audit) != list(range(50)):
        raise ValueError(f'Expected 50 training audit rows, found {len(audit)}')
    train_time, recovered, corrected, valid = (sum(field) for field in zip(*audit.values()))
    sam_time = float(re.findall(r'SAM wall seconds: ([\d.]+)', (RUN / 'sam.log').read_text())[-1])
    wall_time = float(TRAIN.read_text().strip())
    new = scores(log)
    old = scores(BASELINE.read_text())
    result = {
        'dataset': 'Potsdam',
        'n_labeled': 164,
        'n_unlabeled': 3119,
        'epochs': 50,
        'metric': 'Original SemiEarth validation mIoU, all six classes',
        'new': new,
        'historical_baseline': old,
        'student_last5_delta_percentage_points': new['student_last5_miou_pct'] - old['student_last5_miou_pct'],
        'sam_wall_seconds': sam_time,
        'train_wall_seconds_including_validation': wall_time,
        'pure_train_seconds': train_time,
        'total_sam_and_training_wall_seconds': sam_time + wall_time,
        'recovered_pixel_occurrences': recovered,
        'corrected_pixel_occurrences': corrected,
        'active_epoch_valid_pixel_occurrences': valid,
    }
    text = json.dumps(result, indent=2) + '\n'
    (RUN / 'result.json').write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
