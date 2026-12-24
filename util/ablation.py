"""Aligned pseudo-targets and loss reductions for the SemiEarth ablations."""

import math

import torch
import torch.nn.functional as F


def cutmix(value, box):
    """Use the same batch-reversal donor for images and every target."""
    if value.ndim == 4:
        box = box.unsqueeze(1)
    return torch.where(box, value.flip(0), value)


def masked_strong_loss(logits, labels, confidence, valid, threshold, teacher_probs=None):
    accepted = valid & (confidence >= threshold)
    hard = F.cross_entropy(logits, labels, reduction='none')
    hard = (hard * accepted).sum() / valid.sum().clamp_min(1)
    soft = logits.new_zeros(())
    soft_pixels = accepted.new_zeros((), dtype=torch.long)
    if teacher_probs is not None:
        consistent = accepted & (teacher_probs.argmax(dim=1) == labels)
        squared_error = (logits.float().softmax(dim=1) - teacher_probs).square().mean(dim=1)
        soft_pixels = consistent.sum()
        soft = (squared_error * consistent).sum() / soft_pixels.clamp_min(1)
    return hard, soft, soft_pixels


def cosine_ramp(step, total_steps, peak, fraction=0.2):
    progress = min(step / max(total_steps * fraction, 1), 1)
    return peak * (1 - math.cos(math.pi * progress)) / 2


def purification_counts(before_labels, before_conf, labels, conf, valid, threshold, box):
    changed = valid & (labels != before_labels)
    crossed = valid & (before_conf < threshold) & (conf >= threshold)
    return torch.stack((changed.sum(), crossed.sum(), (changed & crossed).sum(),
                        (cutmix(changed, box) & (cutmix(conf, box) >= threshold)).sum()))


def report_iou(history):
    return {
        'last5': sum(history[-5:]) / len(history[-5:]),
        'peak': max(history),
        'final': history[-1],
        'peak_to_final': max(history) - history[-1],
    }
