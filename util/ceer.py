"""Filter, recover, and repair CEE boundary pseudo-labels on a weak view."""

import cv2
import numpy as np
import torch


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_WINDOW = 11
_STEPS = np.arange(-5, 6, dtype=np.float32)


def _boundary_band(labels, valid):
    """Both sides of valid 4-neighbor transitions, dilated with a 3x3 window."""
    edge = np.zeros_like(valid)
    horizontal = valid[:, :-1] & valid[:, 1:] & (labels[:, :-1] != labels[:, 1:])
    vertical = valid[:-1, :] & valid[1:, :] & (labels[:-1, :] != labels[1:, :])
    edge[:, :-1] |= horizontal
    edge[:, 1:] |= horizontal
    edge[:-1, :] |= vertical
    edge[1:, :] |= vertical
    return valid & (cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0)


def _appearance(colors, means, spreads):
    """Return the supported side and whether the Lab match is unambiguous."""
    distances = np.linalg.norm(colors[:, None, :] - means, axis=2) / spreads
    side = distances.argmin(axis=1)
    reliable = (distances.min(axis=1) <= 2.5) & (np.abs(distances[:, 0] - distances[:, 1]) >= 0.5)
    return side, reliable


def _lab_profiles(lab, labels, anchors, class_pair, y, x):
    """Estimate Lab means, Lab spreads, and spatial centroids for both classes."""
    coords_y, coords_x = np.indices(labels.shape, dtype=np.float32)
    features = np.concatenate(
        (np.ones_like(coords_y)[..., None], lab, (lab ** 2).sum(axis=2, keepdims=True),
         coords_y[..., None], coords_x[..., None]),
        axis=2,
    )
    stats = np.zeros((len(y), 2, features.shape[2]), dtype=np.float32)
    for category in np.unique(class_pair):
        category_anchors = anchors & (labels == category)
        sums = cv2.boxFilter(
            features * category_anchors[..., None], -1, (_WINDOW, _WINDOW),
            normalize=False, borderType=cv2.BORDER_CONSTANT,
        )
        rows, sides = np.where(class_pair == category)
        stats[rows, sides] = sums[y[rows], x[rows]]

    counts = stats[:, :, 0]
    averages = stats[:, :, 1:] / np.maximum(counts[:, :, None], 1)
    means = averages[:, :, :3]
    variance = (averages[:, :, 3] - (means ** 2).sum(axis=2)).clip(min=0)
    spreads = np.sqrt(variance + 4.0 ** 2)
    return counts, means, spreads, averages[:, :, 4:]


def _boundary_geometry(lab, labels, valid, class_pair, y, x, means, spreads, normal):
    """Compare the teacher transition with a unique Lab ridge along its normal."""
    trace_y = y[:, None] + np.rint(normal[:, :1] * _STEPS).astype(np.int32)
    trace_x = x[:, None] + np.rint(normal[:, 1:] * _STEPS).astype(np.int32)
    trace_classes = labels[trace_y, trace_x]
    crossings = trace_classes[:, 1:] != trace_classes[:, :-1]
    teacher_cut = crossings.argmax(axis=1)
    clean_crossing = (
        (crossings.sum(axis=1) == 1)
        & (trace_classes[:, 0] == class_pair[:, 0])
        & (trace_classes[:, -1] == class_pair[:, 1])
    )

    valid_float = valid.astype(np.float32)
    blurred = cv2.GaussianBlur(lab * valid_float[..., None], (5, 5), 0.9)
    support = cv2.GaussianBlur(valid_float, (5, 5), 0.9)
    blurred /= np.maximum(support[..., None], 1e-6)
    trace_lab = blurred[trace_y, trace_x]
    lab_steps = np.diff(trace_lab, axis=1)
    step_lengths = np.hypot(np.diff(trace_y, axis=1), np.diff(trace_x, axis=1))
    lab_axis = means[:, 1] - means[:, 0]
    lab_axis /= np.linalg.norm(lab_axis, axis=1, keepdims=True)
    signed_gradient = (lab_steps * lab_axis[:, None, :]).sum(axis=2)
    gradient_strength = np.linalg.norm(lab_steps, axis=2)
    gradients = signed_gradient / np.maximum(step_lengths, 1)

    # Leave a sample on either side of the candidate ridge to check appearance.
    cuts = np.arange(gradients.shape[1])
    usable = (
        (cuts >= 1) & (cuts < len(_STEPS) - 2)
        & (signed_gradient >= 0.6 * gradient_strength)
    )
    scores = np.where(usable, gradients, 0.0)
    image_cut = scores.argmax(axis=1)
    rows = np.arange(len(y))
    peak = scores[rows, image_cut]
    competitor = np.where(np.abs(cuts - image_cut[:, None]) > 1, scores, 0.0).max(axis=1)
    left_side, left_match = _appearance(trace_lab[rows, (image_cut - 1).clip(min=0)], means, spreads)
    right_side, right_match = _appearance(trace_lab[rows, image_cut + 2], means, spreads)
    geometry_ok = (
        clean_crossing & (np.abs(image_cut - teacher_cut) <= 3)
        & (peak >= 2.0) & (competitor < 0.85 * peak)
        & left_match & right_match & (left_side == 0) & (right_side == 1)
    )
    center_side = (image_cut < len(_STEPS) // 2).astype(np.int32)
    shift = np.abs(image_cut - teacher_cut)
    return clean_crossing, geometry_ok, center_side, shift


def _refine_image(rgb, labels, confidence, valid, nclass, threshold):
    weights = (valid & (confidence >= threshold)).astype(np.float32)
    alternatives = labels.copy()
    band = _boundary_band(labels, valid)

    # A complete window prevents image borders and invalid crop padding from
    # creating Lab profiles or geometry evidence.
    window = np.ones((_WINDOW, _WINDOW), dtype=np.uint8)
    full_window = cv2.erode(valid.astype(np.uint8), window, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    y, x = np.where(band & (full_window != 0) & (confidence >= 0.70))
    if not len(y):
        return weights, alternatives

    presence = np.stack([
        cv2.dilate((valid & (labels == cls)).astype(np.uint8), window)[y, x] != 0
        for cls in range(nclass)
    ], axis=1)
    two_classes = presence.sum(axis=1) == 2
    y, x = y[two_classes], x[two_classes]
    if not len(y):
        return weights, alternatives

    class_pair = np.nonzero(presence[two_classes])[1].reshape(-1, 2)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    anchors = valid & ~band & (confidence >= threshold)
    counts, means, spreads, centroids = _lab_profiles(lab, labels, anchors, class_pair, y, x)

    normal = centroids[:, 1] - centroids[:, 0]
    separation = np.linalg.norm(normal, axis=1)
    contrast = np.linalg.norm(means[:, 1] - means[:, 0], axis=1)
    usable = (
        (counts >= 4).all(axis=1) & (separation >= 3.0)
        & (contrast >= np.maximum(10.0, 0.8 * spreads.sum(axis=1)))
    )
    if not usable.any():
        return weights, alternatives

    y, x = y[usable], x[usable]
    class_pair, means, spreads = class_pair[usable], means[usable], spreads[usable]
    normal = normal[usable] / separation[usable, None]
    old_side = (labels[y, x] == class_pair[:, 1]).astype(np.int32)
    appearance_side, appearance_ok = _appearance(lab[y, x], means, spreads)
    clean, geometry_ok, image_side, shift = _boundary_geometry(
        lab, labels, valid, class_pair, y, x, means, spreads, normal,
    )
    high = confidence[y, x] >= threshold
    appearance_conflict = clean & appearance_ok & (appearance_side != old_side)
    # A side reversal puts the pixel between the image and teacher crossings.
    geometry_conflict = geometry_ok & (shift > 1) & (image_side != old_side)
    repair = geometry_conflict & appearance_conflict & (image_side == appearance_side)
    filter_out = high & geometry_conflict & ~repair
    downweight = high & appearance_conflict & ~geometry_conflict
    recover = (
        ~high & geometry_ok & (shift <= 1) & (image_side == old_side)
        & appearance_ok & (appearance_side == old_side)
    )

    weights[y[downweight], x[downweight]] = 0.25
    weights[y[filter_out], x[filter_out]] = 0.0
    weights[y[recover | repair], x[recover | repair]] = 0.5
    alternatives[y[repair], x[repair]] = class_pair[repair, image_side[repair]]
    return weights, alternatives


@torch.no_grad()
def refine_boundary_targets(images, labels, confidence, ignore_mask, nclass, threshold):
    """Return supervision weights and alternative labels before CutMix."""
    labels_cpu = labels.detach().cpu().numpy().astype(np.uint8)
    confidence_cpu = confidence.detach().float().cpu().numpy()
    valid_cpu = (ignore_mask != 255).cpu().numpy()
    rgb = images.detach().float().cpu().permute(0, 2, 3, 1).numpy()
    rgb = np.clip(rgb * _IMAGENET_STD + _IMAGENET_MEAN, 0.0, 1.0)
    weights = np.empty_like(confidence_cpu)
    alternatives = np.empty_like(labels_cpu)
    for i in range(len(rgb)):
        weights[i], alternatives[i] = _refine_image(
            rgb[i], labels_cpu[i], confidence_cpu[i], valid_cpu[i], nclass, threshold,
        )
    return (
        torch.from_numpy(weights).to(device=labels.device),
        torch.from_numpy(alternatives).to(device=labels.device, dtype=labels.dtype),
    )
