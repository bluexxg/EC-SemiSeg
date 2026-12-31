"""Recover and correct pseudo-labels with SAM regions and labeled prototypes."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def refresh_prototypes(teacher, loader, nclass, device):
    """Use the current EMA encoder and only patches dominated by one true class."""
    encoder = teacher.module
    patch = encoder.backbone.patch_size
    feature_dim = encoder.backbone.embed_dim
    sums = torch.zeros(nclass, feature_dim, device=device)
    counts = torch.zeros(nclass, device=device)
    classes = torch.arange(nclass, device=device).view(1, -1, 1, 1)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        tokens = encoder.backbone.get_intermediate_layers(images, [encoder.intermediate_layer_idx[encoder.encoder_size][-1]])[0]
        tokens = F.normalize(tokens.float(), dim=-1)
        fractions = F.avg_pool2d((labels.unsqueeze(1) == classes).float(), patch, stride=patch)
        pure_patches = (fractions >= 0.90).float()
        sums += torch.einsum('bcp,bpd->cd', pure_patches.flatten(2), tokens)
        counts += pure_patches.sum(dim=(0, 2, 3))

    torch.distributed.all_reduce(sums)
    torch.distributed.all_reduce(counts)
    available = (counts > 0) & (sums.norm(dim=1) > 0)
    return F.normalize(sums, dim=1), available


@torch.no_grad()
def region_targets(regions, slots, labels, confidence, valid, tokens,
                   prototypes, available, threshold, settings):
    batch, height, width = labels.shape
    nclass = prototypes.shape[0]
    in_region = valid & (regions > 0)
    anchors = in_region & (confidence >= threshold)
    area = confidence.new_zeros((batch, slots)).scatter_add_(
        1, regions.flatten(1), in_region.flatten(1).float()
    )
    votes = confidence.new_zeros((batch, slots * nclass)).scatter_add_(
        1, (regions * nclass + labels).flatten(1), anchors.flatten(1).float()
    ).view(batch, slots, nclass)
    anchor_count = votes.sum(dim=-1)
    majority_count, majority_class = votes.max(dim=-1)
    purity = majority_count / anchor_count.clamp_min(1)
    minimum_anchors = area.clamp(max=settings['min_anchors'])
    reliable = (
        (anchor_count >= minimum_anchors)
        & (anchor_count / area.clamp_min(1) >= settings['min_anchor_fraction'])
        & (purity >= settings['min_purity'])
    )
    region_index = regions.flatten(1)
    target = majority_class.gather(1, region_index).view_as(labels)

    patch_scores = F.normalize(tokens.float(), dim=-1) @ prototypes.T
    patch_scores = patch_scores.transpose(1, 2).reshape(batch, nclass, height // 14, width // 14)
    scores = F.interpolate(patch_scores, size=(height, width), mode='bilinear', align_corners=False)
    scores = scores.masked_fill(~available.view(1, -1, 1, 1), -100.0)
    top_scores, top_classes = scores.topk(2, dim=1)
    margin = top_scores[:, 0] - top_scores[:, 1]
    accepted = (
        in_region & ~anchors
        & reliable.gather(1, region_index).view_as(labels)
        & (target == top_classes[:, 0])
        & (margin >= settings['min_prototype_margin'])
        & (available.sum() >= 2)
    )
    prototype_score = (scores / settings['prototype_temperature']).softmax(dim=1)
    prototype_score = prototype_score.gather(1, target.unsqueeze(1)).squeeze(1)
    reliability = purity.gather(1, region_index).view_as(confidence) * prototype_score
    return target, reliability * accepted, (target != labels) & accepted
