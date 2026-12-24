"""Class order follows the training mask IDs, excluding LoveDA's void class."""

import torch
import torch.nn.functional as F


CLASS_DESCRIPTIONS = {
    'potsdam': {
        0: ('impervious paved surfaces such as streets and parking lots',
            'asphalt or concrete ground viewed from directly above'),
        1: ('a building roof with straight edges and a clear footprint',
            'rectangular rooftops in a city seen from above'),
        2: ('continuous short grass with a fine even ground texture',
            'low vegetation in lawns, meadows and grass strips'),
        3: ('individual tree crowns casting shadows on the ground',
            'tall trees with rounded, irregular canopy texture'),
        4: ('small cars parked on pavement with distinct rectangular outlines',
            'passenger vehicles seen from above on roads or in parking areas'),
        5: ('unclassified clutter such as bare soil and miscellaneous small objects',
            'background clutter between the main land cover categories'),
    },
    'loveda': {
        1: ('background terrain outside the named land cover categories',
            'miscellaneous landscape surfaces without a clear land cover category'),
        2: ('building roofs with sharp rectangular outlines',
            'urban and rural structures seen from above'),
        3: ('connected paved roads with long narrow corridors',
            'street networks and highways between buildings and fields'),
        4: ('rivers, ponds and lakes with smooth water surfaces',
            'water bodies appearing as broad smooth areas in aerial imagery'),
        5: ('exposed bare soil or sand with little vegetation',
            'barren ground and open earth without crop rows'),
        6: ('dense forest with rough overlapping tree crowns',
            'woodland with a continuous tall canopy and shadows'),
        7: ('agricultural fields with geometric boundaries and repeating crop rows',
            'cultivated land arranged in regular plots'),
    },
}


def prototype_matrix(dataset, mode, dimension, seed, artifact_path=None):
    class_ids = list(CLASS_DESCRIPTIONS[dataset])
    if mode in ('learnable', 'random'):
        generator = torch.Generator().manual_seed(seed)
        return F.normalize(torch.randn(len(class_ids), dimension, generator=generator), dim=1)
    if mode not in ('text', 'shuffled'):
        raise ValueError(f'Unknown semantic prototype mode: {mode}')
    if artifact_path is None:
        raise ValueError('Text prototypes require --text-prototypes')
    artifact = torch.load(artifact_path, map_location='cpu', weights_only=True)
    if artifact['dataset'] != dataset or artifact['class_ids'] != class_ids:
        raise ValueError('Prototype artifact must match the dataset and segmentation class IDs')
    matrix = artifact['prototypes'].float()
    if matrix.shape != (len(class_ids), dimension) or not torch.isfinite(matrix).all():
        raise ValueError('Prototype shape or values are invalid')
    if (matrix.norm(dim=1) <= 0).any():
        raise ValueError('Prototypes must have nonzero norm')
    matrix = F.normalize(matrix, dim=1)
    return matrix.roll(1, dims=0) if mode == 'shuffled' else matrix


def semantic_targets(labels, dataset):
    if dataset == 'loveda':
        return torch.where((labels >= 1) & (labels <= 7), labels - 1, 255)
    return labels


def visual_probabilities(logits, dataset, temperature=1.0):
    """Return common-class probabilities and where visual argmax is valid."""
    valid = torch.ones_like(logits[:, 0], dtype=torch.bool)
    if dataset == 'loveda':
        valid = logits.argmax(dim=1) != 0
        logits = logits[:, 1:]
    return (logits.float() / temperature).softmax(dim=1), valid
