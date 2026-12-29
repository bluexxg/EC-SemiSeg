import torch
import numpy as np
import torch.distributed as dist
import torch.nn.functional as F
from util.utils import intersectionAndUnion


def boundary_iou_counts(pred, target, nclass, radius):
    """Class-wise intersections and unions of the two inner boundary bands."""
    classes = torch.arange(nclass, device=pred.device)[None, :, None, None]
    valid = (target != 255).unsqueeze(1)
    target_masks = target.unsqueeze(1) == classes
    pred_masks = pred.unsqueeze(1) == classes

    def inner_band(masks):
        exterior = (~masks & valid).float()
        near_exterior = F.max_pool2d(exterior, (1, 2 * radius + 1), 1, (0, radius))
        near_exterior = F.max_pool2d(near_exterior, (2 * radius + 1, 1), 1, (radius, 0))
        return masks & valid & (near_exterior > 0)

    pred_band, target_band = inner_band(pred_masks), inner_band(target_masks)
    intersection = (pred_band & target_band).sum(dim=(0, 2, 3))
    union = (pred_band | target_band).sum(dim=(0, 2, 3))
    return torch.stack((intersection, union))


def boundary_iou_percent(counts):
    intersection, union = counts.cpu().numpy()
    values = np.full(union.shape, np.nan, dtype=np.float64)
    return np.divide(100.0 * intersection, union, out=values, where=union != 0)


def evaluate(model, loader, mode, cfg, multiplier=None):
    model.eval()
    assert mode in ['original', 'center_crop', 'sliding_window']
    nclass = cfg['nclass']
    radius = cfg.get('boundary_iou_radius', 0)
    device = next(model.parameters()).device
    counts = torch.zeros((2, nclass), dtype=torch.int64, device=device)
    boundary_counts = torch.zeros_like(counts) if radius else None
    rank, world_size = dist.get_rank(), dist.get_world_size()

    with torch.no_grad():
        for index, (img, mask, _) in enumerate(loader):
            
            img = img.cuda()
                
            if mode == 'sliding_window':
                grid = cfg['crop_size']
                b, _, h, w = img.shape
                final = torch.zeros(b, nclass, h, w, device=device)
                
                row = 0
                while row < h:
                    col = 0
                    while col < w:
                        pred = model(img[:, :, row: row + grid, col: col + grid])
                        final[:, :, row: row + grid, col: col + grid] += pred.softmax(dim=1)
                        if col == w - grid:
                            break
                        col = min(col + int(grid * 2 / 3), w - grid)
                    if row == h - grid:
                        break
                    row = min(row + int(grid * 2 / 3), h - grid)
                    
                pred = final
            
            else:
                assert mode == 'original'
                
                if multiplier is not None:
                    ori_h, ori_w = img.shape[-2:]
                    if multiplier == 512:
                        new_h, new_w = 512, 512
                    else:
                        new_h, new_w = int(ori_h / multiplier + 0.5) * multiplier, int(ori_w / multiplier + 0.5) * multiplier
                    img = F.interpolate(img, (new_h, new_w), mode='bilinear', align_corners=True)
                
                pred = model(img)
            
                if multiplier is not None:
                    pred = F.interpolate(pred, (ori_h, ori_w), mode='bilinear', align_corners=True)
            
            pred = pred.argmax(dim=1)

            # DistributedSampler pads its final indices. All ranks run the
            # same number of forwards, but only real samples enter the metrics.
            if index * world_size + rank >= len(loader.dataset):
                continue
            intersection, union, _ = intersectionAndUnion(pred.cpu().numpy(), mask.numpy(), nclass, 255)
            counts += torch.as_tensor(np.stack((intersection, union)), device=device)
            if boundary_counts is not None:
                boundary_counts += boundary_iou_counts(pred, mask.to(device), nclass, radius)

    dist.all_reduce(counts)
    intersection, union = counts.cpu().numpy()
    iou_class = intersection / (union + 1e-10) * 100.0
    boundary_iou = None
    if boundary_counts is not None:
        dist.all_reduce(boundary_counts)
        boundary_iou = boundary_iou_percent(boundary_counts)
    return iou_class.mean(), iou_class, boundary_iou
