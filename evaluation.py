import argparse
import torch
import numpy as np
import torch.distributed as dist
import torch.nn.functional as F
from util.utils import count_params, AverageMeter, intersectionAndUnion, init_log

def evaluate(model, loader, mode, cfg, multiplier=None):
    model.eval()
    assert mode in ['original', 'center_crop', 'sliding_window']
    intersection_meter = AverageMeter()
    union_meter = AverageMeter()
    protocol = cfg.get('ablation') is not None
    nclass = cfg['nclass']
    confusion = torch.zeros((nclass, nclass), dtype=torch.long, device='cuda') if protocol else None

    with torch.no_grad():
        for index, (img, mask, id) in enumerate(loader):
            
            img = img.cuda()
                
            if mode == 'sliding_window':
                grid = cfg['crop_size']
                b, _, h, w = img.shape
                final = torch.zeros(b, 19, h, w).cuda()
                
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

            if protocol and index * dist.get_world_size() + dist.get_rank() < len(loader.dataset):
                target = mask.to(pred.device)
                valid = (target >= (1 if cfg['dataset'] == 'loveda' else 0)) & (target < nclass)
                entries = target[valid] * nclass + pred[valid]
                confusion += entries.bincount(minlength=nclass ** 2).reshape(nclass, nclass)

            intersection, union, target = \
                intersectionAndUnion(pred.cpu().numpy(), mask.numpy(), cfg['nclass'], 255)

            reduced_intersection = torch.from_numpy(intersection).cuda()
            reduced_union = torch.from_numpy(union).cuda()
            reduced_target = torch.from_numpy(target).cuda()

            dist.all_reduce(reduced_intersection)
            dist.all_reduce(reduced_union)
            dist.all_reduce(reduced_target)

            intersection_meter.update(reduced_intersection.cpu().numpy())
            union_meter.update(reduced_union.cpu().numpy())

    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10) * 100.0
    mIOU = np.mean(iou_class)

    if protocol:
        dist.all_reduce(confusion)
        confusion = confusion.cpu().numpy()
        true_positives = confusion.diagonal()
        protocol_iou = true_positives / (
            confusion.sum(axis=0) + confusion.sum(axis=1) - true_positives + 1e-10
        ) * 100.0
        primary = protocol_iou[1:] if cfg['dataset'] == 'loveda' else protocol_iou[:5]
        return mIOU, iou_class, (float(primary.mean()), protocol_iou, confusion)
    return mIOU, iou_class