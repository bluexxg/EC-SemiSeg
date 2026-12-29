import argparse
from copy import deepcopy
import logging
import os
import pprint
import random

import numpy as np
import torch
from torch import nn
import torch.backends.cudnn as cudnn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from dataset.semi import SemiDataset
from model.semseg.dpt import DPT
from evaluation import evaluate
from util.classes import CLASSES
from util.ohem import ProbOhemCrossEntropy2d
from util.utils import count_params, init_log, AverageMeter
from util.dist_helper import setup_distributed

parser = argparse.ArgumentParser(
    description='Vision-Language Model Purified Semi-Supervised Semantic Segmentation for Remote Sensing Images')
parser.add_argument('--config', type=str, required=True)
parser.add_argument('--labeled-id-path', type=str, required=True)
parser.add_argument('--unlabeled-id-path', type=str, required=True)
parser.add_argument('--save-path', type=str, required=True)
parser.add_argument('--local_rank', '--local-rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)
parser.add_argument('--ceer', dest='ceer_override', action=argparse.BooleanOptionalAction, default=None,
                    help='Override the CEE-R setting in the experiment config')

def get_vlm_purify(cfg, model, model_ema):
    vlm_type = cfg.get('vlm_type')
    class_names = CLASSES[cfg['dataset']]

    if vlm_type == 'qwen_vl':
        from model.semseg.vlm_pp import QwenVLPurifiedSemi

        return QwenVLPurifiedSemi(cfg, model, model_ema, class_names)
    elif vlm_type == 'none':
        return None
    else:
        raise ValueError(f"Unknown VLM type: {vlm_type}. "
                         f"Supported: 'qwen_vl', 'none'")

def main():
    args = parser.parse_args()

    with open(args.config) as config_file:
        cfg = yaml.safe_load(config_file)
    ceer_cfg = cfg.setdefault('ceer', {})
    if args.ceer_override is not None:
        ceer_cfg['enabled'] = args.ceer_override
    ceer_enabled = ceer_cfg.get('enabled', False)
    if ceer_enabled:
        if cfg['dataset'] != 'potsdam' or cfg['conf_thresh'] != 0.95 or cfg.get('use_vlm_pp', True):
            raise ValueError('E1 CEE-R requires Potsdam, conf_thresh=0.95, and use_vlm_pp=false')
        from util.ceer import refine_boundary_targets

    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)
    seed = cfg.get('seed')
    if seed is not None:
        random.seed(seed + rank)
        np.random.seed(seed + rank)
        torch.manual_seed(seed + rank)

    if rank == 0:
        all_args = {**cfg, **vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))

        writer = SummaryWriter(args.save_path)

        os.makedirs(args.save_path, exist_ok=True)

    cudnn.enabled = True
    cudnn.benchmark = seed is None

    model_configs = {
        'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    model = DPT(**{**model_configs[cfg['backbone'].split('_')[-1]], 'nclass': cfg['nclass']})

    state_dict = torch.load(f'./pretrained/{cfg["backbone"]}.pth')
    model.backbone.load_state_dict(state_dict)

    if cfg['lock_backbone']:
        model.lock_backbone()

    optimizer = AdamW(
        [
            {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': cfg['lr']},
            {'params': [param for name, param in model.named_parameters() if 'backbone' not in name],
             'lr': cfg['lr'] * cfg['lr_multi']}
        ],
        lr=cfg['lr'], betas=(0.9, 0.999), weight_decay=0.01
    )
    use_amp = cfg.get('amp', False)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    if rank == 0:
        logger.info('Total params: {:.1f}M'.format(count_params(model)))
        logger.info('Encoder params: {:.1f}M'.format(count_params(model.backbone)))
        logger.info('Decoder params: {:.1f}M\n'.format(count_params(model.head)))

        try:
            from thop import profile as thop_profile, clever_format
            import copy
            _patch = 14
            _sz = cfg['crop_size'] if isinstance(cfg['crop_size'], int) else cfg['crop_size'][0]
            _sz = (_sz // _patch) * _patch
            _dummy = torch.randn(1, 3, _sz, _sz)
            _model_copy = copy.deepcopy(model)
            _macs, _ = thop_profile(_model_copy, inputs=(_dummy,), verbose=False)
            del _model_copy, _dummy
            _gflops_infer = _macs * 2 / 1e9
            _gflops_train = _gflops_infer * 3
            _macs_str, _ = clever_format([_macs, 0], '%.3f')
            logger.info(f'[Efficiency] Input size for FLOPs: {_sz}×{_sz}')
            logger.info(f'[Efficiency] MACs          : {_macs_str}')
            logger.info(f'[Efficiency] Inference FLOPs: {_gflops_infer:.2f} GFLOPs')
            logger.info(f'[Efficiency] Training FLOPs : {_gflops_train:.2f} GFLOPs (≈3× inference)\n')
        except ImportError:
            logger.warning('[Efficiency] thop 未安装，跳过 FLOPs 测量 (pip install thop)')

    local_rank = int(os.environ["LOCAL_RANK"])
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()

    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False, output_device=local_rank, find_unused_parameters=True
    )
    if rank == 0 and cfg.get('profile_model', False):
        from profile_model import measure_flops, measure_fps
        _H, _W = cfg['crop_size'] if isinstance(cfg['crop_size'], (list, tuple)) \
            else (cfg['crop_size'], cfg['crop_size'])
        _dummy = torch.randn(1, 3, _H, _W).cuda()
        model.eval()
        logger.info('\n[Profile] FLOPs & Params')
        measure_flops(model.module, _dummy, logger)  # .module 去掉 DDP 包装
        logger.info('[Profile] FPS')
        measure_fps(model.module, _dummy, warmup=30, runs=100,
                    device=torch.device('cuda'), logger=logger)
        model.train()

    model_ema = deepcopy(model)
    model_ema.eval()
    for param in model_ema.parameters():
        param.requires_grad = False

    if cfg['criterion']['name'] == 'CELoss':
        criterion_l = nn.CrossEntropyLoss(**cfg['criterion']['kwargs']).cuda(local_rank)
    elif cfg['criterion']['name'] == 'OHEM':
        criterion_l = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).cuda(local_rank)
    else:
        raise NotImplementedError('%s criterion is not implemented' % cfg['criterion']['name'])

    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda(local_rank)

    trainset_u = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'train_u', cfg['crop_size'], args.unlabeled_id_path
    )
    trainset_l = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'train_l', cfg['crop_size'], args.labeled_id_path, nsample=len(trainset_u.ids)
    )
    valset = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'val'
    )

    sampler_seed = 0 if seed is None else seed
    generator_l = torch.Generator() if seed is not None else None
    generator_u = torch.Generator() if seed is not None else None
    trainsampler_l = torch.utils.data.distributed.DistributedSampler(trainset_l, seed=sampler_seed)
    trainloader_l = DataLoader(
        trainset_l, batch_size=cfg['batch_size'], pin_memory=True, num_workers=4, drop_last=True,
        sampler=trainsampler_l, generator=generator_l,
    )

    trainsampler_u = torch.utils.data.distributed.DistributedSampler(trainset_u, seed=sampler_seed)
    trainloader_u = DataLoader(
        trainset_u, batch_size=cfg['batch_size'], pin_memory=True, num_workers=4, drop_last=True,
        sampler=trainsampler_u, generator=generator_u,
    )

    valsampler = torch.utils.data.distributed.DistributedSampler(valset, shuffle=False)
    valloader = DataLoader(
        valset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False, sampler=valsampler
    )

    total_iters = len(trainloader_u) * cfg['epochs']
    previous_best, previous_best_ema = 0.0, 0.0
    best_epoch, best_epoch_ema = 0, 0
    epoch = -1

    if os.path.exists(os.path.join(args.save_path, 'latest.pth')):
        checkpoint = torch.load(os.path.join(args.save_path, 'latest.pth'), weights_only=False)
        model.load_state_dict(checkpoint['model'])
        model_ema.load_state_dict(checkpoint['model_ema'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if use_amp and 'scaler' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler'])
        epoch = checkpoint['epoch']
        previous_best = checkpoint['previous_best']
        previous_best_ema = checkpoint['previous_best_ema']
        best_epoch = checkpoint['best_epoch']
        best_epoch_ema = checkpoint['best_epoch_ema']

        if rank == 0:
            logger.info('************ Load from checkpoint at epoch %i\n' % epoch)

    vlm_purify = None
    if cfg.get('use_vlm_pp', True):
        vlm_purify = get_vlm_purify(cfg, model, model_ema)

    for epoch in range(epoch + 1, cfg['epochs']):
        ceer_active = ceer_enabled and epoch >= ceer_cfg.get('warmup_epochs', 5)
        if ceer_active:
            # Columns are valid, filtered, downweighted, repaired, recovered, and weight sum.
            ceer_counts = torch.zeros(6, device=torch.device('cuda', local_rank), dtype=torch.float64)
        if rank == 0:
            logger.info('===========> Epoch: {:}, Previous best: {:.2f} @epoch-{:}, '
                        'EMA: {:.2f} @epoch-{:}'.format(epoch, previous_best, best_epoch, previous_best_ema,
                                                        best_epoch_ema))

        total_loss = AverageMeter()
        total_loss_x = AverageMeter()
        total_loss_s = AverageMeter()
        total_mask_ratio = AverageMeter()
        total_throughput = AverageMeter()

        trainloader_l.sampler.set_epoch(epoch)
        trainloader_u.sampler.set_epoch(epoch)
        if seed is not None:
            epoch_seed = seed + epoch * world_size + rank
            torch.manual_seed(epoch_seed)
            generator_l.manual_seed(2 * epoch_seed)
            generator_u.manual_seed(2 * epoch_seed + 1)

        loader = zip(trainloader_l, trainloader_u)

        model.train()

        for i, ((img_x, mask_x),
                (img_u_w, img_u_s, _, ignore_mask, cutmix_box, _)) in enumerate(loader):
            _iter_start = torch.cuda.Event(enable_timing=True)
            _iter_end = torch.cuda.Event(enable_timing=True)
            _iter_start.record()

            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_u_w, img_u_s = img_u_w.cuda(), img_u_s.cuda()
            ignore_mask, cutmix_box = ignore_mask.cuda(), cutmix_box.cuda()

            with torch.no_grad():
                with torch.autocast('cuda', enabled=use_amp):
                    pred_u_w = model_ema(img_u_w)
                conf_u_w = pred_u_w.float().softmax(dim=1).amax(dim=1)
                mask_u_w = pred_u_w.argmax(dim=1)
                if vlm_purify is not None:
                    vlm_type = cfg.get('vlm_type')
                    if vlm_type in ['qwen_vl']:
                        if cfg.get('use_vlm_on_mismatch', True):
                            conf_u_w, mask_u_w = vlm_purify.get_qwen_purify(img_u_w, mask_u_w, conf_u_w)
                        else:
                            conf_u_w = vlm_purify.get_qwen_purify(img_u_w, mask_u_w, conf_u_w)
                valid = ignore_mask != 255
                accepted = valid & (conf_u_w >= cfg['conf_thresh'])
                if ceer_active:
                    weights, alternatives = refine_boundary_targets(
                        img_u_w, mask_u_w, conf_u_w, ignore_mask, cfg['nclass'], cfg['conf_thresh'],
                    )
                    repaired = alternatives != mask_u_w
                    ceer_counts += torch.stack((
                        valid.sum(),
                        (accepted & (weights == 0)).sum(),
                        (weights == 0.25).sum(),
                        repaired.sum(),
                        ((weights == 0.5) & ~repaired).sum(),
                        weights.sum(dtype=torch.float64),
                    ))
                else:
                    weights = accepted
            img_u_s[cutmix_box.unsqueeze(1).expand(img_u_s.shape) == 1] = img_u_s.flip(0)[
                cutmix_box.unsqueeze(1).expand(img_u_s.shape) == 1]

            num_lb, num_ulb = img_x.shape[0], img_u_s.shape[0]
            with torch.autocast('cuda', enabled=use_amp):
                pred_x, pred_u_s = model(torch.cat((img_x, img_u_s))).split([num_lb, num_ulb])

            mix = cutmix_box == 1
            labels_mixed = torch.where(mix, mask_u_w.flip(0), mask_u_w)
            weights_mixed = torch.where(mix, weights.flip(0), weights)
            valid_mixed = torch.where(mix, valid.flip(0), valid)
            loss_x = criterion_l(pred_x.float(), mask_x)
            if ceer_active:
                alternatives_mixed = torch.where(mix, alternatives.flip(0), alternatives)
                log_probs = pred_u_s.float().log_softmax(dim=1)
                original_loss = -log_probs.gather(1, labels_mixed.unsqueeze(1)).squeeze(1)
                alternate_loss = -log_probs.gather(1, alternatives_mixed.unsqueeze(1)).squeeze(1)
                loss_u_s = torch.lerp(original_loss, alternate_loss, 0.7)
            else:
                loss_u_s = criterion_u(pred_u_s.float(), labels_mixed)
            loss_u_s = (loss_u_s * weights_mixed).sum() / valid_mixed.sum().clamp_min(1)

            loss = (loss_x + loss_u_s) / 2.0

            torch.distributed.barrier()

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss.update(loss.item())
            total_loss_x.update(loss_x.item())
            total_loss_s.update(loss_u_s.item())
            mask_ratio = ((weights > 0).sum() / valid.sum().clamp_min(1)).item()
            total_mask_ratio.update(mask_ratio)

            _iter_end.record()
            torch.cuda.synchronize()
            _iter_ms = _iter_start.elapsed_time(_iter_end)  # ms/iter
            _imgs_iter = cfg['batch_size'] * world_size * 2  # labeled + unlabeled
            _throughput = _imgs_iter / (_iter_ms / 1000.0)  # images/s
            total_throughput.update(_throughput)

            iters = epoch * len(trainloader_u) + i
            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * cfg['lr_multi']

            ema_ratio = min(1 - 1 / (iters + 1), 0.996)

            for param, param_ema in zip(model.parameters(), model_ema.parameters()):
                param_ema.copy_(param_ema * ema_ratio + param.detach() * (1 - ema_ratio))
            for buffer, buffer_ema in zip(model.buffers(), model_ema.buffers()):
                buffer_ema.copy_(buffer_ema * ema_ratio + buffer.detach() * (1 - ema_ratio))

            if rank == 0:
                writer.add_scalar('train/loss_all', loss.item(), iters)
                writer.add_scalar('train/loss_x', loss_x.item(), iters)
                writer.add_scalar('train/loss_s', loss_u_s.item(), iters)
                writer.add_scalar('train/mask_ratio', mask_ratio, iters)

            if (i % max(1, len(trainloader_u) // 8) == 0) and (rank == 0):
                logger.info(
                    'Iters: {:}, LR: {:.7f}, Total loss: {:.3f}, Loss x: {:.3f}, '
                    'Loss s: {:.3f}, Mask ratio: {:.3f}, Throughput: {:.1f} img/s'.format(
                        i, optimizer.param_groups[0]['lr'],
                        total_loss.avg, total_loss_x.avg,
                        total_loss_s.avg, total_mask_ratio.avg,
                        total_throughput.avg
                    )
                )

        eval_mode = 'sliding_window' if cfg['dataset'] == '-' else 'original'
        mIoU, iou_class, boundary_iou = evaluate(model, valloader, eval_mode, cfg, multiplier=14)
        mIoU_ema, iou_class_ema, boundary_iou_ema = evaluate(model_ema, valloader, eval_mode, cfg, multiplier=14)
        if ceer_active:
            torch.distributed.all_reduce(ceer_counts)
            if rank == 0:
                rates = (ceer_counts[1:] / ceer_counts[0].clamp_min(1)).tolist()
                for name, rate in zip(('filtered', 'downweighted', 'repaired', 'recovered', 'weight_ratio'), rates):
                    writer.add_scalar(f'ceer/{name}', rate, epoch)
                logger.info('[CEE-R] Filtered %.3f%%, downweighted %.3f%%, repaired %.3f%%, '
                            'recovered %.3f%%, effective weight %.3f%%', *(100 * rate for rate in rates))
        if rank == 0:
            logger.info(
                '[Epoch {:}] Avg Training Throughput (FPS): {:.1f} img/s'.format(
                    epoch, total_throughput.avg
                )
            )
        if rank == 0:
            for (cls_idx, iou) in enumerate(iou_class):
                logger.info('***** Evaluation ***** >>>> Class [{:} {:}] IoU: {:.2f}, '
                            'EMA: {:.2f}'.format(cls_idx, CLASSES[cfg['dataset']][cls_idx], iou,
                                                 iou_class_ema[cls_idx]))
            logger.info(
                '***** Evaluation {} ***** >>>> MeanIoU: {:.2f}, EMA: {:.2f}\n'.format(eval_mode, mIoU, mIoU_ema))

            writer.add_scalar('eval/mIoU', mIoU, epoch)
            writer.add_scalar('eval/mIoU_ema', mIoU_ema, epoch)
            if boundary_iou is not None:
                foreground = iou_class[:-1].mean()
                foreground_ema = iou_class_ema[:-1].mean()
                logger.info('***** Evaluation ***** >>>> mIoU-5: %.2f, EMA: %.2f',
                            foreground, foreground_ema)
                writer.add_scalar('eval/mIoU-5', foreground, epoch)
                writer.add_scalar('eval/mIoU-5_ema', foreground_ema, epoch)
                for cls, name in enumerate(CLASSES[cfg['dataset']]):
                    logger.info('***** Evaluation ***** >>>> Class [%s] Boundary IoU: %.2f, EMA: %.2f',
                                name, boundary_iou[cls], boundary_iou_ema[cls])
                    writer.add_scalar(f'eval/{name}_BoundaryIoU', boundary_iou[cls], epoch)
                    writer.add_scalar(f'eval/{name}_BoundaryIoU_ema', boundary_iou_ema[cls], epoch)
            for i, iou in enumerate(iou_class):
                writer.add_scalar('eval/%s_IoU' % (CLASSES[cfg['dataset']][i]), iou, epoch)
                writer.add_scalar('eval/%s_IoU_ema' % (CLASSES[cfg['dataset']][i]), iou_class_ema[i], epoch)

        is_best = mIoU >= previous_best

        previous_best = max(mIoU, previous_best)
        previous_best_ema = max(mIoU_ema, previous_best_ema)
        if mIoU == previous_best:
            best_epoch = epoch
        if mIoU_ema == previous_best_ema:
            best_epoch_ema = epoch

        if rank == 0:
            checkpoint = {
                'model': model.state_dict(),
                'model_ema': model_ema.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'previous_best': previous_best,
                'previous_best_ema': previous_best_ema,
                'best_epoch': best_epoch,
                'best_epoch_ema': best_epoch_ema
            }
            if use_amp:
                checkpoint['scaler'] = scaler.state_dict()
            torch.save(checkpoint, os.path.join(args.save_path, 'latest.pth'))
            if is_best:
                torch.save(checkpoint, os.path.join(args.save_path, 'best.pth'))


if __name__ == '__main__':
    main()
