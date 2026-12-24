import argparse
from copy import deepcopy
import hashlib
import logging
import os
import pprint
import random
import subprocess
import time
from pathlib import Path

import numpy as np

import torch
from torch import nn
import torch.backends.cudnn as cudnn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from dataset.semi import SemiDataset
from model.semseg.dpt import DPT, DPT_CONFIGS
from model.semseg.vlm_pp import QwenVLPurifiedSemi
from evaluation import evaluate
from util.ablation import cosine_ramp, cutmix, masked_strong_loss, purification_counts, report_iou
from util.classes import CLASSES
from util.ohem import ProbOhemCrossEntropy2d
from util.text_prototypes import prototype_matrix, semantic_targets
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
parser.add_argument('--ablation-config', action='append', default=[], help='YAML overrides applied in order')
parser.add_argument('--text-prototypes', help='Offline CLIP prototype artifact')
parser.add_argument('--val-id-path', help='Override the validation split')
parser.add_argument('--seed', type=int, default=0)


def get_vlm_purify(cfg, model, model_ema):
    vlm_type = cfg.get('vlm_type')
    class_names = CLASSES[cfg['dataset']]

    if vlm_type == 'qwen_vl':
        return QwenVLPurifiedSemi(cfg, model, model_ema, class_names)
    elif vlm_type == 'none':
        return None
    else:
        raise ValueError(f"Unknown VLM type: {vlm_type}. "
                         f"Supported: 'qwen_vl', 'none'")

def main():
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    for override in args.ablation_config:
        cfg.update(yaml.safe_load(Path(override).read_text()))
    ablation = cfg.get('ablation') is not None
    strong_views = cfg.get('strong_views', 1)
    comp_drop = cfg.get('comp_drop', False)
    soft_peak = cfg.get('soft_weight', 0.0)
    semantic_mode = cfg.get('semantic_mode')
    semantic_unlabeled = cfg.get('semantic_unlabeled', False)
    semantic_weight = cfg.get('semantic_weight', 0.1)
    if semantic_mode and cfg['lock_backbone']:
        raise ValueError('Semantic ablations require a trainable visual backbone')
    if semantic_unlabeled and not semantic_mode:
        raise ValueError('Unlabeled auxiliary supervision requires a semantic head')
    if semantic_mode and args.text_prototypes:
        cfg['prototype_sha256'] = hashlib.sha256(Path(args.text_prototypes).read_bytes()).hexdigest()
    use_cutmix = cfg.get('cutmix', cfg['batch_size'] > 1)
    if ablation and (strong_views not in (1, 2) or (strong_views == 1 and (comp_drop or soft_peak))):
        raise ValueError('comp_drop and soft consistency require two strong views')
    if ablation and use_cutmix and cfg['batch_size'] < 2:
        raise ValueError('Disable CutMix for all groups when the per-device batch size is one')
    if ablation:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)


    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    if rank == 0:
        all_args = {**cfg, **vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))

        writer = SummaryWriter(args.save_path)

        os.makedirs(args.save_path, exist_ok=True)
        if ablation:
            split_paths = [args.labeled_id_path, args.unlabeled_id_path,
                           args.val_id_path or f"splits/{cfg['dataset']}/val.txt"]
            split_hashes = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in split_paths}
            manifest = {'config': cfg, 'seed': args.seed, 'world_size': world_size, 'splits': split_hashes}
            manifest_path = Path(args.save_path) / 'ablation.yaml'
            if manifest_path.exists():
                previous = yaml.safe_load(manifest_path.read_text())
                if any(previous[key] != value for key, value in manifest.items()):
                    raise ValueError('Experiment directory already contains a different configuration or split')
            else:
                version = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
                manifest['git_head'] = version.stdout.strip()
                manifest_path.write_text(yaml.safe_dump(manifest))


    cudnn.enabled = True
    cudnn.benchmark = True

    model = DPT(nclass=cfg['nclass'], **DPT_CONFIGS[cfg['backbone'].split('_')[-1]])

    state_dict = torch.load(f'./pretrained/{cfg["backbone"]}.pth')
    model.backbone.load_state_dict(state_dict)
    if semantic_mode:
        prototypes = prototype_matrix(cfg['dataset'], semantic_mode, cfg.get('text_dim', 512),
                                      args.seed, args.text_prototypes)
        model.enable_semantic_head(prototypes, learnable=semantic_mode == 'learnable',
                                   scale=cfg.get('text_scale', 10.0))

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

    if rank == 0:
        logger.info('Total params: {:.1f}M'.format(count_params(model)))
        logger.info('Encoder params: {:.1f}M'.format(count_params(model.backbone)))
        logger.info('Decoder params: {:.1f}M\n'.format(count_params(model.head)))

        if not ablation:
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

    trainset_u = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'train_u', cfg['crop_size'], args.unlabeled_id_path
    )
    trainset_l = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'train_l', cfg['crop_size'], args.labeled_id_path, nsample=len(trainset_u.ids)
    )
    valset = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'val', id_path=args.val_id_path
    )

    trainsampler_l = torch.utils.data.distributed.DistributedSampler(trainset_l, seed=args.seed)
    trainloader_l = DataLoader(
        trainset_l, batch_size=cfg['batch_size'], pin_memory=True, num_workers=4, drop_last=True, sampler=trainsampler_l
    )

    trainsampler_u = torch.utils.data.distributed.DistributedSampler(trainset_u, seed=args.seed)
    trainloader_u = DataLoader(
        trainset_u, batch_size=cfg['batch_size'], pin_memory=True, num_workers=4, drop_last=True, sampler=trainsampler_u
    )

    valsampler = torch.utils.data.distributed.DistributedSampler(valset)
    valloader = DataLoader(
        valset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False, sampler=valsampler
    )

    total_iters = len(trainloader_u) * cfg['epochs']
    if total_iters == 0:
        raise ValueError('The training split must provide at least one full batch per rank')
    primary_history, primary_history_ema = [], []
    previous_best, previous_best_ema = 0.0, 0.0
    best_epoch, best_epoch_ema = 0, 0
    epoch = -1

    if os.path.exists(os.path.join(args.save_path, 'latest.pth')):
        checkpoint = torch.load(os.path.join(args.save_path, 'latest.pth'), weights_only=False)
        model.load_state_dict(checkpoint['model'])
        model_ema.load_state_dict(checkpoint['model_ema'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        epoch = checkpoint['epoch']
        previous_best = checkpoint['previous_best']
        previous_best_ema = checkpoint['previous_best_ema']
        best_epoch = checkpoint['best_epoch']
        best_epoch_ema = checkpoint['best_epoch_ema']
        primary_history = checkpoint.get('primary_history', [])
        primary_history_ema = checkpoint.get('primary_history_ema', [])

        if rank == 0:
            logger.info('************ Load from checkpoint at epoch %i\n' % epoch)

    vlm_purify = None
    if cfg.get('use_vlm_pp', True):
        vlm_purify = get_vlm_purify(cfg, model, model_ema)

    for epoch in range(epoch + 1, cfg['epochs']):
        if ablation:
            epoch_seed = args.seed + epoch * world_size + rank
            torch.manual_seed(epoch_seed)
            random.seed(epoch_seed)
            np.random.seed(epoch_seed)
            torch.cuda.reset_peak_memory_stats()
            epoch_start = time.perf_counter()
        if rank == 0:
            logger.info('===========> Epoch: {:}, Previous best: {:.2f} @epoch-{:}, '
                        'EMA: {:.2f} @epoch-{:}'.format(epoch, previous_best, best_epoch, previous_best_ema,
                                                        best_epoch_ema))

        total_loss = AverageMeter()
        total_loss_x = AverageMeter()
        total_loss_s = AverageMeter()
        total_mask_ratio = AverageMeter()
        total_throughput = AverageMeter()
        total_step_ms = AverageMeter()

        trainloader_l.sampler.set_epoch(epoch)
        trainloader_u.sampler.set_epoch(epoch)

        loader = zip(trainloader_l, trainloader_u)

        model.train()

        for i, ((img_x, mask_x), (img_u_w, img_u_s1, img_u_s2, ignore_mask, box1, box2)) in enumerate(loader):
            iters = epoch * len(trainloader_u) + i
            iter_start = torch.cuda.Event(enable_timing=True)
            iter_end = torch.cuda.Event(enable_timing=True)
            iter_start.record()

            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_u_w = img_u_w.cuda()
            valid = ignore_mask.cuda() != 255
            views = (img_u_s1, img_u_s2)[:strong_views]
            boxes = [box.cuda().bool() for box in (box1, box2)[:strong_views]]
            if ablation and not use_cutmix:
                boxes = [torch.zeros_like(box) for box in boxes]

            with torch.no_grad():
                teacher_probs = model_ema(img_u_w).float().softmax(dim=1)
                original_conf, original_labels = teacher_probs.max(dim=1)
                confidence, labels = original_conf, original_labels
                if vlm_purify is not None:
                    refined = vlm_purify.get_qwen_purify(img_u_w, labels, confidence)
                    if cfg.get('use_vlm_on_mismatch', True):
                        confidence, labels = refined
                    else:
                        confidence = refined

            strong_inputs = [cutmix(view.cuda(), box) for view, box in zip(views, boxes)]
            aux_x = None
            aux_strong = ()
            if strong_views == 1:
                aux_samples = len(img_x) + (len(img_u_w) if semantic_unlabeled else 0) if semantic_mode else 0
                output = model(torch.cat((img_x, strong_inputs[0])), aux_samples=aux_samples)
                if semantic_mode:
                    output, auxiliary = output
                    aux_x = auxiliary[:len(img_x)]
                    if semantic_unlabeled:
                        aux_strong = (auxiliary[len(img_x):],)
                pred_x, pred_s = output.split([len(img_x), len(img_u_w)])
                predictions = (pred_s,)
            else:
                labeled, strong = model(
                    img_x, strong_batch=torch.cat(strong_inputs), comp_drop=comp_drop,
                    aux_samples=len(img_x) if semantic_mode else 0, strong_aux=semantic_unlabeled
                )
                pred_x, aux_x = labeled if semantic_mode else (labeled, None)
                if semantic_unlabeled:
                    strong, auxiliary = strong
                    aux_strong = auxiliary.chunk(2)
                predictions = strong.chunk(2)

            if ablation and cfg['criterion']['name'] == 'CELoss':
                loss_x = nn.functional.cross_entropy(
                    pred_x, mask_x, reduction='sum', **cfg['criterion']['kwargs']
                ) / (mask_x != cfg['criterion']['kwargs']['ignore_index']).sum().clamp_min(1)
            else:
                loss_x = criterion_l(pred_x, mask_x)
            loss_s = []
            loss_soft = []
            soft_pixels = []
            valid_pixels = []
            for pred, box in zip(predictions, boxes):
                mixed_valid = cutmix(valid, box)
                hard, soft, selected = masked_strong_loss(
                    pred, cutmix(labels, box), cutmix(confidence, box), mixed_valid,
                    cfg['conf_thresh'], cutmix(teacher_probs, box) if soft_peak else None
                )
                loss_s.append(hard)
                loss_soft.append(soft)
                soft_pixels.append(selected)
                valid_pixels.append(mixed_valid.sum())
            loss_u_s = torch.stack(loss_s).mean()
            loss = (loss_x + loss_u_s) / 2.0
            if semantic_mode:
                aux_labels = semantic_targets(mask_x, cfg['dataset'])
                aux_loss_x = nn.functional.cross_entropy(aux_x, aux_labels, reduction='sum', ignore_index=255)
                aux_loss_x = aux_loss_x / (aux_labels != 255).sum().clamp_min(1)
                loss = loss + semantic_weight * aux_loss_x
                if semantic_unlabeled:
                    semantic_losses = []
                    weak_labels = semantic_targets(original_labels, cfg['dataset'])
                    for aux, box in zip(aux_strong, boxes):
                        labels_mix = cutmix(weak_labels, box)
                        selected = cutmix(valid & (original_conf >= cfg['conf_thresh']), box)
                        ce = nn.functional.cross_entropy(aux, labels_mix, reduction='none', ignore_index=255)
                        semantic_losses.append((ce * selected).sum() / cutmix(valid, box).sum().clamp_min(1))
                    aux_loss_u = torch.stack(semantic_losses).mean()
                    loss = loss + semantic_weight * aux_loss_u

            weight = cosine_ramp(iters, total_iters, soft_peak)
            if soft_peak:
                loss = loss + weight * torch.stack(loss_soft).mean()

            torch.distributed.barrier()

            optimizer.zero_grad()
            loss.backward()
            if soft_peak and rank == 0:
                shared_grad = model.module.backbone.norm.weight.grad
                writer.add_scalar('train/shared_grad_norm', shared_grad.norm().item(), iters)
            if semantic_mode and rank == 0:
                projection_grad = model.module.semantic_head.projection.weight.grad
                writer.add_scalar('train/semantic_projection_grad_norm', projection_grad.norm().item(), iters)
                writer.add_scalar('train/semantic_labeled_loss', aux_loss_x.item(), iters)
                if semantic_unlabeled:
                    writer.add_scalar('train/semantic_unlabeled_loss', aux_loss_u.item(), iters)
            optimizer.step()

            total_loss.update(loss.item())
            total_loss_x.update(loss_x.item())
            total_loss_s.update(loss_u_s.item())
            mask_ratio = (((confidence >= cfg['conf_thresh']) & valid).sum()
                          / valid.sum().clamp_min(1)).item()
            total_mask_ratio.update(mask_ratio)

            iter_end.record()
            torch.cuda.synchronize()
            step_ms = iter_start.elapsed_time(iter_end)
            total_step_ms.update(step_ms)
            throughput = world_size * (len(img_x) + len(img_u_w)) / (step_ms / 1000.0)
            total_throughput.update(throughput)

            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * cfg['lr_multi']

            ema_ratio = min(1 - 1 / (iters + 1), 0.996)

            for param, param_ema in zip(model.parameters(), model_ema.parameters()):
                param_ema.copy_(param_ema * ema_ratio + param.detach() * (1 - ema_ratio))
            for (name, buffer), buffer_ema in zip(model.named_buffers(), model_ema.buffers()):
                if name != 'module.semantic_head.prototypes':
                    buffer_ema.copy_(buffer_ema * ema_ratio + buffer.detach() * (1 - ema_ratio))

            if ablation:
                counts = torch.stack([purification_counts(
                    original_labels, original_conf, labels, confidence, valid, cfg['conf_thresh'], box
                ) for box in boxes])
                cache_counts = vlm_purify.cache_audit if vlm_purify else counts.new_zeros(2)
                totals = torch.cat((counts.flatten(), cache_counts, torch.stack(soft_pixels),
                                    torch.stack(valid_pixels)))
                torch.distributed.all_reduce(totals)
                if rank == 0:
                    for view in range(strong_views):
                        for column, name in enumerate(('changed', 'crossed', 'changed_and_crossed', 'changed_in_loss')):
                            writer.add_scalar(f'purification/view{view+1}/{name}', totals[view * 4 + column].item(), iters)
                        coverage = totals[-2 * strong_views + view] / totals[-strong_views + view].clamp_min(1)
                        writer.add_scalar(f'train/view{view+1}/soft_coverage', coverage.item(), iters)
                    writer.add_scalar('purification/cache_reused', totals[strong_views * 4].item(), iters)
                    writer.add_scalar('purification/cache_misaligned', totals[strong_views * 4 + 1].item(), iters)
                    writer.add_scalar('train/soft_weight', weight, iters)
                    writer.add_scalar('train/soft_loss', torch.stack(loss_soft).mean().item(), iters)

            if rank == 0:
                writer.add_scalar('train/loss_all', loss.item(), iters)
                writer.add_scalar('train/loss_x', loss_x.item(), iters)
                writer.add_scalar('train/loss_s', loss_u_s.item(), iters)
                writer.add_scalar('train/mask_ratio', mask_ratio, iters)

            if (i % max(len(trainloader_u) // 8, 1) == 0) and (rank == 0):
                logger.info(
                    'Iters: {:}, LR: {:.7f}, Total loss: {:.3f}, Loss x: {:.3f}, '
                    'Loss s: {:.3f}, Mask ratio: {:.3f}, Throughput: {:.1f} img/s'.format(
                        i, optimizer.param_groups[0]['lr'],
                        total_loss.avg, total_loss_x.avg,
                        total_loss_s.avg, total_mask_ratio.avg,
                        total_throughput.avg
                    )
                )

        if ablation:
            training_cost = torch.tensor((total_step_ms.avg, time.perf_counter() - epoch_start,
                                          torch.cuda.max_memory_allocated()), device='cuda', dtype=torch.float64)
            torch.distributed.all_reduce(training_cost, op=torch.distributed.ReduceOp.MAX)

        eval_mode = 'sliding_window' if cfg['dataset'] == '-' else 'original'
        results = evaluate(model, valloader, eval_mode, cfg, multiplier=14)
        results_ema = evaluate(model_ema, valloader, eval_mode, cfg, multiplier=14)
        mIoU, iou_class = results[:2]
        mIoU_ema, iou_class_ema = results_ema[:2]
        selection, selection_ema = mIoU, mIoU_ema
        if ablation:
            selection, primary_ious, confusion = results[2]
            selection_ema, primary_ious_ema, confusion_ema = results_ema[2]
            primary_history.append(selection)
            primary_history_ema.append(selection_ema)
            if rank == 0:
                for name, values, ious, overlaps in (
                    ('student', primary_history, primary_ious, confusion),
                    ('ema', primary_history_ema, primary_ious_ema, confusion_ema)
                ):
                    for metric, value in report_iou(values).items():
                        writer.add_scalar(f'primary/{name}/{metric}', value, epoch)
                    for cls, iou in enumerate(ious):
                        writer.add_scalar(f'primary/{name}/class_{cls}_iou', iou, epoch)
                    logger.info('Primary %s %s per-class IoU %s confusion %s',
                                name, report_iou(values), ious.tolist(), overlaps.tolist())
                for name, value in zip(('step_ms', 'epoch_seconds', 'peak_allocated_bytes'), training_cost.tolist()):
                    writer.add_scalar(f'cost/{name}', value, epoch)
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
            for i, iou in enumerate(iou_class):
                writer.add_scalar('eval/%s_IoU' % (CLASSES[cfg['dataset']][i]), iou, epoch)
                writer.add_scalar('eval/%s_IoU_ema' % (CLASSES[cfg['dataset']][i]), iou_class_ema[i], epoch)

        is_best = selection >= previous_best
        is_best_ema = selection_ema >= previous_best_ema
        previous_best = max(selection, previous_best)
        previous_best_ema = max(selection_ema, previous_best_ema)
        if is_best:
            best_epoch = epoch
        if is_best_ema:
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
                'best_epoch_ema': best_epoch_ema,
                'primary_history': primary_history,
                'primary_history_ema': primary_history_ema
            }
            torch.save(checkpoint, os.path.join(args.save_path, 'latest.pth'))
            if is_best:
                torch.save(checkpoint, os.path.join(args.save_path, 'best.pth'))
            if ablation and is_best_ema:
                torch.save(checkpoint, os.path.join(args.save_path, 'best_ema.pth'))

    if rank == 0:
        writer.close()
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
