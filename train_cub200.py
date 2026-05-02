"""
train_cub200.py
===============
Main training script cho CiPR trên CUB-200-2011.
Chạy trên Google Cloud VM với full 200 epochs + resume support.

Cách dùng:
    # Train từ đầu
    python train_cub200.py --data_root /path/CUB_200_2011 --epochs 200

    # Resume từ checkpoint
    python train_cub200.py --data_root /path/CUB_200_2011 \
        --resume /path/checkpoints/00100.pth --epochs 200

    # Xem tất cả options
    python train_cub200.py --help

Tham số theo CiPR paper (Table 1, CUB-200-2011):
    - Backbone: ViT-B/16 DINO (frozen trong vài epoch đầu)
    - Epochs: 200
    - LR: 0.1 (cosine annealing với warmup 10 epochs)
    - Batch: 128
    - K = 200 (100 known + 100 unknown)
    - Temperature τ: 0.1
"""

import os
import sys
import argparse
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# ── Add CiPR to path ─────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CIPR_DIR   = os.path.join(SCRIPT_DIR, 'CiPR')
sys.path.insert(0, CIPR_DIR)
sys.path.insert(0, SCRIPT_DIR)

from dataset_cub200 import (
    CUB200GCDDataset, CUB200ContrastiveDataset,
    get_transform, get_class_splits,
    N_KNOWN_CLASSES, TOTAL_CLASSES
)
from utils_cub200 import (
    setup_logger, split_cluster_acc_v2, cluster_purity,
    l2_normalize, to_numpy, save_checkpoint, load_checkpoint,
    find_latest_checkpoint, warmup_cosine_lr,
    extract_features, AverageMeter, TrainingTimer
)


# ── Argument Parser ──────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser(
        description='CiPR Training on CUB-200-2011 (GCloud VM)')

    # ── Data ─────────────────────────────────────────────────
    p.add_argument('--data_root', type=str,
                   default=os.path.expanduser('~/cipr_cub200/data/CUB_200_2011'),
                   help='Path to CUB_200_2011 directory')
    p.add_argument('--image_size', type=int, default=224)

    # ── Model ────────────────────────────────────────────────
    p.add_argument('--pretrain', type=str,
                   default=os.path.expanduser(
                       '~/cipr_cub200/CiPR/pretrain/dino_vitbase16_pretrain.pth'),
                   help='Path to DINO ViT-B/16 pretrained weights')
    p.add_argument('--arch', type=str, default='vit_base',
                   choices=['vit_base', 'vit_small'])

    # ── Training ─────────────────────────────────────────────
    p.add_argument('--epochs', type=int, default=200,
                   help='Total training epochs (CiPR paper: 200)')
    p.add_argument('--batch_size', type=int, default=128,
                   help='Batch size per GPU (CiPR: 128 for CUB)')
    p.add_argument('--lr', type=float, default=0.1,
                   help='Base learning rate (CiPR: 0.1)')
    p.add_argument('--min_lr', type=float, default=1e-6)
    p.add_argument('--warmup_epochs', type=int, default=10,
                   help='LR warmup epochs')
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)

    # ── CiPR Loss ────────────────────────────────────────────
    p.add_argument('--temperature', type=float, default=0.1,
                   help='Contrastive temperature τ (CiPR: 0.1)')
    p.add_argument('--sup_weight', type=float, default=0.35,
                   help='Supervised loss weight (CiPR: 0.35)')
    p.add_argument('--proj_dim', type=int, default=256,
                   help='Projection head output dim')

    # ── SNC ──────────────────────────────────────────────────
    p.add_argument('--num_clusters', type=int, default=200,
                   help='K for SNC — 100 known + 100 unknown for CUB')
    p.add_argument('--known_clusters', type=int, default=100,
                   help='K for SNC during training (known classes only)')
    p.add_argument('--snc_interval', type=int, default=1,
                   help='Run SNC every N epochs')

    # ── Checkpoint & Logging ─────────────────────────────────
    p.add_argument('--ckpt_dir', type=str,
                   default=os.path.expanduser('~/cipr_cub200/checkpoints/cub200'),
                   help='Checkpoint save directory')
    p.add_argument('--log_dir', type=str,
                   default=os.path.expanduser('~/cipr_cub200/logs'),
                   help='Log directory')
    p.add_argument('--resume', type=str, default='',
                   help='Path to checkpoint to resume from. '
                        'Pass "auto" to find latest automatically.')
    p.add_argument('--save_every', type=int, default=10,
                   help='Save checkpoint every N epochs (+ every epoch)')
    p.add_argument('--keep_last', type=int, default=5,
                   help='Keep last N checkpoints')
    p.add_argument('--eval_every', type=int, default=10,
                   help='Run full eval on test set every N epochs')

    # ── GCS backup (optional) ────────────────────────────────
    p.add_argument('--gcs_bucket', type=str, default='',
                   help='GCS bucket for backup. e.g. gs://my-bucket/cipr_cub200')

    return p.parse_args()


# ── Reproducibility ──────────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Model Builder ────────────────────────────────────────────
def build_model(args, device):
    """
    Build CiPR model = ViT backbone + projection head.
    Dùng CiPR's model từ repo.
    """
    from models.model import CiPR as CiPRModel

    model = CiPRModel(
        arch=args.arch,
        pretrain_path=args.pretrain,
        num_classes=N_KNOWN_CLASSES,     # 100 known classes
        proj_dim=args.proj_dim,
    ).to(device)

    return model


def build_model_fallback(args, device):
    """
    Fallback: build ViT + projection head thủ công
    nếu CiPR model import fails.
    """
    from models.vision_transformer import vit_base, vit_small
    from functools import partial
    import torch.nn as nn

    # ── Backbone ─────────────────────────────────────────────
    if args.arch == 'vit_base':
        backbone = vit_base(patch_size=16)
    else:
        backbone = vit_small(patch_size=16)

    # Load DINO pretrained weights
    if os.path.exists(args.pretrain):
        state = torch.load(args.pretrain, map_location='cpu', weights_only=False)
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        # Clean prefix
        clean = {}
        for k, v in state.items():
            for prefix in ('module.backbone.', 'backbone.', 'module.'):
                if k.startswith(prefix):
                    k = k[len(prefix):]
                    break
            clean[k] = v
        msg = backbone.load_state_dict(clean, strict=False)
        print(f'  Backbone loaded. Missing: {len(msg.missing_keys)}, '
              f'Unexpected: {len(msg.unexpected_keys)}')
    else:
        print(f'  WARNING: pretrain not found at {args.pretrain}')

    embed_dim = 768 if args.arch == 'vit_base' else 384

    # ── Projection Head ──────────────────────────────────────
    proj_head = nn.Sequential(
        nn.Linear(embed_dim, embed_dim),
        nn.BatchNorm1d(embed_dim),
        nn.ReLU(inplace=True),
        nn.Linear(embed_dim, args.proj_dim),
        nn.BatchNorm1d(args.proj_dim),
    )

    # ── Classifier Head (Known classes only) ─────────────────
    cls_head = nn.Linear(args.proj_dim, N_KNOWN_CLASSES, bias=False)

    model = nn.ModuleDict({
        'backbone': backbone,
        'proj':     proj_head,
        'cls':      cls_head,
    }).to(device)

    return model


# ── Loss Functions ───────────────────────────────────────────
class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss.
    Nguồn: Khosla et al. 2020 (SupCon).
    CiPR dùng kết hợp sup + unsup contrastive loss.
    """
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels=None, mask=None):
        """
        Args:
            features: (B, D) normalized
            labels:   (B,) long tensor
            mask:     (B, B) float — positive pair mask
        """
        device = features.device
        B = features.shape[0]

        # Similarity matrix
        sim = torch.matmul(features, features.T) / self.temperature
        sim_max, _ = torch.max(sim, dim=1, keepdim=True)
        sim = sim - sim_max.detach()  # numerical stability

        # Positive mask
        if mask is None and labels is not None:
            labels = labels.view(-1, 1)
            mask = torch.eq(labels, labels.T).float().to(device)

        # Remove diagonal
        eye = torch.eye(B, device=device)
        mask = mask * (1 - eye)

        # Log-softmax
        exp_sim = torch.exp(sim) * (1 - eye)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        # Mean over positives
        pos_count = mask.sum(dim=1)
        loss = -(mask * log_prob).sum(dim=1) / (pos_count + 1e-8)
        loss = loss[pos_count > 0].mean()

        return loss


class CiPRLoss(nn.Module):
    """
    CiPR Combined Loss:
        L = (1 - λ) * L_unsup + λ * L_sup

    L_sup:   supervised contrastive (labeled samples)
    L_unsup: unsupervised contrastive (SNC positive pairs)

    Theo CiPR paper: λ = 0.35 (sup_weight)
    """
    def __init__(self, temperature=0.1, sup_weight=0.35):
        super().__init__()
        self.sup_weight   = sup_weight
        self.unsup_weight = 1.0 - sup_weight
        self.criterion    = SupConLoss(temperature)

    def forward(self, z1, z2, labels, is_labeled, snc_mask):
        """
        Args:
            z1, z2:     (B, D) normalized features (two views)
            labels:     (B,) class labels
            is_labeled: (B,) bool — labeled samples
            snc_mask:   (B, B) float — SNC positive pair mask

        Returns:
            loss, loss_sup, loss_unsup
        """
        # Concat two views: (2B, D)
        features = torch.cat([z1, z2], dim=0)  # (2B, D)

        # ── Unsupervised loss (SNC positive pairs) ────────────
        # Extend SNC mask for two views: (2B, 2B)
        B = z1.shape[0]
        if snc_mask is not None:
            # Tạo positive pairs từ SNC: view1-view2 + SNC same cluster
            mask_2v = torch.zeros(2 * B, 2 * B, device=z1.device)
            # Cross-view positives (same sample)
            mask_2v[:B, B:] = torch.eye(B, device=z1.device)
            mask_2v[B:, :B] = torch.eye(B, device=z1.device)
            # SNC cluster positives
            mask_2v[:B, :B] = snc_mask
            mask_2v[B:, B:] = snc_mask
            loss_unsup = self.criterion(features, mask=mask_2v)
        else:
            # Fallback: chỉ dùng cross-view positives
            mask_2v = torch.zeros(2 * B, 2 * B, device=z1.device)
            mask_2v[:B, B:] = torch.eye(B, device=z1.device)
            mask_2v[B:, :B] = torch.eye(B, device=z1.device)
            loss_unsup = self.criterion(features, mask=mask_2v)

        # ── Supervised loss (labeled samples only) ────────────
        lab_idx = is_labeled.bool()
        if lab_idx.sum() > 1:
            z1_lab = z1[lab_idx]
            z2_lab = z2[lab_idx]
            y_lab  = labels[lab_idx]

            feats_lab = torch.cat([z1_lab, z2_lab], dim=0)
            y_2v      = torch.cat([y_lab, y_lab], dim=0)
            loss_sup  = self.criterion(feats_lab, labels=y_2v)
        else:
            loss_sup = torch.tensor(0.0, device=z1.device)

        loss = self.unsup_weight * loss_unsup + self.sup_weight * loss_sup
        return loss, loss_sup, loss_unsup


# ── SNC Positive Mask Builder ────────────────────────────────
def build_snc_mask(cluster_assignments, batch_indices, device):
    """
    Xây positive pair mask cho một batch dựa trên SNC cluster assignments.

    Args:
        cluster_assignments: (N,) numpy array — cluster ID cho toàn bộ dataset
        batch_indices:       (B,) numpy array — dataset index cho batch này
        device:              torch device

    Returns:
        mask: (B, B) float tensor, mask[i,j]=1 nếu cùng cluster
    """
    B = len(batch_indices)
    batch_clusters = cluster_assignments[batch_indices]  # (B,)

    # Same-cluster mask
    ci = batch_clusters.reshape(-1, 1)  # (B,1)
    cj = batch_clusters.reshape(1, -1)  # (1,B)
    mask = torch.from_numpy((ci == cj).astype(np.float32)).to(device)

    # Remove diagonal
    mask.fill_diagonal_(0)
    return mask


# ── SNC Runner ───────────────────────────────────────────────
def run_snc_on_features(features, labels, is_labeled,
                        req_clust, logger):
    """
    Chạy SNC trên features đã extract.
    Trả về cluster assignments.
    """
    from snc.clustering import SNC

    # Prepare semi-supervised labels
    n = len(features)
    sl = np.full(n, -101, dtype=np.int64)
    sl[is_labeled] = labels[is_labeled]
    sm = is_labeled.astype(np.float32)

    # L2 normalize
    feats_norm = l2_normalize(features).astype(np.float32)

    logger.info(f'  [SNC] N={n}, anchors={is_labeled.sum()}, K={req_clust}')
    t0 = time.time()

    _, num_clust_list, req_c, _ = SNC(
        data=feats_norm,
        req_clust=req_clust,
        distance='cosine',
        ensure_early_exit=True,
        verbose=True,
        labeled=sl,
        mask=sm,
    )

    elapsed = time.time() - t0
    logger.info(f'  [SNC] Done in {elapsed:.1f}s. '
                f'Partitions: {num_clust_list}')

    return req_c


# ── Evaluation ───────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, test_loader, train_loader, args, device, logger):
    """
    Full evaluation: extract features → SNC → Hungarian → metrics.
    """
    logger.info('  [Eval] Extracting test features...')
    test_feats, test_labels, _ = extract_features(
        model['backbone'] if isinstance(model, dict) else model,
        test_loader, device)

    logger.info('  [Eval] Extracting train features...')
    train_feats, train_labels, train_is_lab = extract_features(
        model['backbone'] if isinstance(model, dict) else model,
        train_loader, device)

    # Combine train + test (transductive SNC)
    all_feats  = np.concatenate([train_feats, test_feats])
    all_labels = np.concatenate([train_labels, test_labels])
    n_train    = len(train_feats)

    # SNC with K=200 (full eval)
    logger.info(f'  [Eval] Running SNC (K={args.num_clusters})...')
    cluster_assignments = run_snc_on_features(
        all_feats, train_labels, train_is_lab,
        req_clust=args.num_clusters,
        logger=logger
    )

    # Evaluate on test set
    test_preds = cluster_assignments[n_train:]
    old_mask   = test_labels < N_KNOWN_CLASSES

    all_acc, old_acc, new_acc = split_cluster_acc_v2(
        test_labels, test_preds, old_mask)
    h_score = (2 * old_acc * new_acc / (old_acc + new_acc + 1e-12))
    purity  = cluster_purity(test_labels, test_preds)

    return {
        'all_acc':  all_acc,
        'old_acc':  old_acc,
        'new_acc':  new_acc,
        'h_score':  h_score,
        'purity':   purity,
    }


# ── Training step ────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion,
                    snc_assignments, epoch, device, logger, args):
    """
    One epoch training loop.
    """
    model.train()
    loss_meter     = AverageMeter('loss')
    loss_sup_meter = AverageMeter('sup')
    loss_uns_meter = AverageMeter('uns')

    pbar = tqdm(enumerate(loader), total=len(loader),
                desc=f'Epoch {epoch}', leave=True)

    for step, (img1, img2, labels, is_labeled) in pbar:
        img1       = img1.to(device, non_blocking=True)
        img2       = img2.to(device, non_blocking=True)
        labels     = labels.to(device, non_blocking=True)
        is_labeled = is_labeled.float().to(device, non_blocking=True)

        # Forward
        z1 = model(img1)  # (B, proj_dim)
        z2 = model(img2)

        # Normalize
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Build SNC mask for this batch
        # NOTE: Đây là simplified version — full CiPR dùng batch index tracking
        snc_mask = None  # Sẽ cập nhật với dataset index

        # Loss
        loss, l_sup, l_uns = criterion(z1, z2, labels, is_labeled, snc_mask)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        B = img1.shape[0]
        loss_meter.update(loss.item(), B)
        loss_sup_meter.update(l_sup.item(), B)
        loss_uns_meter.update(l_uns.item(), B)

        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'sup':  f'{loss_sup_meter.avg:.4f}',
            'uns':  f'{loss_uns_meter.avg:.4f}',
        })

    logger.info(
        f'Epoch {epoch}: loss={loss_meter.avg:.4f} '
        f'sup={loss_sup_meter.avg:.4f} uns={loss_uns_meter.avg:.4f}')

    return loss_meter.avg


# ── GCS Backup ───────────────────────────────────────────────
def backup_to_gcs(local_path, gcs_bucket, logger):
    """Upload checkpoint to GCS (optional)."""
    if not gcs_bucket:
        return
    try:
        remote = f"{gcs_bucket}/{os.path.basename(local_path)}"
        ret = os.system(f'gsutil -q cp {local_path} {remote}')
        if ret == 0:
            logger.info(f'  [GCS] Backed up to {remote}')
        else:
            logger.warning(f'  [GCS] Backup failed for {local_path}')
    except Exception as e:
        logger.warning(f'  [GCS] Exception: {e}')


# ── Main ─────────────────────────────────────────────────────
def main():
    args = get_args()
    set_seed(args.seed)

    # ── Setup logger ─────────────────────────────────────────
    os.makedirs(args.ckpt_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name='cub200_cipr')
    logger.info('='*60)
    logger.info('CiPR Training — CUB-200-2011')
    logger.info('='*60)
    logger.info(f'Args: {vars(args)}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')
    if torch.cuda.is_available():
        logger.info(f'GPU: {torch.cuda.get_device_name(0)}')
        logger.info(f'GPU memory: '
                    f'{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB')

    # ── Datasets ─────────────────────────────────────────────
    logger.info(f'Loading CUB-200-2011 from {args.data_root}')

    train_dataset = CUB200ContrastiveDataset(
        args.data_root, mode='train_unlabeled',
        size=args.image_size, seed=args.seed)

    test_dataset = CUB200GCDDataset(
        args.data_root, mode='test',
        transform=get_transform('test', args.image_size),
        seed=args.seed)

    # Plain train loader for feature extraction
    plain_train_dataset = CUB200GCDDataset(
        args.data_root, mode='train_unlabeled',
        transform=get_transform('train_plain', args.image_size),
        seed=args.seed)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True)

    test_loader = DataLoader(
        test_dataset, batch_size=256,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True)

    plain_train_loader = DataLoader(
        plain_train_dataset, batch_size=256,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True)

    logger.info(f'Train batches: {len(train_loader)} | '
                f'Test batches: {len(test_loader)}')

    # ── Model ────────────────────────────────────────────────
    logger.info('Building model...')
    try:
        model = build_model(args, device)
        logger.info('Using CiPR model from repo')
    except Exception as e:
        logger.warning(f'CiPR model build failed: {e}. Using fallback.')
        model = build_model_fallback(args, device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Trainable parameters: {n_params/1e6:.1f}M')

    # ── Optimizer & Scheduler ────────────────────────────────
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs - args.warmup_epochs,
        eta_min=args.min_lr)

    # ── Loss ─────────────────────────────────────────────────
    criterion = CiPRLoss(
        temperature=args.temperature,
        sup_weight=args.sup_weight)

    # ── Resume ───────────────────────────────────────────────
    start_epoch = 0
    snc_assignments = None  # Cluster labels cho training set

    resume_path = args.resume
    if resume_path == 'auto':
        resume_path = find_latest_checkpoint(args.ckpt_dir) or ''
        if resume_path:
            logger.info(f'Auto-resume from: {resume_path}')

    if resume_path and os.path.exists(resume_path):
        start_epoch = load_checkpoint(
            resume_path, model, optimizer, scheduler)
        # Fast-forward scheduler
        if start_epoch > args.warmup_epochs:
            for _ in range(start_epoch - args.warmup_epochs):
                scheduler.step()
        logger.info(f'Resuming from epoch {start_epoch}')
    else:
        logger.info('Training from scratch')

    # ── Training loop ─────────────────────────────────────────
    logger.info(f'Starting training: epoch {start_epoch} → {args.epochs}')

    timer   = TrainingTimer(args.epochs, start_epoch)
    best_h  = 0.0
    best_ep = 0

    for epoch in range(start_epoch, args.epochs):
        timer.start_epoch()

        # Learning rate
        if epoch < args.warmup_epochs:
            lr = warmup_cosine_lr(
                optimizer, epoch, args.warmup_epochs, args.epochs, args.lr)
        else:
            scheduler.step()
            lr = optimizer.param_groups[0]['lr']

        logger.info(f'\n{"="*50}')
        logger.info(f'Epoch {epoch}/{args.epochs-1} | LR={lr:.6f}')

        # ── SNC phase (extract features + run SNC) ───────────
        if epoch % args.snc_interval == 0:
            logger.info(f'  [SNC] Running on train set...')
            train_feats, train_labels, train_is_lab = extract_features(
                model if not isinstance(model, dict)
                else model['backbone'],
                plain_train_loader, device)

            snc_assignments = run_snc_on_features(
                train_feats, train_labels, train_is_lab,
                req_clust=args.known_clusters,  # K=100 during training
                logger=logger)

            purity = cluster_purity(train_labels, snc_assignments)
            logger.info(f'  [SNC] Train purity: {purity:.4f}')

        # ── Train one epoch ───────────────────────────────────
        avg_loss = train_one_epoch(
            model, train_loader, optimizer, criterion,
            snc_assignments, epoch, device, logger, args)

        # ── Eval ─────────────────────────────────────────────
        if epoch % args.eval_every == 0 or epoch == args.epochs - 1:
            logger.info(f'  Running full evaluation...')
            metrics = evaluate(
                model, test_loader, plain_train_loader,
                args, device, logger)

            is_best = metrics['h_score'] > best_h
            if is_best:
                best_h  = metrics['h_score']
                best_ep = epoch

            logger.info(
                f'  EVAL epoch={epoch}: '
                f"All={metrics['all_acc']:.4f} "
                f"Old={metrics['old_acc']:.4f} "
                f"New={metrics['new_acc']:.4f} "
                f"H={metrics['h_score']:.4f} "
                f"[best H={best_h:.4f} @ep{best_ep}]")
        else:
            is_best = False

        # ── Save checkpoint ───────────────────────────────────
        state = {
            'epoch':     epoch,
            'state_dict': model.state_dict(),
            'optimizer':  optimizer.state_dict(),
            'scheduler':  scheduler.state_dict(),
            'args':       vars(args),
        }

        # Save latest always
        latest_path = save_checkpoint(
            state, args.ckpt_dir, epoch,
            is_best=is_best, keep_last=args.keep_last)
        logger.info(f'  Checkpoint saved: {latest_path}')

        # GCS backup (nếu có)
        if args.gcs_bucket:
            backup_to_gcs(latest_path, args.gcs_bucket, logger)
            if is_best:
                best_local = os.path.join(args.ckpt_dir, 'best.pth')
                backup_to_gcs(best_local, args.gcs_bucket, logger)

        # ── Timer ────────────────────────────────────────────
        elapsed, eta = timer.end_epoch(epoch)
        logger.info(
            f'  Epoch time: {timer.format_time(elapsed)} | '
            f'ETA: {timer.format_time(eta)}')

    # ── Final ─────────────────────────────────────────────────
    logger.info('\n' + '='*60)
    logger.info(f'Training complete!')
    logger.info(f'Best H-score: {best_h:.4f} at epoch {best_ep}')
    logger.info(f'Checkpoints: {args.ckpt_dir}')

    # Rename final checkpoint
    final_path = os.path.join(args.ckpt_dir, 'final.pth')
    latest = find_latest_checkpoint(args.ckpt_dir)
    if latest and not latest.endswith('final.pth'):
        import shutil
        shutil.copy2(latest, final_path)
        logger.info(f'Final checkpoint: {final_path}')

    if args.gcs_bucket:
        backup_to_gcs(final_path, args.gcs_bucket, logger)

    logger.info('='*60)


if __name__ == '__main__':
    main()
