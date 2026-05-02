"""
utils_cub200.py
===============
Metrics, logging, checkpoint utilities cho CiPR CUB-200 training.
"""

import os
import time
import logging
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


# ── Logging setup ────────────────────────────────────────────
def setup_logger(log_dir, name='train'):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s',
                             datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info(f'Log file: {log_file}')
    return logger


# ── Metrics ──────────────────────────────────────────────────
def split_cluster_acc_v2(y_true, y_pred, mask):
    """
    Tính Clustering Accuracy cho All / Old / New.
    Hungarian matching trên toàn bộ rồi tách theo mask.

    Args:
        y_true: ground-truth labels (0-indexed)
        y_pred: cluster assignments
        mask:   boolean, True = Old (Known) class sample

    Returns:
        (all_acc, old_acc, new_acc)
    """
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    assert y_true.shape == y_pred.shape

    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    # Hungarian: maximize → minimize (w.max() - w)
    row_ind, col_ind = linear_sum_assignment(w.max() - w)

    # All ACC
    all_acc = w[row_ind, col_ind].sum() / y_pred.size

    # Old ACC (mask == True)
    old_sum = sum(
        np.sum((y_pred == r) & (y_true == c) & mask)
        for r, c in zip(row_ind, col_ind)
    )
    old_acc = old_sum / mask.sum() if mask.sum() > 0 else 0.0

    # New ACC (mask == False)
    new_sum = sum(
        np.sum((y_pred == r) & (y_true == c) & ~mask)
        for r, c in zip(row_ind, col_ind)
    )
    new_acc = new_sum / (~mask).sum() if (~mask).sum() > 0 else 0.0

    return all_acc, old_acc, new_acc


def cluster_purity(y_true, y_pred):
    """Tính cluster purity trung bình."""
    total = 0
    for cluster_id in np.unique(y_pred):
        idx = y_pred == cluster_id
        if idx.sum() == 0:
            continue
        counts = np.bincount(y_true[idx])
        total += counts.max()
    return total / len(y_true)


def l2_normalize(x):
    """L2 normalize numpy array theo axis=1."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norms + 1e-8)


def to_numpy(tensor):
    """Safe tensor → numpy."""
    if isinstance(tensor, np.ndarray):
        return tensor
    return tensor.detach().cpu().numpy()


# ── Checkpoint ───────────────────────────────────────────────
def save_checkpoint(state, ckpt_dir, epoch, is_best=False, keep_last=5):
    """
    Lưu checkpoint. Tự động xóa các checkpoint cũ (giữ keep_last cái).

    Args:
        state:     dict chứa model state, optimizer state, epoch...
        ckpt_dir:  thư mục lưu
        epoch:     epoch số
        is_best:   nếu True, lưu thêm best.pth
        keep_last: số checkpoint gần nhất cần giữ
    """
    os.makedirs(ckpt_dir, exist_ok=True)

    filename = os.path.join(ckpt_dir, f'{epoch:05d}.pth')
    torch.save(state, filename)

    if is_best:
        best_path = os.path.join(ckpt_dir, 'best.pth')
        torch.save(state, best_path)

    # Xóa checkpoint cũ
    all_ckpts = sorted([
        f for f in os.listdir(ckpt_dir)
        if f.endswith('.pth') and f[0].isdigit()
    ])
    for old in all_ckpts[:-keep_last]:
        try:
            os.remove(os.path.join(ckpt_dir, old))
        except OSError:
            pass

    return filename


def load_checkpoint(ckpt_path, model, optimizer=None, scheduler=None):
    """
    Load checkpoint với resume support.
    Returns start_epoch.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    print(f'==> Loading checkpoint: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    # Load model weights — handle 'module.' prefix từ DataParallel
    state_dict = ckpt.get('state_dict', ckpt.get('model', ckpt))
    new_state = {}
    for k, v in state_dict.items():
        new_k = k.replace('module.', '') if k.startswith('module.') else k
        new_state[new_k] = v

    model.load_state_dict(new_state, strict=False)

    start_epoch = ckpt.get('epoch', 0) + 1

    if optimizer is not None and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])

    if scheduler is not None and 'scheduler' in ckpt:
        scheduler.load_state_dict(ckpt['scheduler'])

    print(f'==> Resumed from epoch {start_epoch - 1}')
    return start_epoch


def find_latest_checkpoint(ckpt_dir):
    """Tìm checkpoint mới nhất trong thư mục."""
    if not os.path.exists(ckpt_dir):
        return None

    ckpts = sorted([
        f for f in os.listdir(ckpt_dir)
        if f.endswith('.pth') and f[0].isdigit()
    ])
    if not ckpts:
        return None

    return os.path.join(ckpt_dir, ckpts[-1])


# ── Learning Rate Utilities ───────────────────────────────────
def warmup_cosine_lr(optimizer, epoch, warmup_epochs, total_epochs,
                     base_lr, min_lr=1e-6):
    """
    Cosine annealing với linear warmup.
    Theo CiPR paper: warmup 10 epochs, cosine decay.
    """
    if epoch < warmup_epochs:
        lr = base_lr * epoch / max(warmup_epochs, 1)
    else:
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))

    for pg in optimizer.param_groups:
        pg['lr'] = lr

    return lr


# ── Feature extraction helper ────────────────────────────────
@torch.no_grad()
def extract_features(model, dataloader, device, normalize=True):
    """
    Extract features từ backbone cho toàn bộ dataset.

    Returns:
        features: np.ndarray (N, D)
        labels:   np.ndarray (N,)
        is_labeled: np.ndarray (N,) bool
    """
    model.eval()
    all_feats, all_labels, all_is_lab = [], [], []

    for batch in dataloader:
        # Hỗ trợ cả 2-item và 3-item batch
        if len(batch) == 3:
            imgs, labels, is_lab = batch
        else:
            imgs, labels = batch
            is_lab = torch.zeros(len(labels), dtype=torch.long)

        imgs = imgs.to(device)
        feats = model(imgs)  # (B, D)

        if normalize:
            feats = torch.nn.functional.normalize(feats, dim=1)

        all_feats.append(feats.cpu().numpy())
        all_labels.append(labels.numpy())
        all_is_lab.append(is_lab.numpy())

    return (np.concatenate(all_feats),
            np.concatenate(all_labels),
            np.concatenate(all_is_lab).astype(bool))


# ── Progress timer ────────────────────────────────────────────
class AverageMeter:
    def __init__(self, name=''):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        return f'{self.name}: {self.avg:.4f}'


class TrainingTimer:
    def __init__(self, total_epochs, start_epoch=0):
        self.total = total_epochs
        self.start = start_epoch
        self.epoch_start = None
        self.t0 = time.time()

    def start_epoch(self):
        self.epoch_start = time.time()

    def end_epoch(self, current_epoch):
        elapsed = time.time() - self.epoch_start
        total_elapsed = time.time() - self.t0
        done = current_epoch - self.start + 1
        remaining = self.total - self.start - done
        eta = (total_elapsed / done) * remaining if done > 0 else 0
        return elapsed, eta

    @staticmethod
    def format_time(seconds):
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f'{h:02d}h{m:02d}m{s:02d}s'
