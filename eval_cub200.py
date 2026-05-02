"""
eval_cub200.py
==============
Standalone evaluation — load checkpoint, extract features,
chạy SNC K=200, tính All/Old/New ACC + H-score.

Usage:
    python eval_cub200.py --ckpt /path/to/checkpoint.pth \
                          --data_root /path/CUB_200_2011

    # Eval nhiều checkpoints
    python eval_cub200.py --ckpt_dir /path/checkpoints/cub200 \
                          --data_root /path/CUB_200_2011
"""

import os
import sys
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CIPR_DIR   = os.path.join(SCRIPT_DIR, 'CiPR')
sys.path.insert(0, CIPR_DIR)
sys.path.insert(0, SCRIPT_DIR)

from dataset_cub200 import (
    CUB200GCDDataset, get_transform,
    N_KNOWN_CLASSES, TOTAL_CLASSES
)
from utils_cub200 import (
    split_cluster_acc_v2, cluster_purity,
    l2_normalize, extract_features,
    load_checkpoint, find_latest_checkpoint
)
from model_cub200 import build_cipr_model


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=str, default='',
                   help='Single checkpoint path')
    p.add_argument('--ckpt_dir', type=str, default='',
                   help='Eval all checkpoints in this dir')
    p.add_argument('--data_root', type=str,
                   default=os.path.expanduser(
                       '~/cipr_cub200/data/CUB_200_2011'))
    p.add_argument('--pretrain', type=str,
                   default=os.path.expanduser(
                       '~/cipr_cub200/CiPR/pretrain/dino_vitbase16_pretrain.pth'))
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--num_clusters', type=int, default=200)
    p.add_argument('--proj_dim', type=int, default=256)
    return p.parse_args()


@torch.no_grad()
def eval_one_checkpoint(ckpt_path, model, test_loader, train_loader,
                        num_clusters, device):
    """Eval một checkpoint. Trả về dict kết quả."""
    load_checkpoint(ckpt_path, model)

    # Extract features
    print('  Extracting features...')
    test_feats,  test_labels,  _             = extract_features(model, test_loader,  device)
    train_feats, train_labels, train_is_lab  = extract_features(model, train_loader, device)

    n_train = len(train_feats)

    # Combined SNC
    all_feats = np.concatenate([train_feats, test_feats])

    from snc.clustering import SNC
    sl = np.full(len(all_feats), -101, dtype=np.int64)
    sl[:n_train][train_is_lab] = train_labels[train_is_lab]
    sm = np.zeros(len(all_feats), dtype=np.float32)
    sm[:n_train][train_is_lab] = 1.0

    feats_norm = l2_normalize(all_feats).astype(np.float32)
    print(f'  Running SNC (K={num_clusters})...')
    _, num_c, req_c, _ = SNC(
        data=feats_norm, req_clust=num_clusters,
        distance='cosine', ensure_early_exit=True,
        verbose=True, labeled=sl, mask=sm)

    test_preds = req_c[n_train:]
    old_mask   = test_labels < N_KNOWN_CLASSES

    all_acc, old_acc, new_acc = split_cluster_acc_v2(
        test_labels, test_preds, old_mask)
    h_score = 2 * old_acc * new_acc / (old_acc + new_acc + 1e-12)
    purity  = cluster_purity(test_labels, test_preds)

    return {
        'all': all_acc, 'old': old_acc,
        'new': new_acc, 'h':   h_score,
        'purity': purity,
    }


def main():
    args  = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Build model
    model = build_cipr_model('vit_base', args.pretrain,
                              num_classes=N_KNOWN_CLASSES,
                              proj_dim=args.proj_dim,
                              device=device)

    # Datasets
    test_ds = CUB200GCDDataset(
        args.data_root, mode='test',
        transform=get_transform('test'))

    train_ds = CUB200GCDDataset(
        args.data_root, mode='train_unlabeled',
        transform=get_transform('train_plain'))

    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                               shuffle=False, num_workers=args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                               shuffle=False, num_workers=args.num_workers)

    # Collect checkpoints to eval
    ckpts = []
    if args.ckpt:
        ckpts = [args.ckpt]
    elif args.ckpt_dir:
        ckpts = sorted([
            os.path.join(args.ckpt_dir, f)
            for f in os.listdir(args.ckpt_dir)
            if f.endswith('.pth') and f[0].isdigit()
        ])
    else:
        # Auto find
        ckpt = find_latest_checkpoint(
            os.path.expanduser('~/cipr_cub200/checkpoints/cub200'))
        if ckpt:
            ckpts = [ckpt]

    if not ckpts:
        print('No checkpoints found. Specify --ckpt or --ckpt_dir')
        return

    print(f'\nEvaluating {len(ckpts)} checkpoint(s)...')
    print('-'*65)
    print(f'{"Checkpoint":<35} {"All":>6} {"Old":>6} {"New":>6} {"H":>6}')
    print('-'*65)

    best = {'h': 0}
    for ckpt_path in ckpts:
        name = os.path.basename(ckpt_path)
        print(f'\nEval: {name}')
        try:
            r = eval_one_checkpoint(
                ckpt_path, model, test_loader, train_loader,
                args.num_clusters, device)
            print(f'  {name:<33} '
                  f"{r['all']:6.2%} {r['old']:6.2%} "
                  f"{r['new']:6.2%} {r['h']:6.2%}")
            if r['h'] > best['h']:
                best = {**r, 'ckpt': name}
        except Exception as e:
            print(f'  ERROR: {e}')

    print('-'*65)
    if 'ckpt' in best:
        print(f"\nBest checkpoint: {best['ckpt']}")
        print(f"  All={best['all']:.4f}  Old={best['old']:.4f}  "
              f"New={best['new']:.4f}  H={best['h']:.4f}")


if __name__ == '__main__':
    main()
