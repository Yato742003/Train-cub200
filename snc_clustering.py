"""
snc_clustering.py → copy to CiPR/snc/clustering.py
====================================================
Patched SNC clustering cho CUB-200 trên GCloud VM.

Thay đổi so với bản gốc CiPR:
  - ANN_THRESHOLD = 8000 (thấp hơn để tránh OOM với CUB-200 ~6k train)
  - Dùng sklearn NearestNeighbors thay vì pynndescent (ổn định hơn)
  - Fix bool casting cho numpy >= 1.24 (np.bool_ thay vì np.bool)
  - Thêm progress logging chi tiết
"""

from ntpath import realpath
import time
import numpy as np
from sklearn import metrics
from sklearn.neighbors import NearestNeighbors as _SkNN
import scipy.sparse as sp
import warnings
import math

pynndescent_available = False

# CUB-200 train set ~6k → exact pairwise ổn; test ~6k cũng ổn
# Combined (train+test) ~12k → dùng ANN nếu > threshold
ANN_THRESHOLD = 8000


def clust_rank(mat, initial_rank=None, distance='cosine',
               labeled=None, mask=None, level=100):
    s = mat.shape[0]

    if initial_rank is not None:
        orig_dist = []

    elif s <= ANN_THRESHOLD:
        # Exact pairwise — an toàn với CUB-200 scale
        orig_dist = metrics.pairwise.pairwise_distances(
            mat, mat, metric=distance)
        np.fill_diagonal(orig_dist, 1e12)
        initial_rank = np.argmin(orig_dist, axis=1)

    else:
        # sklearn NearestNeighbors — tốt hơn pynndescent trên VM
        print(f'  [SNC] Using sklearn ANN (N={s} > {ANN_THRESHOLD})...')
        _nn = _SkNN(n_neighbors=2, metric=distance,
                    algorithm='brute', n_jobs=-1)
        _nn.fit(mat)
        orig_dist, result = _nn.kneighbors(mat)
        initial_rank = result[:, 1]
        orig_dist[:, 0] = 1e12

    # ── Semi-supervised anchor injection ──────────────────────
    if labeled is not None:
        labeled = labeled.astype(int)
        labeled[~mask.astype(np.bool_)] = -101

        label_ref = labeled[mask.astype(np.bool_)]
        index = np.arange(len(labeled))[mask.astype(np.bool_)]

        orig_dist_lb = metrics.pairwise.pairwise_distances(
            mat[mask.astype(np.bool_)],
            mat[mask.astype(np.bool_)],
            metric=distance)
        np.fill_diagonal(orig_dist_lb, 1e12)

        unique, counts = np.unique(label_ref, return_counts=True)
        cls_num = dict(zip(unique, counts))

        for i in range(label_ref.shape[0]):
            if label_ref[i] >= 0:
                N = math.ceil(np.sqrt(cls_num[label_ref[i]]))
                d = [p[0] for p in np.argwhere(label_ref == label_ref[i])]
                if len(d) > N:
                    d = d[:N]
                pt = d.pop(0)
                while len(d) > 0:
                    dists = orig_dist_lb[pt]
                    sort = np.argsort(dists[d])
                    idx = sort[0]
                    next_pt = d.pop(idx)
                    initial_rank[index[pt]] = index[next_pt]
                    label_ref[pt] = -1
                    pt = next_pt
                if len(d) == 0:
                    label_ref[pt] = -1
                    initial_rank[index[pt]] = index[pt]

    # ── Build adjacency matrix ────────────────────────────────
    A = sp.csr_matrix(
        (np.ones_like(initial_rank, dtype=np.float32),
         (np.arange(0, s), initial_rank)),
        shape=(s, s))
    A = A + sp.eye(s, dtype=np.float32, format='csr')
    A = A @ A.T
    A = A.tolil()

    # Cannot-link constraints
    if level != 0 and labeled is not None:
        for i, x1 in enumerate(labeled):
            if x1 >= 0:
                for j, x2 in enumerate(labeled):
                    if x2 >= 0 and x1 != x2:
                        A[i, j] = 0

    A.setdiag(0)
    return A, orig_dist


def get_clust(a, orig_dist, min_sim=None):
    if min_sim is not None and orig_dist is not None:
        if hasattr(orig_dist, 'shape') and orig_dist.shape[-1] <= 2:
            min_sim = None
        if min_sim is not None:
            a[np.where((orig_dist * a.toarray()) > min_sim)] = 0

    num_clust, u = sp.csgraph.connected_components(
        csgraph=a, directed=True, connection='weak', return_labels=True)
    return u, num_clust


def cool_mean(M, u):
    s = M.shape[0]
    un, nf = np.unique(u, return_counts=True)
    umat = sp.csr_matrix(
        (np.ones(s, dtype='float32'), (np.arange(0, s), u)),
        shape=(s, len(un)))
    return (umat.T @ M) / nf[..., np.newaxis]


def get_merge(c, u, data):
    if len(c) != 0:
        _, ig = np.unique(c, return_inverse=True)
        c = u[ig]
    else:
        c = u
    mat = cool_mean(data, c)
    return c, mat


def update_adj(adj, d):
    idx = adj.nonzero()
    v = np.argsort(d[idx])
    v = v[:2]
    x = [idx[0][v[0]], idx[0][v[1]]]
    y = [idx[1][v[0]], idx[1][v[1]]]
    a = sp.lil_matrix(adj.get_shape())
    a[x, y] = 1
    return a, d[x, y]


def req_numclust(c, data, req_clust, distance,
                 labeled=None, mask=None):
    iter_ = len(np.unique(c)) - req_clust
    c_, mat = get_merge([], c, data)

    if labeled is not None:
        new_label, new_mask = get_new_label(labeled, c_, mask)
    else:
        new_label, new_mask = None, None

    dist_all = []
    for i in range(iter_):
        adj, orig_dist = clust_rank(
            mat, initial_rank=None, distance=distance,
            labeled=new_label, mask=new_mask)
        adj, min_dist = update_adj(adj, orig_dist)
        u, _ = get_clust(adj, [], min_sim=None)
        c_, mat = get_merge(c_, u, data)
        dist_all.append(min_dist)
        if new_label is not None:
            new_label, new_mask = get_new_label(labeled, c_, mask)

    return c_, dist_all


def get_new_label(y_true, y_pred, mask):
    y_true_lb = y_true[mask.astype(np.bool_)].astype(int)
    y_pred_lb = y_pred[mask.astype(np.bool_)].astype(int)
    new_label = -1 * np.ones(y_pred.max() + 1).astype(int)

    D_pred = y_pred_lb.max() + 1
    D_true = y_true_lb.max() + 1
    w = np.zeros((D_pred, D_true), dtype=np.int64)

    for i in range(y_true_lb.shape[0]):
        w[y_pred_lb[i], y_true_lb[i]] += 1

    index = np.argmax(w, axis=1)
    index[np.max(w, axis=1) == 0] = -1
    new_label[:D_pred] = index
    new_mask = new_label >= 0

    return new_label, new_mask


def SNC(data, initial_rank=None, req_clust=None,
        distance='cosine', ensure_early_exit=True,
        verbose=True, labeled=None, mask=None):
    """
    Selective Neighbor Clustering — Semi-supervised mode.
    Dùng cho CUB-200 với K=200 clusters (100 known + 100 unknown).
    """
    print("WE ARE USING SNC (CUB200 patched)!")
    data = data.astype(np.float32)

    min_sim = None
    adj, orig_dist = clust_rank(
        data, initial_rank, distance,
        labeled=labeled, mask=mask, level=0)
    initial_rank = None
    group, num_clust = get_clust(adj, [], min_sim)
    c, mat = get_merge([], group, data)

    if labeled is not None:
        new_label, new_mask = get_new_label(labeled, c, mask)
    else:
        new_label, new_mask = None, None

    if verbose:
        print(f'Partition 0: {num_clust} clusters')

    if ensure_early_exit:
        if hasattr(orig_dist, 'shape') and orig_dist.shape[-1] > 2:
            min_sim = np.max(orig_dist * adj.toarray())

    exit_clust = 2
    c_ = c
    k = 1
    num_clust = [num_clust]

    while exit_clust > 1:
        adj, orig_dist = clust_rank(
            mat, initial_rank, distance,
            labeled=new_label, mask=new_mask, level=k)
        u, num_clust_curr = get_clust(adj, orig_dist, min_sim)
        c_, mat = get_merge(c_, u, data)

        if new_label is not None:
            new_label, new_mask = get_new_label(labeled, c_, mask)

        num_clust.append(num_clust_curr)
        c = np.column_stack((c, c_))
        exit_clust = num_clust[-2] - num_clust_curr

        if num_clust_curr == 1 or exit_clust < 1:
            num_clust = num_clust[:-1]
            c = c[:, :-1]
            break

        if verbose:
            print(f'Partition {k}: {num_clust[k]} clusters')
        k += 1

    if req_clust is not None:
        ind = [i for i, v in enumerate(num_clust) if v >= req_clust]
        req_c, d_all = req_numclust(
            c[:, ind[-1]], data, req_clust, distance,
            labeled=labeled, mask=mask)
    else:
        req_c = None
        d_all = None

    return c, num_clust, req_c, d_all
