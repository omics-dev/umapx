"""Fixtures for tests/degenerate.rs, from umap-learn 0.5.12.

  python -I tools/gen_degenerate_reference.py OUTDIR [SCRATCH]

Writes OUTDIR/degenerate_dup/ (kNN with exact duplicates, k = 10, and umap-learn's graph) and
OUTDIR/degenerate_5cl/ (five well separated clusters, kNN and component centroids), and prints umap-learn's
silhouette / trustworthiness on the 5-cluster data. With SCRATCH, also writes X.npy, knn_idx.npy, knn_dist.npy and
umap-learn's embeddings there (for comparing with `umapx` on the command line).
"""
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
import umap
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from umap.umap_ import fuzzy_simplicial_set


def knn(X, k):
    d = np.sqrt(((X[:, None].astype(np.float64) - X[None]) ** 2).sum(-1))
    n = len(X)
    idx = np.empty((n, k), np.int64)
    for i in range(n):
        order = [j for j in np.argsort(d[i], kind="stable") if j != i][: k - 1]
        idx[i] = [i] + order  # self first, then ascending (ties by index)
    dist = np.take_along_axis(d, idx, 1).astype(np.float32)
    dist[:, 0] = 0.0
    return idx, dist


def save(out, **parts):
    out.mkdir(parents=True, exist_ok=True)
    for name, a in parts.items():
        np.savetxt(out / f"{name}.txt", np.asarray(a).reshape(-1), fmt="%.9g" if a.dtype.kind == "f" else "%d")


def main():
    out = Path(sys.argv[1])
    scratch = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    # 1. exact duplicates: 3 clusters of 50, rows 10..39 identical (30 > k copies, so their rows are all zero)
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c, 0.5, (50, 5)) for c in (0, 10, 20)]).astype(np.float32)
    X[10:40] = X[10]
    k = 10
    idx, dist = knn(X, k)
    g, _, _ = fuzzy_simplicial_set(np.empty((len(X), 1), np.float32), k, None, "euclidean", knn_indices=idx, knn_dists=dist)
    g = g.tocsr()
    g.sort_indices()
    print("dup fixture: n=%d nnz=%d nan=%d all-zero rows=%d" % (len(X), g.nnz, np.isnan(g.data).sum(), (dist.sum(1) == 0).sum()))
    save(out / "degenerate_dup", knn_idx=idx.astype("<u4"), knn_dist=dist, ref_indptr=g.indptr.astype("<u8"),
         ref_indices=g.indices.astype("<u4"), ref_data=g.data.astype("<f4"))
    # 2. five clusters, 80 cells each, 5-D, centres 30 apart on the axes
    rng = np.random.default_rng(1)
    n_cl, m, k = 5, 80, 10
    X = np.vstack([rng.normal(0, 0.5, (m, 5)) + 30 * np.eye(5)[c] for c in range(n_cl)]).astype(np.float32)
    idx, dist = knn(X, k)
    lab = np.repeat(np.arange(n_cl), m)
    cent = np.vstack([X[lab == c].mean(0) for c in range(n_cl)]).astype(np.float32)
    save(out / "degenerate_5cl", knn_idx=idx.astype("<u4"), knn_dist=dist, centroids=cent)
    sil, trust = [], []
    for seed in range(5):
        Y = umap.UMAP(n_neighbors=k, precomputed_knn=(idx.astype(np.int32), dist, None), random_state=seed, n_epochs=500).fit_transform(X)
        sil.append(silhouette_score(Y, lab))
        trust.append(trustworthiness(X, Y, n_neighbors=k))
        if scratch and seed == 0:
            scratch.mkdir(parents=True, exist_ok=True)
            np.save(scratch / "umaplearn_Y.npy", Y)
    print("umap-learn 5 clusters, 5 seeds: silhouette %s mean %.4f; trustworthiness(k=10) mean %.4f" % (np.round(sil, 4), np.mean(sil), np.mean(trust)))
    if scratch:
        np.save(scratch / "X.npy", X)
        np.save(scratch / "labels.npy", lab)
        np.save(scratch / "knn_idx.npy", idx.astype(np.int32))
        np.save(scratch / "knn_dist.npy", dist)


main()
