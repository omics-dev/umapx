"""Reference graphs from umap-learn 0.5.12 for the umapx graph tests.

  python -I tools/gen_graph_reference.py fixture OUTDIR        # synthetic 300 x k=15 (committed)
  python -I tools/gen_graph_reference.py brain STORE OUTDIR     # brain10k kNN (ct15, 16 columns), k=16 and k=12

Files are plain text (fixture) or raw little-endian binary (brain), one value per entry.
"""
import sys
from pathlib import Path

import numpy as np
from umap.umap_ import fuzzy_simplicial_set


def reference(idx, dist, k):
    idx, dist = np.ascontiguousarray(idx[:, :k]), np.ascontiguousarray(dist[:, :k], dtype=np.float32)
    n = idx.shape[0]
    g, _, _ = fuzzy_simplicial_set(np.empty((n, 1), np.float32), k, None, "euclidean",
                                   knn_indices=idx, knn_dists=dist)
    g = g.tocsr()
    g.sort_indices()
    return idx, dist, g


def save(out, tag, idx, dist, g, text):
    out.mkdir(parents=True, exist_ok=True)
    parts = dict(knn_idx=idx.astype("<u4"), knn_dist=dist.astype("<f4"), ref_indptr=g.indptr.astype("<u8"),
                 ref_indices=g.indices.astype("<u4"), ref_data=g.data.astype("<f4"))
    for name, a in parts.items():
        if text:
            fmt = "%.9g" if a.dtype.kind == "f" else "%d"
            np.savetxt(out / f"{name}.txt", a.reshape(-1), fmt=fmt)
        else:
            a.tofile(out / f"{tag}_{name}.bin")


def main():
    mode, out = sys.argv[1], Path(sys.argv[-1])
    if mode == "fixture":
        rng = np.random.default_rng(7)
        X = np.vstack([rng.normal(c, 1.0, (100, 8)) for c in (0, 4, 8)]).astype(np.float32)
        d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        np.fill_diagonal(d, -1.0)  # self first
        k = 15
        idx = np.argsort(d, axis=1, kind="stable")[:, :k].astype(np.int64)
        dist = np.take_along_axis(d, idx, 1).astype(np.float32)
        dist[:, 0] = 0.0
        idx, dist, g = reference(idx, dist, k)
        save(out, "", idx, dist, g, True)
        print("fixture n=%d k=%d nnz=%d" % (len(X), k, g.nnz))
    else:
        import zarr
        gz = zarr.open_group(sys.argv[2], mode="r", use_consolidated=False)["obsp/ct15_distances"]
        ip, ix, dt = gz["indptr"][:], gz["indices"][:], gz["data"][:]
        w = int(ip[1] - ip[0])
        idx, dist = ix.reshape(-1, w).astype(np.int64), dt.reshape(-1, w).astype(np.float32)
        assert (idx[:, 0] == np.arange(len(idx))).all() and (dist[:, 0] == 0).all()
        for k in (16, 12):
            i, d, g = reference(idx, dist, k)
            save(out, f"k{k}", i, d, g, False)
            print("brain k=%d n=%d nnz=%d" % (k, len(i), g.nnz))


main()
