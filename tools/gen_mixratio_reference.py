"""Reference graphs from umap-learn 0.5.12 for set_op_mix_ratio, local_connectivity, bandwidth and no symmetrisation.

  python -I tools/gen_mixratio_reference.py fixture               # rewrites tests/fixtures/graph_300_k15/mix_*.txt
  python -I tools/gen_mixratio_reference.py brain KNNDIR OUTDIR   # KNNDIR: k16_knn_*.bin from gen_graph_reference.py brain

umap-learn's `fuzzy_simplicial_set` exposes set_op_mix_ratio, local_connectivity and apply_set_operations but not
the bandwidth, so every reference is built from the same umap-learn functions it calls (`smooth_knn_dist`,
`compute_membership_strengths`, the set-operation formula); with bandwidth 1 the result is asserted to be
identical to `fuzzy_simplicial_set` itself. Fixture files: one `row col weight` line per entry, named
`mix_r<ratio>_lc<local_connectivity>_bw<bandwidth>_sym<1|0>.txt`; brain files are the raw binary CSR parts.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse
from umap.umap_ import compute_membership_strengths, fuzzy_simplicial_set, smooth_knn_dist

# (ratio, local_connectivity, bandwidth, symmetrise)
SETTINGS = ([(r, 1.0, 1.0, True) for r in (0.0, 0.25, 0.5, 0.75, 1.0)]
            + [(r, 2.0, 1.0, True) for r in (0.0, 0.5, 1.0)]
            + [(r, 1.0, 2.0, True) for r in (0.0, 0.5, 1.0)]
            + [(1.0, 2.0, 2.0, True), (1.0, 1.0, 1.0, False), (1.0, 2.0, 1.0, False), (1.0, 1.0, 2.0, False)])


def tag(r, lc, bw, sym):
    return f"r{r:g}_lc{lc:g}_bw{bw:g}_sym{int(sym)}"


def reference(idx, dist, r, lc, bw, sym):
    n, k = idx.shape
    sigmas, rhos = smooth_knn_dist(dist, float(k), local_connectivity=lc, bandwidth=bw)
    rows, cols, vals, _ = compute_membership_strengths(idx, dist, sigmas, rhos, False)
    g = scipy.sparse.coo_matrix((vals, (rows, cols)), shape=(n, n))
    g.eliminate_zeros()
    if sym:
        t = g.transpose()
        p = g.multiply(t)
        g = r * (g + t - p) + (1.0 - r) * p
    g = g.tocsr()
    g.eliminate_zeros()
    g.sort_indices()
    if bw == 1.0:
        h, _, _ = fuzzy_simplicial_set(np.empty((n, 1), np.float32), k, None, "euclidean", knn_indices=idx,
                                       knn_dists=dist, set_op_mix_ratio=r, local_connectivity=lc,
                                       apply_set_operations=sym)
        h = h.tocsr()
        h.sort_indices()
        assert (h.indptr == g.indptr).all() and (h.indices == g.indices).all() and (h.data == g.data).all()
    return g


def main():
    mode = sys.argv[1]
    if mode == "fixture":
        d = Path(__file__).resolve().parent.parent / "tests/fixtures/graph_300_k15"
        idx = np.loadtxt(d / "knn_idx.txt", dtype=np.int64).reshape(300, 15)
        dist = np.loadtxt(d / "knn_dist.txt", dtype=np.float32).reshape(300, 15)
        for s in SETTINGS:
            g = reference(idx, dist, *s).tocoo()
            order = np.lexsort((g.col, g.row))
            with open(d / f"mix_{tag(*s)}.txt", "w") as f:
                for i, j, w in zip(g.row[order], g.col[order], g.data[order]):
                    f.write("%d %d %.9g\n" % (i, j, w))
            print(tag(*s), "nnz", g.nnz)
    else:
        src, out = Path(sys.argv[2]), Path(sys.argv[3])
        out.mkdir(parents=True, exist_ok=True)
        idx = np.fromfile(src / "k16_knn_idx.bin", "<u4").astype(np.int64).reshape(-1, 16)
        dist = np.fromfile(src / "k16_knn_dist.bin", "<f4").reshape(-1, 16)
        for s in SETTINGS:
            g = reference(idx, dist, *s)
            for name, a in dict(indptr=g.indptr.astype("<u8"), indices=g.indices.astype("<u4"),
                                data=g.data.astype("<f4")).items():
                a.tofile(out / f"mix_{tag(*s)}_{name}.bin")
            print(tag(*s), "nnz", g.nnz)


main()
