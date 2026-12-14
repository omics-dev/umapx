"""Reference spectral layouts from umap-learn 0.5.12 for the umapx init tests.

  python -I tools/gen_init_reference.py fixture OUTROOT
      reads  OUTROOT/graph_300_k15/ref_{indptr,indices,data}.txt  (tools/gen_graph_reference.py fixture)
      writes OUTROOT/init_300_k15/spectral_dim{2,3}.txt           (3 components: the fixture graph is disconnected)
             OUTROOT/init_conn_k15/{indptr,indices,data}.txt, spectral_dim{2,3}.txt  (connected, 3 close blobs)
             OUTROOT/init_2comp_k15/{indptr,indices,data}.txt, spectral_dim2.txt  (two far-apart blobs)
  python -I tools/gen_init_reference.py brain GRAPHDIR TAG
      reads  GRAPHDIR/TAG_ref_{indptr,indices,data}.bin (raw binary, gen_graph_reference.py brain)
      writes GRAPHDIR/TAG_init_dim2.bin (little-endian f32) and prints the umap-learn time

Text files hold one value per line (row-major n x dim for the layouts), 9 significant digits.
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from umap.spectral import spectral_layout
from umap.umap_ import fuzzy_simplicial_set


def csr(n, ip, ix, dt):
    return sp.csr_matrix((dt, ix, ip), shape=(n, n))


def layout(g, dim, X=None):
    return spectral_layout(X, g, dim, np.random.RandomState(42))


def savetxt(p, a):
    fmt = "%.9g" if a.dtype.kind == "f" else "%d"
    np.savetxt(p, np.asarray(a).reshape(-1), fmt=fmt)


def fixture(root):
    ref = root / "graph_300_k15"
    ip, ix = np.loadtxt(ref / "ref_indptr.txt", dtype=np.int64), np.loadtxt(ref / "ref_indices.txt", dtype=np.int64)
    dt = np.loadtxt(ref / "ref_data.txt", dtype=np.float32)
    g = csr(300, ip, ix, dt)
    out = root / "init_300_k15"
    out.mkdir(exist_ok=True)
    for dim in (2, 3):
        e = layout(g, dim)
        savetxt(out / f"spectral_dim{dim}.txt", e.astype(np.float32))
        print("connected dim", dim, e.shape)

    save_graph_case(root / "init_conn_k15", np.vstack([np.random.default_rng(5).normal(c, 1.0, (100, 8)) for c in (0, 1.5, 3)]).astype(np.float32), 1)
    rng = np.random.default_rng(11)
    X = np.vstack([rng.normal(0, 1.0, (150, 8)), rng.normal(100, 1.0, (150, 8))]).astype(np.float32)
    save_graph_case(root / "init_2comp_k15", X, 2)


def save_graph_case(out, X, want_components):
    k = 15
    d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    idx = np.argsort(d, axis=1, kind="stable")[:, :k].astype(np.int64)
    dist = np.take_along_axis(d, idx, 1).astype(np.float32)
    dist[:, 0] = 0.0
    g2, _, _ = fuzzy_simplicial_set(X, k, None, "euclidean", knn_indices=idx, knn_dists=dist)
    g2 = g2.tocsr()
    g2.sort_indices()
    nc = sp.csgraph.connected_components(g2)[0]
    assert nc == want_components, nc
    out.mkdir(exist_ok=True)
    savetxt(out / "indptr.txt", g2.indptr)
    savetxt(out / "indices.txt", g2.indices)
    savetxt(out / "data.txt", g2.data.astype(np.float32))
    for dim in (2, 3):
        e = layout(g2, dim, X)
        savetxt(out / f"spectral_dim{dim}.txt", e.astype(np.float32))
    print(out.name, nc, "components", e.shape, g2.nnz)


def brain(gdir, tag):
    p = lambda s: gdir / f"{tag}_ref_{s}.bin"
    ip, ix, dt = np.fromfile(p("indptr"), "<u8").astype(np.int64), np.fromfile(p("indices"), "<u4"), np.fromfile(p("data"), "<f4")
    n = len(ip) - 1
    g = csr(n, ip, ix.astype(np.int64), dt)
    t = time.perf_counter()
    e = layout(g, 2)
    print("umap-learn spectral_layout n=%d dim=2: %.2f s" % (n, time.perf_counter() - t))
    e.astype("<f4").tofile(gdir / f"{tag}_init_dim2.bin")


if __name__ == "__main__":
    if sys.argv[1] == "fixture":
        fixture(Path(sys.argv[2]))
    else:
        brain(Path(sys.argv[2]), sys.argv[3])
