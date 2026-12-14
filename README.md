# umapx

UMAP 2-D layout in Rust, from a precomputed kNN graph. Goals: **parity with umap-learn**, **seeded and
deterministic**, **fast and parallel**. Work in progress; the name is a placeholder.

## Why a new crate

[wilsonzlin/umap-rs](https://github.com/wilsonzlin/umap-rs) 0.4.5 (last commit 2025-12-02) produces structureless
output as published (kernel denominator and stale tail clone, upstream issue #8, PR #6 unmerged), fits the curve
parameters a, b wrongly for `min_dist >= 0.4`, has no spectral init and no seed. The evaluation behind this is in
`scdeeptools/docs/benchmarks/umap_rs_eval.md` and `umap_rs_divergences.md` (cellTools repo).

## Plan

1. Graph construction (fuzzy simplicial set) from a kNN graph, checked against umap-learn (weights within 1e-5).
2. `find_ab_params` equal to scipy `curve_fit` for any `min_dist`/`spread`.
3. Spectral init, scaled like umap-learn (isotropic to +-10, 1e-4 noise).
4. SGD (umap-learn's kernel and head/tail semantics), parallel; deterministic given seed and thread count.
5. Regression suite: trust, kNN preservation, label purity and silhouette against umap-learn on real data.

## Credits

Algorithm and reference behaviour: umap-learn (Leland McInnes, BSD-3). Any code taken from umap-rs
(BSD-3, umap-rs contributors) is marked as such. See `LICENSE`.
