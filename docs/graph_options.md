# Graph options: `set_op_mix_ratio`, `local_connectivity`, `bandwidth`, `symmetrize`

All four are fields of `umapx::graph::GraphParams` (and so of `UmapParams.graph`). They are not in the CLI yet
(`src/main.rs` was being edited elsewhere); `examples/graph_layout.rs` takes `--mix R` and `--no-symmetrize`.

## Agreement with umap-learn 0.5.12

`tools/gen_mixratio_reference.py` builds references with umap-learn. `fuzzy_simplicial_set` takes
`set_op_mix_ratio`, `local_connectivity` and `apply_set_operations` but has no bandwidth argument, so every
reference is built from the functions it calls (`smooth_knn_dist(..., bandwidth=)`,
`compute_membership_strengths`, the same set-operation formula); for bandwidth 1 the script asserts that this is
identical to `fuzzy_simplicial_set(...)` itself.

`tests/mixratio.rs` compares sparsity pattern (exact) and weights (limit 1e-6) on the committed 300-point
fixture (`tests/fixtures/graph_300_k15/mix_*.txt`, 15 settings) and, as an ignored test
(`UMAPX_BRAIN_DIR`, `UMAPX_MIX_DIR`), on the brain10k kNN (n = 10 043, k = 16). Settings: ratio 0, 0.25, 0.5,
0.75, 1 at local_connectivity 1 / bandwidth 1; ratio 0, 0.5, 1 at local_connectivity 2; ratio 0, 0.5, 1 at
bandwidth 2; local_connectivity 2 with bandwidth 2; and the directed graph for (lc, bw) = (1, 1), (2, 1), (1, 2).
Result: identical patterns and maximum absolute weight difference 0 (bit-identical) in all of them.

## `symmetrize = false`

umap-rs's `symmetrize=false` is umap-learn's `apply_set_operations=False`: the directed membership matrix
`A` (row `i` = the `k - 1` non-self neighbours of `i`, weight `exp(-(d - rho_i) / sigma_i)`), no union or
intersection, so `set_op_mix_ratio` has no effect. `GraphParams.symmetrize` (default `true`) does exactly
that; `graph::set_operations(&Csr, r)` is the set-operation step on its own.

* Layout: `optimize_layout` uses the rows as given, as umap-learn does: each stored entry `(i, j)` is one edge
  (head `i`, tail `j`) with `epochs_per_sample = max / w`, once, and both ends move; no mirrored edge is added.
  A directed graph therefore has about 0.6 times the edges of the symmetric one (brain10k: 150 645 vs 251 166).
  Edges lighter than `max / n_epochs` are dropped in both (umap-learn does this in place on `graph_`, so its
  stored directed graph then has fewer entries than the one from `fuzzy_simplicial_set`).
* Spectral init: the eigensolvers need a symmetric matrix. `fit` builds the union (`set_operations(A, 1.0)`)
  for the init only; the SGD keeps the directed graph. (umap-learn would run its Laplacian on the directed
  matrix.)
* Also with `set_op_mix_ratio = 0` (intersection) the graph breaks into many components (brain10k, k = 16:
  2 247), the spectral init then falls back to random, and the layout is poor (trustworthiness 0.74 against
  0.93, label purity 0.64 against 0.83). That is umap-learn's behaviour too, not a bug.

## Layout quality, brain10k (k = 16, seed 0, 500 epochs, 2-D, quality from `umap_rs_eval_lib.quality`)

umap-learn can be driven with the directed graph by wrapping `umap.umap_.fuzzy_simplicial_set` so that
`UMAP.fit` calls it with `apply_set_operations=False` (it is the 11th positional argument there); its
`simplicial_set_embedding` then uses the directed rows as heads and tails.

| run | knn_pres | trust | label purity |
|---|---|---|---|
| umapx symmetric, spectral init (seeds 0, 1) | 0.2192, 0.2180 | 0.9313, 0.9322 | 0.8341, 0.8348 |
| umapx directed, spectral init (seeds 0, 1) | 0.2226, 0.2233 | 0.9328, 0.9331 | 0.8324, 0.8332 |
| umapx symmetric, random init (seeds 0, 1) | 0.2178, 0.2140 | 0.9307, 0.9317 | 0.8312, 0.8334 |
| umapx directed, random init (seeds 0, 1) | 0.2161, 0.2177 | 0.9316, 0.9323 | 0.8326, 0.8323 |
| umapx mix ratio 0.5, spectral init (seeds 0, 1) | 0.2194, 0.2164 | 0.9308, 0.9312 | 0.8347, 0.8336 |
| umapx mix ratio 0, spectral init (falls back to random) | 0.1987, 0.1975 | 0.7479, 0.7367 | 0.6460, 0.6392 |
| umap-learn symmetric, spectral / random (seed 0) | 0.2171 / 0.2157 | 0.9311 / 0.9322 | 0.8332 / 0.8324 |
| umap-learn directed, spectral / random (seed 0) | 0.2187 / 0.2188 | 0.9325 / 0.9329 | 0.8315 / 0.8326 |

The directed layout is in the same range as the symmetric one (trust +0.001, label purity -0.001, kNN
preservation +0.002) and matches umap-learn's own layout from the same directed graph. Silhouette values are
not comparable between runs (they swing between seeds by more than between the options).
