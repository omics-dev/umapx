# Degenerate inputs

What `umapx::fit` does with NaN, duplicates, isolated cells, bad kNN arrays and graphs with many components,
checked against umap-learn 0.5.12 (`tools/gen_degenerate_reference.py`, tests in `tests/degenerate.rs`).
Rule: `fit` never panics on input data, never returns finite-looking garbage, and a bad cell never changes the
coordinates of the others.

## Cases

| Input | umap-learn 0.5.12 | umapx before | umapx now |
|---|---|---|---|
| exact duplicates (30 identical rows, k = 10, all-zero distance rows) | rho = 0, sigma from `MIN_K_DIST_SCALE * mean(all distances)`; finite graph, no NaN | same graph (nnz, indices equal, weights within 1e-6 on the fixture) | unchanged; test `duplicates_graph_matches_umap_learn` |
| all points identical (every distance 0) | not tested | finite | finite (`all_points_identical_is_finite`) |
| NaN / inf in `knn_dist` (one entry) | no error: the whole row's weights become NaN (checked: 2 NaN data entries; an all-inf row gives 18) | NaN weights into the graph, spectral init and SGD | `UmapError::Knn(NonFinite)` with the row indices |
| negative distance, indices not self-first, distances not ascending | silent (rho and the weights are wrong) | silent | `Negative`, `NotSelfFirst`, `NotAscending` with rows |
| index `u32::MAX` (sentinel) or `>= n` | not run | `GraphError::IndexOutOfRange` without rows; CLI printed the first value | `IndexOutOfRange` listing rows, says it is a sentinel |
| isolated cell (graph row empty: only itself as neighbour, nobody points at it) | graph row empty; `embedding_[v] = NaN` after the fit, others finite (checked) | spectral init counted it as a component (random fallback from 5 components), NaN-free but arbitrary | NaN row, listed in `FitReport::isolated` and a CLI warning, others finite |
| every cell isolated | NaN everywhere | n/a | all NaN rows, `isolated` = all cells, no panic |
| 5 well separated clusters (> 2 * dim components) | places them from data centroids | random init (with stderr warning) | size-ordered grid, or `component_centroids` |
| n = 0 | ValueError (raw data input, not a kNN) | `GraphError` (by reading the code) | `KnnError::Empty` |
| n = 1 | `[[0, 0]]` | `KTooSmall` | `[0, 0]` (k must be 1) |
| n = 2, k = 2 | ValueError (zero-size reduction; raw data input) | random-init layout (by reading the code) | finite layout of the two cells |
| n = 3 (k = 3) | TypeError in the eigensolver (raw data input) | random-init layout (by reading the code) | finite layout (random init, stderr note) |
| k = 1 with n > 1 | not tested | `KTooSmall` | `KTooSmall` |
| k > n | accepted (n = 5, k = 8 all-zero precomputed arrays ran without error) | `BadShape`/`IndexOutOfRange` only when the arrays are inconsistent | `KTooLarge` |
| arrays of the wrong length | numba error | `BadShape` | `BadShape` (reports n, k and both lengths) |
| `n_components` 0 or above 16 | n/a | 0: error, above 16: panic in `optimize_layout` | `BadInput` |
| `Init::Given` with NaN | n/a | NaN spreads through the SGD | `BadInput` with the rows |

"Before" for NaN and bad order was measured by reading the code (`graph.rs` filters only `w != 0`; NaN passes). The
n = 2 and n = 3 rows come from the new tests (random-init fallback of `try_spectral_init`).

## `validate_knn(knn_idx, knn_dist, n, k) -> Result<(), KnnError>`

Called first by `fit` / `fit_timed`; the CLI prints the error (`umapx: knn: ...`). Checks, in this order, reporting
the first that fails with the count and the first 10 offending rows: empty, shape (`n * k` both), `k >= 2` (or
`n == 1`, `k == 1`), `k <= n`, index `< n` (and `u32::MAX` flagged as sentinel), finite distances, non-negative,
column 0 is the row itself, ascending.

Accepted on purpose: column 0 being another cell at distance 0 (exact duplicates: kNN libraries may return the twin
first; umap-learn treats it the same), a non-zero self distance (float round-off in `sklearn`/`pynndescent`
distances), repeated neighbours (their weights are summed, as in umap-learn), and padding with the row's own index at
a distance not smaller than the previous one (the graph skips self entries). Not accepted: `-1` indices (the `.npy`
reader refuses them), `inf` padding distances: drop or replace them before calling.

## Isolated cells

A cell with an empty graph row (nothing points at it and it points at nothing but itself, or every weight
underflowed) is **dropped** from the layout and returned as a NaN row, like umap-learn (`embedding_[disconnected] =
nan`) and umap-rs. Deliberately different from umap-learn in one respect: umap-learn counts these cells as extra
connected components in the spectral init (so one isolated cell can push a 4-component graph over the `2 * dim` limit
and changes where the others go) and as negative-sampling targets in the SGD; umapx computes graph, init and SGD on
the remaining cells and scatters the result, so the others see no NaN and no phantom component. `FitReport::isolated`
lists the cells; the CLI prints a warning with the first 10. Callers must slice the NaN rows out (cellNeighbors leaves
the rows of cells with a NaN embedding empty for the same reason). With `Init::Given`, the rows of isolated cells are
ignored (but must still be finite). The happy path (no isolated cell) takes no extra copy and is bit-identical to before
(`tests/sgd.rs`, `tests/graph.rs`, `tests/init.rs` unchanged and passing).

## Many components

With `<= 2 * n_components` components nothing changed (umap-learn's `+-e_i` meta positions, tested against umap-learn
in `tests/init.rs`). With more, `try_spectral_init` still returns `TooManyComponents` (API unchanged); `fit` now calls
`try_spectral_init_placed`:

* without data: components sorted by size (largest first) take the cells of a regular grid in `[-1, 1]^dim`, nearest to
  the centre first; each component is laid out spectrally and scaled to half the minimum distance between meta
  positions, as umap-learn does. Deterministic, independent of the thread count. The order says nothing about which
  components are related: that information is not in the graph (inter-component weights are 0).
* with `UmapParams::component_centroids` (row-major, one row per component, in `connected_components` label order,
  isolated cells excluded): spectral embedding of the affinity `exp(-d^2)` of the centroids like umap-learn's
  `component_layout`, with distances divided by their mean first (umap-learn's raw `exp(-d^2)` underflows to a
  disconnected matrix when centroids are far apart in data units). Wrong length or NaN: `UmapError::Init`.
  Above 2048 components, or a degenerate affinity matrix, the grid is used.

Measured (5 clusters x 80 cells, 5-D, centres 30 apart, k = 10, 500 epochs; umap-learn 0.5.12, 5 seeds; umapx seed 0
via the CLI; trustworthiness with 10 neighbours; silhouette of the true clusters in the 2-D layout):

| | silhouette | trustworthiness |
|---|---|---|
| umap-learn (mean of 5 seeds) | 0.9080 | 0.9760 |
| umap-learn seed 0 | 0.9050 | 0.9765 |
| umapx grid | 0.9155 | 0.9761 |
| umapx random (old fallback) | 0.9088 | 0.9773 |

More clusters (12 x 60 and 30 x 30 cells, 8-D, centres drawn from N(0, 30^2)): silhouette / trust umap-learn
0.9369 / 0.9860 and 0.9554 / 0.9955; umapx grid 0.9167 / 0.9862 and 0.9526 / 0.9954; umapx random 0.9294 / 0.9864 and
0.9536 / 0.9955. So on these well separated cases the SGD separates the clusters whichever way they start, and the grid
is not better than the old random fallback in these metrics (12 clusters: slightly lower silhouette). What the grid
gives: no stderr fallback, a deterministic layout where each component starts in its own box (no collapse, in
`tests/degenerate.rs`: silhouette > 0.85 and centroid distance > 2 cluster radii; measured 0.8976 and 7.5 for the
grid, 0.8970 and 8.0 with centroids, 0.8829 and 6.3 random, on the committed fixture with `n_epochs = 200`). Limits:
poorly separated clusters (graph components joined by a few weak edges are one component, not many) are not covered;
with many tiny components the layout is only as meaningful as the grid order; random placement of components smaller
than `2 * dim` cells (as umap-learn) is unchanged.
