# n_components other than 2

Checked on branch `verify-ncomp` against umap-learn 0.5.12 (same exact 16-NN arrays, `min_dist` 0.1, spectral init,
umap-learn unseeded and parallel, umapx deterministic with seed 0, 16 threads).

## What was checked

* `MAX_DIM` is 16 (`src/sgd.rs`). `fit` / `fit_timed` now return `UmapError::BadInput` for `n_components` 0 or above
  16 before any work is done (before this the SGD asserted, after the graph and the init had been computed). The CLI
  reports it as `umapx: bad input: n_components is 17, must be in 1..=16`.
* SGD kernels (`edge_step`, `hogwild`, `deterministic`) loop over `dim` on `[f32; MAX_DIM]` buffers: nothing is
  specialised for 2. Clipping is per coordinate at +-4 as in umap-learn, and the negative-sample draws do not depend
  on `dim`. Deterministic mode is bit-identical across thread counts for dims 1, 3, 4, 10 (tests/ncomp.rs).
* LOBPCG block size is `dim + 4` (5 for dim 1, 14 for dim 10, 20 for dim 16). Widths 5..=8 (dim 1..=4) use a fixed
  width fast path, larger blocks the generic loop. Both were exercised on brain10k and bmmc (n > 2048, so LOBPCG, not
  the dense solver); results below.
* `find_ab_params` does not depend on dim: umapx and umap-learn agree (a = 1.576943, b = 0.895061 at min_dist 0.1).

## Spectral init vs umap-learn (|r| of each output column, sign ignored)

bmmc (connected graph): all columns have |r| = 1.0000 against umap-learn's init for dim 2, 3, 4 and 10.

brain10k has two connected components (10027 and 16 cells), so the multi-component layout is used. Inside the big
component every column of both implementations has |r| = 1.0000 with a reference solved with scipy `eigsh`
(tol 1e-12) for dim 2, 3, 4 and 10, and the subspace cosines are all 1. The 16-cell component uses the eigenvectors
for dim up to 4 (equal to the reference) and a random placement for dim 10 (16 < 2 * 10, as in umap-learn), so
whole-matrix correlations on brain10k are below 1 only because of that small component's placement and the
meta-position offsets, not because of the eigenvectors.

## Layout quality vs umap-learn (k = 15 in the output space, one run each)

| data | dim | tool | knn pres | trust | purity (label) | sil (label) | sil (leiden) |
|---|---|---|---|---|---|---|---|
| brain10k | 2 | umapx | 0.2192 | 0.9313 | 0.8341 | 0.0516 | 0.3041 |
| brain10k | 2 | learn | 0.2182 | 0.9318 | 0.8340 | 0.0451 | 0.2969 |
| brain10k | 3 | umapx | 0.2479 | 0.9426 | 0.8335 | 0.0573 | 0.3606 |
| brain10k | 3 | learn | 0.2477 | 0.9430 | 0.8334 | 0.0624 | 0.3659 |
| brain10k | 10 | umapx | 0.2745 | 0.9561 | 0.8332 | 0.0545 | 0.3688 |
| brain10k | 10 | learn | 0.2723 | 0.9558 | 0.8347 | 0.0317 | 0.3705 |
| bmmc | 2 | umapx | 0.2335 | 0.9852 | 0.7939 | 0.1772 | 0.4281 |
| bmmc | 2 | learn | 0.2325 | 0.9850 | 0.7923 | 0.1771 | 0.4294 |
| bmmc | 3 | umapx | 0.2956 | 0.9918 | 0.8050 | 0.1837 | 0.4370 |
| bmmc | 3 | learn | 0.2970 | 0.9916 | 0.8029 | 0.1794 | 0.4352 |
| bmmc | 10 | umapx | 0.3258 | 0.9940 | 0.8085 | 0.1847 | 0.4419 |
| bmmc | 10 | learn | 0.3246 | 0.9938 | 0.8068 | 0.1823 | 0.4359 |

umapx only, dims 1 and 4 (same settings): brain10k dim 1 trust 0.8865, dim 4 trust 0.9501; bmmc dim 1 trust 0.9354,
dim 4 trust 0.9933. Trust, kNN preservation and purity agree with umap-learn to the third decimal; silhouettes
differ by up to 0.03 on brain10k (single runs, silhouette is the noisiest of these). The metrics are computed in the
d-dimensional output (sklearn `NearestNeighbors` and `silhouette_score`, no 2-D assumption).

## SGD time vs dim (16 threads)

The machine was shared and heavily loaded during the measurement (load average 110 to 190 on 128 cores), so only the
best of 5 runs is a fair indication and differences below about 30 % are noise. Best `sgd_s` in seconds:

| data | dim 1 | dim 2 | dim 3 | dim 4 | dim 10 |
|---|---|---|---|---|---|
| brain10k (200 epochs) | 1.24 | 1.68 | 1.71 | 1.08 | 1.65 |
| bmmc | 1.82 | 1.90 | 2.29 | 2.45 | 2.88 |

Cost grows slowly with dim (bmmc dim 10 is about 1.5x dim 2); on brain10k the run to run noise is larger than the
effect.

## Changes

* `--n-components` in the CLI (default 2, output `n x d` npy, JSON has `"n_components"`, an `--init` npy must be
  `n x d`).
* `fit_timed` validates `1..=MAX_DIM`.
* Tests: `tests/ncomp.rs` (all dims run, deterministic mode across 1/3/4 threads for dims 1, 3, 4, 10, dim above
  `MAX_DIM` is an error, init length must match dim) and `cli_n_components` in `tests/cli.rs`.
