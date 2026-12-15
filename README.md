# umapx

UMAP layout in Rust from a **precomputed kNN graph**: matches umap-learn 0.5.12 on the graph (bit-identical weights),
the curve fit, the spectral init and the layout quality; deterministic given a seed (same output on any thread count);
fast and parallel. Private repo (`publish = false`), BSD-3-Clause. The name is a placeholder.

umapx does not compute neighbours or distances: you give it the kNN (any metric you like for the high-dimensional
side), it returns the layout (Euclidean output space, 1 to 16 dimensions).

## Why this exists

umap-rs 0.4.5 (wilsonzlin/umap-rs, unmaintained since 2025-12-02) produces structureless layouts as published (wrong
SGD kernel, stale tail clone), fits the curve parameters a, b wrongly for `min_dist >= 0.4`, and has no spectral init
and no seed. The evaluation is in the cellTools repo (`docs/benchmarks/umap_rs_eval.md`,
`umap_rs_divergences.md`). umapx is a new crate: the algorithm follows umap-learn; credit to umap-rs is in `LICENSE`.

## Quick start

CLI (inputs and output are `.npy`):

```
cargo build --release          # binary: target/release/umapx
umapx --knn-idx knn_idx.npy --knn-dist knn_dist.npy -o layout.npy --seed 0 --mode deterministic
```

`knn_idx`: n x k int32/uint32/int64, `knn_dist`: n x k float32/float64, C order, **each row self first (distance 0),
then neighbours ascending** (scanpy / cellNeighbors order). k is the array width: slice columns yourself if you want
fewer neighbours. One JSON line on stdout: stage times (`graph_s`, `init_s`, `sgd_s`, `load_s`, `total`), `a`, `b`,
`epochs`, `n`, `k`, `threads`, `mode`, `n_components`. Options: `--min-dist 0.1 --spread 1 --a --b --epochs
--n-components 2 --init file.npy --init-kind spectral|random --mode deterministic|parallel --threads N --seed S`.

Library:

```rust
use umapx::{fit, fit_timed, Init, UmapParams};
let p = UmapParams { seed: 0, min_dist: 0.1, ..Default::default() };   // deterministic, spectral init, 2-D
let layout: Vec<f32> = fit(&knn_idx /*u32*/, &knn_dist /*f32*/, n, k, &p)?;   // row-major n x n_components
let report = fit_timed(&knn_idx, &knn_dist, n, k, &p)?;   // + a, b, epochs, stage times, `isolated` cells
```

Other public pieces: `graph::fuzzy_simplicial_set`, `curve::find_ab_params`, `init::{try_spectral_init_placed,
rescale_init}`, `sgd::optimize_layout`, `validate::validate_knn`, `npy`. `cargo doc --open` has the details.

## What you get

| | behaviour |
|---|---|
| Graph | umap-learn's `smooth_knn_dist` + membership strengths + set operations; `set_op_mix_ratio`, `local_connectivity`, `bandwidth`, and `symmetrize = false` (directed graph, like `apply_set_operations=False`) all match umap-learn exactly |
| a, b | Levenberg-Marquardt fit of 1/(1+a x^2b), equal to scipy `curve_fit` within 5e-6 (any `min_dist`, `spread`) |
| Init | `Spectral` (default; eigenvectors match umap-learn, scaled to +-10 plus 1e-4 noise), `Random`, or `Given(array)` (used as given). More than `2 * n_components` graph components: placed on a size-ordered grid, or from `UmapParams::component_centroids` |
| SGD | umap-learn's kernel and head/tail semantics (one array updated in place), epochs default 500 up to 10 000 cells, 200 above |
| `Mode::Deterministic` (default) | same seed gives a **bit-identical layout on any thread count** (tested on 1 to 64 threads: 1/3/8 in the test suite, 4/16/32/64 at 500k and 1M cells) |
| `Mode::Parallel` | Hogwild; fastest, differs between runs even with the same seed |
| Isolated cells | cells with no graph edge get a NaN row (like umap-learn), listed in `FitReport::isolated`; others unaffected |
| Bad input | `validate_knn` returns an error listing the offending rows (shape, index range, NaN/inf, negative, not self-first, not ascending); no panics; `n_components` outside 1..=16 is an error |

## Numbers (shared 128-core host, 16 threads; details and caveats in `docs/regression.md`, `docs/scaling.md`)

Quality (trust, 15-NN preservation, label purity) is within umap-learn's seed-to-seed noise on brain10k (10k cells),
bmmc (20k) and, for the deterministic mode after the final fix, bmmc69k. Layout time, in-tool seconds:

| set | umapx deterministic | umapx parallel | umap-learn seeded (warm) | umap-learn unseeded (warm) |
|---|---|---|---|---|
| brain10k (10 043) | 1.3 | 0.7 | 6.2 | 1.6 |
| bmmc (19 999) | 2.1 | 1.1 | 11.4 | 2.6 |

umap-learn adds 15-20 s of import and JIT per process. Peak memory about 3.5 MB per 1000 cells (deterministic) and
2.1 MB (parallel), against a 400 MB floor for umap-learn. Synthetic scaling to 1M cells: total time grows about
linearly (n^1.02); 1M cells took 127 s deterministic (before the final speedups; the spectral init alone went from
41 s to 6.7 s afterwards).

## Not covered / not verified

- No `transform` (projecting new cells), no supervised UMAP, no DensMAP, no output metric other than Euclidean.
- Real-data quality above 69k cells is unverified (no such real set was available); on synthetic data the
  deterministic mode is about 0.003 kNN-preservation (0.6%) below parallel at 1M, unexplained (`docs/scaling.md`).
- Layouts are not bit-equal to umap-learn's (different RNG and edge order); the global arrangement can differ
  between runs of any UMAP (umap-learn itself spans Procrustes 0.005-0.13 from one init).
- Spectral init above 2 x `n_components` components uses a grid or supplied centroids, not umap-learn's exact rule.
- The spectral solver is accurate to about 1e-4 (umap-learn's own tolerance); from 100k cells a multilevel start with
  tolerance 1e-5 is used.
- Peak memory was measured per process with `/usr/bin/time`; the parallel-mode and deterministic-mode setup buffers
  could be reduced further.

## Using it from cellTools

- Input: the exact graph `cellNeighbors` writes (`obsp/*_distances`, k=15 non-self, self first, 16 columns, scanpy
  order) is already in the right layout; read `indptr`/`indices`/`data`, reshape to n x 16 (constant row width), pass
  `indices` as `u32` and `data` as `f32`. No PCA matrix is needed.
- Cells with a NaN embedding row in the store have empty graph rows: slice them out before the call (or accept NaN
  rows for them and let the caller drop them); `FitReport::isolated` reports them.
- Use `Mode::Deterministic` where "run twice, same picture" matters (QC UI); `Mode::Parallel` where speed matters more.
- Thread count: the rayon global pool (`--threads` in the CLI; in a library call set the pool before `fit`).
- Dependency: git dependency on this repo (private) or a path/vendored copy; the binary exchanges `.npy` files, so it
  can also be called as a subprocess. Rust 2021, deps: rayon, faer 0.24, rand, rand_chacha (+ clap for the binary).

## Documentation map

| file | content |
|---|---|
| `docs/regression.md` | end-to-end comparison with umap-learn and umap-rs (quality, time, peak memory), exact commands |
| `docs/scaling.md` | 100k to 1M cells (synthetic), stage times, init speedup, deterministic-mode gap and its fix |
| `docs/graph_options.md` | mix ratio, directed graph, bandwidth, local connectivity: semantics and checks |
| `docs/ncomp.md` | 1 to 16 output dimensions |
| `docs/degenerate.md` | NaN, duplicates, isolated cells, many components, tiny inputs |
| `tools/` | reference generators (umap-learn), `regression.py`, `memory.py`, `peakmem.py` |

Tests: `cargo test --release` (ignored tests need real-data env vars documented in `tests/*.rs`).
