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
| `Mode::Deterministic` (default) | same seed gives a **bit-identical layout on any thread count** (1/3/8 threads in the test suite; 4 against 16 threads byte-identical at 500k and 1M cells on 2026-12-15; 32 and 64 threads were checked on 2026-12-14/15 and not repeated) |
| `Mode::Parallel` | Hogwild; fastest, differs between runs even with the same seed |
| Isolated cells | cells with no graph edge get a NaN row (like umap-learn), listed in `FitReport::isolated`; others unaffected |
| Bad input | `validate_knn` returns an error listing the offending rows (shape, index range, NaN/inf, negative, not self-first, not ascending); no panics; `n_components` outside 1..=16 is an error |

## Numbers (shared 128-core host, 16 threads; measured on `main` 0787840, 2026-12-15; details in `docs/regression.md` "Refreshed run" and `docs/scaling.md` "Refreshed numbers")

Quality (trust, 15-NN preservation, label purity) on brain10k (10k cells) and bmmc (20k), mean of 3 seeds: knn_pres is
at or above umap-learn's six-run range for both umapx modes, trust and purity are within it, with two marginal misses
of the "within the range" test: brain10k deterministic purity 0.8326 (range 0.8332..0.8341) and bmmc parallel trust
0.9847 (range 0.9850..0.9854), 0.0006 and 0.0003 absolute (umapx's own seed-to-seed sd is 0.0010 / 0.0003). Layout time,
in-tool seconds, mean of 3 seeds, host load average 14-21 during the suite (the umapx times are 30-70 % above the previous
run's table, measured at a quieter moment; the old binary measured interleaved on the same host was equally slow in the parallel
mode and 5-23 % faster in the deterministic mode, so the difference is mostly load and the 20 rounds):

| set | umapx deterministic | umapx parallel | umap-learn seeded (warm) | umap-learn unseeded (warm) |
|---|---|---|---|---|
| brain10k (10 043) | 1.9 | 1.2 | 6.4 | 1.5 |
| bmmc (19 999) | 2.9 | 1.4 | 11.7 | 2.5 |

umap-learn adds 15-20 s of import and JIT per process (wall 17-26 s on these sets). bmmc69k (69 243 cells, one run,
wall s): umapx deterministic 8.6, parallel 4.9, umap-learn unseeded 27.0, seeded 59.7. Peak memory about 3.5 MB per 1000
cells (deterministic) and 2.1 MB (parallel) at 69k, against a 400 MB floor for umap-learn (660 MB at 69k). Synthetic
scaling to 1M cells (best of 2-3, load 16-29): total time grows linearly in the deterministic mode (n^1.02) and as
n^1.18 in the parallel mode; 1M cells took 95.8 s deterministic and 69.5 s parallel (spectral init 6.6 s / 7.1 s, down
from about 41 s; 100k: 9.2 s / 4.6 s); peak 2.4 GB (deterministic) and 1.6 GB (parallel) at 1M, 2.4-3.4 and 1.6-2.0 MB per
1000 cells at 100k to 1M. On the synthetic sets the deterministic layout is 0.0020 (500k) and 0.0024 (1M, 0.45 %)
kNN-preservation below the parallel one (500k: 0.4282 against 0.4302, 1M: 0.5369 against 0.5393).

## Not covered / not verified

- No `transform` (projecting new cells), no supervised UMAP, no DensMAP, no output metric other than Euclidean.
- Real-data quality above 20k cells was not re-measured on 2026-12-15 (the regression suite only times bmmc69k); the last
  quality comparison on bmmc69k (deterministic within umap-learn's noise) is from 2026-12-14/15 on the branch `fix-det-scale`
  (`docs/scaling.md`, "Real data"). Above 69k no real set exists locally. On synthetic data the deterministic mode is
  0.0024 kNN-preservation (0.45 %) below parallel at 1M and 0.0020 at 500k, unexplained (`docs/scaling.md`); the 1M
  trust (0.9884 / 0.9893) is 0.002 below the earlier post-fix experiments for both modes, probably init and sampling
  noise, not isolated. umap-learn was not run at 500k and 1M (and not re-run at 100k / 250k).
- Layouts are not bit-equal to umap-learn's (different RNG and edge order); the global arrangement can differ
  between runs of any UMAP (umap-learn itself spans Procrustes 0.005-0.13 from one init).
- Spectral init above 2 x `n_components` components uses a grid or supplied centroids, not umap-learn's exact rule.
- The spectral solver is accurate to about 1e-4 (umap-learn's own tolerance); from 100k cells a multilevel start with
  tolerance 1e-5 is used.
- Peak memory was measured per process with `/usr/bin/time` (re-measured 2026-12-15, unchanged); the parallel-mode and
  deterministic-mode setup buffers could be reduced further.
- Timings come from a shared host at load 14-30; deterministic mode with 20 rounds costs about 5-25 % more than the
  16-round build on the small sets (same-minute comparison, `docs/regression.md`).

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
