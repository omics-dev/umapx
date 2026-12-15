# umapx at 100k to 1M cells

Run on 2026-12-14/15, branch `verify-scale` (main plus `sgd::index_limits_ok`), release build, 128-core host (shared: other
jobs ran during the measurements, load average 20-100, so times scatter by up to 50 %; the tables give the fastest of the
repeats and say so). Raw lines and scripts stay out of the repo (`$TMPDIR/umapx-scale/`).

## Data: synthetic, for timing and memory only

The largest real prepared set is bmmc69k (69,243 cells); the other local sets are smaller (`scdeeptools/data/README.md`:
shareseq GM12878 rep3 67,418 ATAC cells, skin 34,774). So the inputs are synthetic and say nothing about biological
quality:

* 1,000,000 points in 50-D made from the bmmc69k `obsm/X_pca` (read in place): pick a random cell `a`, one of its 5 exact
  nearest neighbours `b`, `x = X[a] + u (X[b] - X[a]) + noise`, `u ~ U(0,1)`, noise sd = 0.1 x median 1-NN distance / sqrt(50).
  The 100k / 250k / 500k sets are the first N rows of the same draw.
* kNN, k = 16 including self first: pynndescent 0.5 (64 threads, approximate; 17.5 s / 18.0 s / 19.4 s / 58.4 s for
  100k / 250k / 500k / 1M, not counted in the umapx times). Recall@16 against exact brute force on 1000 random queries
  per size: 0.9948 / 0.9968 / 0.9977 / 0.9998. `cellNeighbors-rs` was not used: it reads and writes an AnnData zarr store, and
  pynndescent was enough (and k = 16 incl. self is what the CLI wants).
* Connected components of the kNN graph: 1 at 100k, 250k, 500k; 2 at 1M (999,984 + 16 cells). Both are handled by the
  multi-component spectral layout, no random-init fallback occurred in any run (stderr empty in all runs).
* Graph edges after symmetrisation: 19,126,886 at 1M (19.1 per cell).

## Results (umapx, seed 0, min_dist 0.1, 200 epochs, k = 16)

Deterministic (`--mode deterministic`, 16 rounds), 16 threads; peak RSS from `tools/peakmem.py` (GNU time):

| cells | graph s | init s | SGD s | total s (best of 2-3) | peak MB | MB / 1000 cells |
|---|---|---|---|---|---|---|
| 100k | 0.7 | 1.2 | 10.3 | 12.2 | 325 | 3.3 |
| 250k | 1.5 | 6.9 | 22.4 | 30.8 | 795 | 3.2 |
| 500k | 4.3 | 13.9 | 37.5 | 55.8 | 1448 | 2.9 |
| 1M | 3.4 | 42.8 | 80.1 | 126.5 | 2527 | 2.5 |

Parallel (Hogwild, `--mode parallel`), 16 threads:

| cells | graph s | init s | SGD s | total s (best of runs) | peak MB |
|---|---|---|---|---|---|
| 100k (3 runs: 7.0, 9.8, 19.7) | 0.3 | 1.2 | 5.6 | 7.0 | 196 |
| 250k (2 runs) | 1.1 | 5.3 | 15.8 | 22.2 | 434 |
| 500k (2 runs: 40.5, 57.0) | 1.4 | 11.1 | 28.0 | 40.5 | 860 |
| 1M (1 run) | 6.8 | 57.0 | 52.9 | 116.8 | 1577 |

Threads (deterministic unless noted; one run each):

| cells | 1 thread | 4 threads | 16 threads (best) | 32 threads |
|---|---|---|---|---|
| 250k det | 195 s | 75.7 s | 30.8 s | - |
| 250k par | 112 s | 53.3 s | 22.2 s | - |
| 500k det | - | 163.6 s | 55.8 s | - |
| 500k par | - | 125.5 s | 40.5 s | - |
| 1M det | skipped (about 30 min, 4x the 4-thread time) | 438 s (init 145, SGD 284) | 126.5 s | 81.3 s (init 32, SGD 45) |

One thread at 500k and 1M was skipped: the 4-thread run at 1M already takes 7.3 min.

Scaling exponent (log-log slope between 100k and 1M, deterministic, 16 threads, best runs): total 1.02 (12.2 s to
126.5 s), SGD 0.89 (10.3 to 80.1 s), graph 0.7 (noisy), **spectral init 1.55** (1.2 to 42.8 s). Memory is linear, 2.5-3.3 MB
per 1000 cells (parallel 1.6-2.0). The deterministic peak is 1.6x the parallel one, as predicted in docs/regression.md
(112 bytes per edge: 19.1M edges x 112 = 2.1 GB of the 2.5 GB). Compared with the 69k figures in regression.md (3.5 MB / 1000
cells deterministic) nothing is worse at scale.

SGD is nearly linear in n (it is edges x epochs, 200 epochs at every size above 10k). The spectral init is the stage that
grows faster than linear and is 34 % of the total at 1M (parallel mode: 49 %).

## Spectral init at scale

`UMAPX_INIT_TRACE=1` prints the LOBPCG iterations (tolerance 1e-6 on the residual, converged every time; nothing fell back):

| cells (largest component) | iterations | init s, 16 threads | s / iteration |
|---|---|---|---|
| 100k | 187 | 1.13 | 0.006 |
| 250k | 233 | 3.15 | 0.014 |
| 500k | 376 | 10.5 | 0.028 |
| 1M (999,984) | 623 | 49.5 (40.7 on a quieter run) | 0.079 (0.065) |

The iteration count grows like n^0.6 (the spectral gap of a kNN graph shrinks with n) and the cost per iteration like n^1.3
(more than linear: cache misses on the 19M-entry matrix). Iterations are identical for every thread count. Init time at 1M
by threads (the solver caps its own pool at `min(threads, n / 1000, 32)`; the 64 and 128 rows come from a temporary build with
that cap raised to 128, not committed): 4 threads 145 s, 16: 40.7 s, 32: 32.3 s, 64: 24.9 s, 128: 30.2 s. Raising the cap
is therefore worth at most 1.3x and was not done.

Finding (as first written; superseded by "Faster spectral init" below, where 1e-4 is measured on the layout and rejected): the init tolerance `TOL = 1e-6` is much tighter than the
SGD needs (umap-learn's ARPACK uses 1e-4 and starts the SGD from a noisy init anyway). With `TOL = 1e-4` (temporary build,
not committed) the iterations at 1M drop 623 to 297 and the init from 40.7 s to 18.9 s; at 250k 233 to 135 and 3.15 s to
1.7 s. Layout quality with the looser init was not measured. This is the most effective change for the 250k to 1M range;
it needs the regression suite to decide.

## Faster spectral init (branch `perf-init-scale`; addresses finding 1)

Graphs (largest connected component) of at least 100 000 vertices now start LOBPCG from a multilevel guess and stop at
a residual of 1e-5 instead of 1e-6; smaller graphs take the old path unchanged (fixture tests, brain10k k16/k12,
bmmc 20k and bmmc69k print the same errors to the last digit as before: `tests/init.rs`, ignored tests with
`UMAPX_GRAPH_DIR` / `UMAPX_TAGS`).

What changed (`src/lobpcg.rs`, `src/init.rs`):

* **Multilevel start** (`aggregate`, `coarsen`): plain aggregation (a free vertex, in index order, takes its up to 11
  strongest free neighbours; leftovers join their strongest neighbour; serial, about 12 vertices per aggregate), Galerkin
  coarse graph `D_c^-1/2 P^T A P D_c^-1/2` built in parallel in fixed row blocks (every row is summed by one thread in a
  fixed order), repeated until at most 4000 vertices (1M: 999 984 to 108 783 to 18 437 to 2 310, 0.2-0.3 s). LOBPCG runs
  on each level from the prolongated block (`y_f = sd_f y_c[agg] / sd_c[agg]`, `sd = sqrt(degree)`), to residual 1e-4 or
  at most 150 iterations (the coarsest from a random block). The fine solve then needs 51 / 58 / 74 / 96 iterations
  (100k / 250k / 500k / 1M) instead of 187 / 233 / 376 / 623; the coarse levels cost 0.2-0.7 s at 1M. With the old 1e-6
  tolerance the multilevel start alone gives 110 iterations at 250k and 219 at 1M (1M: 11 s against 33-46 s).
* **Tolerance 1e-5** for these graphs (accuracy and layout evidence below; 1e-4 is rejected).
* The matrix is still `f64`; `f32` values and a block width `dim + 2 .. dim + 3` were tried and rejected (no measurable
  time gain, host too loaded to resolve below 10 %; narrower blocks need more iterations: 96 / 82 / 70 at 250k for
  width 4 / 5 / 6).
* `init.rs`: the thread cap rises from 32 to 64 for n >= 500 000 (1M: 5.1 s instead of 6.2 s, twice); the component
  subgraph copy (1.06 s serial at 1M, which is the multi-component case: 999 984 + 16 cells) is parallel (0.03 s); the
  normalised weights are filled in parallel.
* Determinism: nothing depends on the thread count (fixed row blocks, serial aggregation, per-row sorted merges).
  1M cells, 4 / 16 / 128 threads: byte-identical embeddings (md5 `e9fb49c9...`); `tests/init.rs`
  `large_graph_is_thread_count_independent_and_converged` (100 000 vertices, 1 / 4 / 16 threads) and the unit tests in
  `src/lobpcg.rs` cover it.

Init time (`spectral_init`, dim 2, seed 0, `examples/init_scale.rs`; the pool is capped at min(threads, n / 1000, 32 or
64); host shared, load 60-110, so base and new binaries were run interleaved and the table gives the median of the
runs, range in brackets):

| cells | before s | after s | speed-up | fine iterations before / after |
|---|---|---|---|---|
| 100k | 1.05 (0.98-1.10; one run 3.5) | 0.41 (0.37-0.53) | 2.6x | 187 / 51 |
| 250k | 2.69 (2.35-2.92) | 0.91 (0.82-0.94; one run 2.8) | 3.0x | 233 / 58 |
| 500k | 8.1 (7.9-8.4) | 1.9 (1.7-1.95; one run 3.0) | 4.2x | 376 / 74 |
| 1M | 41 (31.6-50.1, 4 runs) | 6.7 (6.6-6.9, 4 runs) | 6.1x | 623 / 96 |

1M by thread count (new): 4 threads 22.8 s (was 145 s), 16 threads 7.1 s (was 40.7 s), 128 cores available (pool of 64)
4.2 s. Counted by stage at 1M (128 cores): connected components 0.33 s (serial DFS), coarsening 0.2-0.3 s, coarse levels
about 0.5 s, fine solve 5.0 s (96 iterations, 0.05 s each).

Accuracy against a tight solve (tolerance 1e-8: 100k 1027 iterations, 250k 2 216, 1M stopped by the 5 000 iteration
limit at residual 2.4e-8), largest component, columns sign-aligned: relative L2 error per column, and the sine of the
largest principal angle between the 2-D column spaces:

| cells | before (1e-6) | after (1e-5 + multilevel) | multilevel only, 1e-6 | multilevel, 1e-4 |
|---|---|---|---|---|
| 100k | 1.0e-4 / 1.2e-4 (sin 1.2e-4) | 4.1e-4 / 3.5e-4 (5.2e-4) | - | 3.9e-3 / 5.7e-3 (5.3e-3), plain solver at 1e-4 |
| 250k | 2.6e-4 / 1.8e-4 (2.7e-4) | 7.0e-4 / 6.8e-4 (8.7e-4) | 2.2e-4 / 2.3e-4 (2.9e-4) | 1.2e-2 / 8.1e-3 (1.3e-2) |
| 1M | 8.5e-4 / 5.4e-4 (9.6e-4) | 2.9e-3 / 3.0e-3 (3.1e-3) | 4.6e-4 / 6.4e-4 (6.6e-4) | 7.5e-2 / 5.6e-2 (6.2e-2) |

The error of a residual tolerance is about residual / gap, so
it grows with n at a fixed tolerance. The two wanted eigenvalues of `L = I - M` are 3.2e-4 / 3.5e-4 (100k), 1.8e-4 /
1.9e-4 (250k) and 3.8e-5 / 4.1e-5 (1M; `UMAPX_INIT_TRACE=1` prints them), within 8 % of each other, which is why the
eigenvectors are so sensitive. umap-learn's ARPACK `tol = 1e-4` is relative to the eigenvalue (scipy `eigsh`: the
stopping test is on the Ritz estimate `<= tol * |lambda|`, quoted from memory, not re-checked), which for these `lambda`
means a residual of about 4e-9 at 1M: the earlier remark that "umap-learn also uses 1e-4" does not justify an absolute
1e-4 here.

Downstream layout (umapx deterministic SGD, 200 epochs, 16 threads, from the given init, plus `1e-4` noise; synthetic
data, so self-consistency only: `knn_pres` over the first 200k cells, `trust` k = 15 over 2000 random query cells,
Procrustes disparity against the layout from the tight init with the same SGD seed). "ml 1e-5" etc. are the multilevel start
at that tolerance (an earlier setting of the coarse levels: tolerance 1e-3, 60 iterations; the final settings change the
start, not the tolerance or the accuracy: see the accuracy row above); "before" = old path at 1e-6.

| cells, SGD seed | init | knn_pres | trust | Procrustes vs tight |
|---|---|---|---|---|
| 250k, 0 | tight | 0.3215 | 0.9929 | - |
| 250k, 0 | before (1e-6) | 0.3224 | 0.9930 | 0.006 |
| 250k, 0 | ml 1e-6 | 0.3205 | 0.9929 | 0.013 |
| 250k, 0 | ml 1e-5 | 0.3224 | 0.9931 | 0.008 |
| 250k, 0 | ml 1e-4 | 0.3215 | 0.9927 | 0.100 |
| 250k, 1 | tight / ml 1e-6 / ml 1e-5 / ml 1e-4 | 0.3202 / 0.3215 / 0.3219 / 0.3230 | 0.9925 / 0.9927 / 0.9931 / 0.9922 | - / 0.010 / 0.013 / 0.092 |
| 1M, 0 | tight | 0.5204 | 0.9859 | - |
| 1M, 0 | before (1e-6) | 0.5218 | 0.9877 | 0.077 |
| 1M, 0 | ml 1e-6 | 0.5221 | 0.9882 | 0.078 |
| 1M, 0 | ml 1e-5 | 0.5212 | 0.9880 | 0.080 |
| 1M, 0 | ml 1e-4 | 0.5211 | 0.9911 | 0.266 |
| 1M, 1 | tight / ml 1e-6 / ml 1e-5 | 0.5208 / 0.5210 / 0.5209 | 0.9861 / 0.9869 / 0.9873 | - / 0.079 / 0.083 |

Seed noise of the SGD alone (same init, seeds 0 and 1): Procrustes 0.014-0.035 at 250k, 0.110-0.114 at 1M; the
differences of 1e-6 and 1e-5 inits are inside it (0.008-0.013 at 250k, 0.077-0.083 at 1M, the old path already differs from the tight init by 0.077) and the
metrics move by at most 0.002 (`knn_pres`) / 0.002 (`trust`, the tight init is the lowest at 1M). The 1e-4 init, by contrast, lands in a
different global arrangement (Procrustes 0.09-0.10 at 250k, 0.27 at 1M, above the seed noise; at 1M ml 1e-4 vs before 0.28),
so `1e-4` is rejected although it halves the iterations again. Check with the committed settings (coarse levels 1e-4 /
150 iterations, tolerance 1e-5, seed 0): 250k `knn_pres` 0.3215, `trust` 0.9928, Procrustes vs tight 0.012; 1M 0.5212 /
0.9875, Procrustes 0.084 (tight: 0.3215 / 0.9929 and 0.5204 / 0.9859).

Rejected or not done: absolute tolerance 1e-4 (layout differs, see above); f32 matrix values; narrower blocks;
Chebyshev / power smoothing of the prolongated block (a scipy LOBPCG prototype on 100k, 2 / 5 / 10 smoothing steps: fine
iterations 64 to 62 / 61 / 58, under 10 %); locking converged vectors and a cheaper deflation (not tried: the criterion
already looks at the 2 wanted vectors only, and the trivial vector is one `gram` per refresh); raising the thread cap
beyond 64 (the earlier table above: 128 threads were slower than 64). The serial DFS for the components (0.33 s at 1M) is
now the largest cost outside the solver.

## Determinism at scale

* Deterministic mode, 1M cells, seed 0: the layouts from 4, 16 and 32 threads are byte-identical (md5 `b0c79b5f...`; the
  16-thread file is the second 16-thread run, so a rerun is identical too). 500k: 4 and 16 threads identical; 250k: 4 and 16
  threads identical, and a rerun at 16 threads identical. 250k with 1 thread: not compared (the 1-thread layout file was not
  kept apart from the 16-thread one).
* Parallel mode is Hogwild and not reproducible; not expected to be.

## Quality on the synthetic data (self-consistency only)

Against the input kNN (the 15 non-self neighbours, which are pynndescent's, recall >= 0.99): `knn_pres` = mean fraction of
them among the 15 nearest in 2-D (all cells); `trust` = trustworthiness, k = 15, over a random subsample of 2000 query cells
(exact high-D ranks of their 2-D neighbours against all N cells). umap-learn 0.5.12 (parallel, unseeded, spectral init, 16 threads) on the same kNN:

| cells | umapx-det knn_pres / trust | umapx-par | umap-learn |
|---|---|---|---|
| 100k | 0.2735 / 0.9921 | 0.2732 / 0.9923 | 0.2732 / 0.9927 |
| 250k | 0.3228 / 0.9936 | 0.3240 / 0.9937 | 0.3230 / 0.9934 |
| 500k | 0.4250 / 0.9904 | 0.4302 / 0.9935 | not run |
| 1M | 0.5246 / 0.9870 (seed 1: 0.5261 / 0.9883) | 0.5415 / 0.9910 (seed 1: 0.5399 / 0.9899) | not run |

Up to 250k umapx (both modes) equals umap-learn. At 500k and 1M the deterministic layout is **worse than parallel**:
knn_pres -0.005 / -0.017 and trust -0.003 / -0.004 (1M: two seeds each, the gap is consistent). More rounds do not close it
(1M, `examples/sgd_eval`, same init file: 16 rounds seed 0 0.5246, seed 1 0.5261; 48 rounds 0.5278 / 0.9878; 1 round 0.4094 /
0.9646). The cause is not established; I did not check umap-learn at 500k and 1M (too slow, see below), so it is also possible that
this synthetic data (dense interpolations, many near-duplicates) exaggerates a property of the Jacobi rounds (a vertex with
many incident edges collects all their displacements within one round). On the real bmmc69k deterministic equals umap-learn
within its seed noise (docs/regression.md). Real-data quality above 69k could not be measured: no larger real set exists locally.

## umap-learn at 100k and 250k (single run, parallel, 16 numba threads, same kNN)

| cells | warm fit s | wall s (incl. import and JIT) | peak MB | umapx-det total s / peak MB |
|---|---|---|---|---|
| 100k | 142.8 | 186.3 | 826 | 12.2 / 325 |
| 250k | 250.3 | 293.5 | 1767 | 30.8 / 795 |

umapx deterministic is 12x (100k) and 8x (250k) faster in-tool and uses 40-45 % of the memory (umap-learn single runs on a loaded host; the 100k warm fit is
the slower per cell, so these ratios are rough). 500k and 1M for umap-learn: skipped (at 250k it already takes 4 min; the
extrapolation is 10-30 min and tens of GB).

## Overflow review (src/graph.rs, src/sgd.rs, src/init.rs, src/npy.rs)

* Vertex ids, CSR column indices and `Edge.head / tail` are `u32`: fine below 4.29e9 cells. `npy::to_u32` rejects values that do
  not fit; the CLI and `graph.rs` reject neighbour ids `>= n`.
* `Edge.id` (`edges.len() as u32`, also the counter-based RNG key) and the per-round incidence lists (`e as u32`) wrap silently
  beyond 2^32 - 1 edges, about 225M cells at 19 edges per cell (and 56 B per edge: 240 GB for the edge vector alone). Fixed:
  `optimize_layout` now asserts `index_limits_ok(n, nnz)` (n and the number of graph entries below `u32::MAX`; a panic instead of a wrong layout).
* `u32::MAX` is only used as a sentinel (the "no head yet" marker in `deterministic()` and the unvisited label in
  `connected_components`); with n below `u32::MAX` it cannot collide with a vertex.
* `draw()`: `(r * n) >> 32` with a 32-bit `r` is exact for n below 2^32; the negative samples are therefore not
  biased at 1M (resolution 2^-32 of the range).
* `usize` offsets (`indptr`, `head_ptr`) are 64-bit; `n * k`, `n * dim` do not overflow.
* `Edge.next` etc. are f64: epoch counters are exact far beyond any epoch count.
* The one practical limit is memory, not integer width: deterministic mode needs about 2.5 KB per cell (2.5 GB at 1M, so 25 GB
  at 10M cells), the parallel mode 1.6 KB. Sharing the displacement buffers across rounds and releasing the source edge
  vector (docs/regression.md, Concerns 3) would reduce this; not done.

## Findings, in order of importance

1. Spectral init grows as n^1.55: 1.2 s (100k) to 42.8 s (1M), a third of the deterministic total (half of the parallel total) at 1M; the iteration count grows
   as n^0.6. A looser tolerance (1e-4) halves it (measured iterations and times above), more threads help only to about 64.
   Fixed on branch `perf-init-scale` (multilevel start, tolerance 1e-5 from 100k cells, see "Faster spectral init"): 1M
   6.7 s instead of 41 s; 1e-4 turned out to change the layout and was not adopted.
2. Deterministic quality falls below parallel above 250k on the synthetic data (knn_pres -0.017, trust -0.004 at 1M); more
   rounds do not help. Not explained, not fixed; check on a real data set above 100k when one exists.
3. Deterministic mode costs 1.6x the memory and, at 16 threads, 1.1-1.7x the time of parallel mode (best runs) (SGD 80 s against 53 s at 1M; the
   host noise makes the time ratio rough).
4. Fixed: silent `u32` wrap of edge ids above 2^32 - 1 edges (assert; test `index_limits_stop_at_u32`).
5. No other scale bug found: no random-init fallback, no non-convergence, memory linear, deterministic output bit-identical across
   thread counts at 1M.

## Reproduce

```
CARGO_TARGET_DIR=$TMPDIR/cargo-target-umapx-scale cargo build --release --offline
# synthetic inputs and kNN, then per run (scripts in $TMPDIR/umapx-scale/scripts, not in the repo):
UMAPX_INIT_TRACE=1 umapx --knn-idx idx_1000000.npy --knn-dist dist_1000000.npy -o out.npy --threads 16 --mode deterministic
python -I tools/peakmem.py --selftest      # the peak-RSS method
cargo test --release --offline --test scale    # CI-sized checks: u32 limits, 12k cells identical for 1/3/8 threads
```
