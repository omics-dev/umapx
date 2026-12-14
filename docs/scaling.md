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

Finding (not fixed, would change the fixture-tested solver output): the init tolerance `TOL = 1e-6` is much tighter than the
SGD needs (umap-learn's ARPACK uses 1e-4 and starts the SGD from a noisy init anyway). With `TOL = 1e-4` (temporary build,
not committed) the iterations at 1M drop 623 to 297 and the init from 40.7 s to 18.9 s; at 250k 233 to 135 and 3.15 s to
1.7 s. Layout quality with the looser init was not measured. This is the most effective change for the 250k to 1M range;
it needs the regression suite to decide.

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
   Not changed.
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
