# umapx regression against umap-learn and umap-rs

The first section ("Refreshed run on `main` 0787840", 2026-12-15) is the current one and the source of the README
numbers. Everything after it is the history of earlier runs (2026-12-14, `feat-cli` and later commits) and is kept for
the investigations; where its numbers differ from the refreshed section, the refreshed section wins.

Setup of all runs: umap-learn 0.5.12, patched umap-rs 0.4.5 (`fixed` variant of the evaluation lib). The exact graph of
the prepared stores (first 16 columns, self first), min_dist 0.1, spread 1, 16 threads, seeds 0, 1, 2. 128-core shared
host. Raw runs and the full report stay out of the repo (`$TMPDIR/umapx-reg/`; the refreshed report was copied to
`$TMPDIR/umapx-refresh/regression_report.md`).

Commands:

```
cd /scratch/local/nano/home/bioinfo/umapx
CARGO_TARGET_DIR=$TMPDIR/cargo-target-umapx-cli cargo build --release --offline
/scratch/local/nano/home/bioinfo/scdeeptools/.venv/bin/python -I tools/regression.py          # full, about 14 min
/scratch/local/nano/home/bioinfo/scdeeptools/.venv/bin/python -I tools/regression.py --quick  # smoke test, 4 min
CARGO_TARGET_DIR=$TMPDIR/cargo-target-umapx-cli cargo test --release --offline
CARGO_TARGET_DIR=$TMPDIR/cargo-target-umapx-cli cargo clippy --all-targets --offline -- -D warnings
```

Tools: `umapx-det` / `umapx-par` = `umapx --mode deterministic|parallel --init-kind spectral`; `learn-seeded` =
umap-learn spectral init `random_state=seed` (single-threaded SGD); `learn-unseeded` = `random_state=None` (parallel,
three repeated runs); `rs-random` / `rs-pca` = patched umap-rs with random / PCA init. Quality: knn_pres, trust,
purity_label, sil_label, sil_leiden (lib `quality`, all higher is better).

## Refreshed run on `main` 0787840 (2026-12-15)

umapx at `main` 0787840: multilevel spectral init from 100k cells, 20-round forward/backward deterministic SGD,
`validate_knn`, `n_components`, graph options. Nothing in this section predates those changes.

Full suite, 16 threads, seeds 0-2, k=16, min_dist 0.1 (command: `python -I tools/regression.py --bin <release umapx>`,
842 s). Load average (`uptime`, 1 / 5 / 15 min) at the start 13.6 / 14.2 / 13.2, at the end 20.7 / 18.8 / 17.4: a shared
host, so the times below carry noise of tens of percent. Quality is the mean of the three seeds; times are `in-tool`
seconds, mean of the three seeds (umapx total; umap-learn warm fit); wall times including umap-learn's import and JIT
are 17-26 s on these sets. "Previous" = the old "Final run" at commit 8accdf3 (below, historic).

| set | tool | knn_pres | trust | purity_label | in-tool s | previous in-tool s |
|---|---|---|---|---|---|---|
| brain10k | umapx-det | 0.2196 | 0.9318 | 0.8326 | 1.87 | 1.3 |
| brain10k | umapx-par | 0.2200 | 0.9321 | 0.8331 | 1.21 | 0.7 |
| brain10k | learn-seeded | 0.2175 | 0.9315 | 0.8336 | 6.35 | 6.2 |
| brain10k | learn-unseeded | 0.2183 | 0.9316 | 0.8334 | 1.54 | 1.6 |
| brain10k | rs-pca (patched) | 0.2229 | 0.9316 | 0.8328 | 0.85 | 0.5 |
| bmmc | umapx-det | 0.2334 | 0.9850 | 0.7927 | 2.92 | 2.1 |
| bmmc | umapx-par | 0.2329 | 0.9847 | 0.7930 | 1.43 | 1.1 |
| bmmc | learn-seeded | 0.2324 | 0.9852 | 0.7946 | 11.66 | 11.4 |
| bmmc | learn-unseeded | 0.2326 | 0.9851 | 0.7930 | 2.45 | 2.6 |
| bmmc | rs-pca (patched) | 0.2351 | 0.9849 | 0.7928 | 1.28 | 0.9 |

Quality against umap-learn's six runs (3 seeded + 3 unseeded; the range is min..max; sd of the three umapx seeds in the
full report):

| set | metric | umapx-det | umapx-par | umap-learn range |
|---|---|---|---|---|
| brain10k | knn_pres | 0.2196 | 0.2200 | 0.2171..0.2195 |
| brain10k | trust | 0.9318 | 0.9321 | 0.9311..0.9323 |
| brain10k | purity_label | **0.8326** | 0.8331 | 0.8332..0.8341 |
| bmmc | knn_pres | 0.2334 | 0.2329 | 0.2318..0.2328 |
| bmmc | trust | 0.9850 | **0.9847** | 0.9850..0.9854 |
| bmmc | purity_label | 0.7927 | 0.7930 | 0.7912..0.7950 |

- **Marginally outside the range (bold): brain10k det purity_label 0.8326 (range 0.8332..0.8341, -3.0 umap-learn sd,
  0.0006 absolute; the previous run gave 0.8342, so the seed-to-seed spread of umapx itself, +-0.0010, covers it) and
  bmmc par trust 0.9847 (range 0.9850..0.9854, -3.1 sd, 0.0003 absolute; the previous run gave 0.9850).** Both are
  tiny, in the direction of "worse", and the criterion is strict (umap-learn's three-seed sd is 0.0001-0.0004; patched
  umap-rs is flagged on the same purity metric at -2.4 sd). Not treated as a regression, but not hidden: the
  deterministic mode's bmmc purity is also 0.0010 below the previous run's. The other metrics are inside the range or
  above it (knn_pres above on both sets, better).
- Determinism: umapx deterministic, same seed, bit-identical layout on rerun and between 4 and 16 threads on both sets
  (Procrustes 3e-30 on brain10k, 1.3e-29 on bmmc; bit-identical flag 1.0). umapx parallel differs between runs
  (Procrustes 0.13-0.22 on brain10k, 0.05-0.09 on bmmc).
- Agreement with umap-learn (Procrustes, mean of 9 pairs): brain10k det 0.170 (baseline learn-seeded seed-vs-seed
  0.089..0.177, within), par 0.131 (within); bmmc det 0.041, par 0.063 (baseline 0.004..0.017; outside it, as in
  every earlier run, see "SGD quality investigation": umap-learn's own spread from one init is 0.005-0.129).
- umapx stage times (deterministic, brain10k, seeds 0-2): graph 0.05-0.06 s, init 0.22-0.32 s, SGD 1.49-1.65 s; bmmc:
  graph 0.12 s, init 0.22-0.26 s, SGD 2.48-2.63 s. Curve parameters at min_dist 0.1: a 1.57694, b 0.89506, 200 epochs.
- min_dist 0.4 / 0.8 on brain10k: umapx a, b equal umap-learn's (relative difference 8e-8 / 1.8e-7 and 4.8e-6 / 2.2e-6;
  0.766874/1.222564 and 0.23206/1.68124); patched umap-rs uses a=1.2964, b=0.9806 and a=0.9313, b=0.9007; unpatched
  umap-rs collapses (trust 0.71). umapx-det vs learn-seeded: min_dist 0.4 knn_pres 0.2170 / 0.2169, trust 0.9289 /
  0.9286; min_dist 0.8 knn_pres 0.2050 / 0.2012, trust 0.9261 / 0.9209 (umapx first).
- bmmc69k (69,243 cells, one run per tool, wall s): umapx-det 8.6, umapx-par 4.9, learn-unseeded 27.0, learn-seeded
  59.7, rs-random 4.1, rs-pca 3.8 (previous: 6.8, 3.7, 25.7, 64.4, 4.0, 3.7). Quality at 69k was not part of this suite
  (it only times); knn_overlap vs learn-seeded: det 0.309, par 0.335.
- Peak RSS per process: see "Peak memory" below (umapx 2-4 MB / 1000 cells, umap-learn 10-42).

**Time versus the previous run: umapx is slower on the small sets, and this was checked, not assumed.** Deterministic
mode is 1.3 -> 1.87 s (brain10k, +44 %) and 2.1 -> 2.92 s (bmmc, +39 %), parallel 0.7 -> 1.21 s and 1.1 -> 1.43 s, in a
suite run at load 14-21, while umap-learn's own times did not move (6.2 / 11.4 vs 6.35 / 11.66 s seeded). The old binary
(commit 8accdf3, built into `$TMPDIR/cargo-target-umapx-refresh-old`) was therefore run interleaved with the new one on
the same stored graphs, 16 threads, seed 0, load 14-25 (4 repeats, 3 for bmmc69k; min and the median of the repeats):

| set, mode | old 8accdf3 min / median s | new 0787840 min / median s |
|---|---|---|
| brain10k det | 1.26 / 1.68 | 1.64 / 1.76 |
| brain10k par | 0.83 / 0.96 | 0.74 / 1.03 |
| bmmc det | 1.97 / 2.35 | 2.70 / 2.89 |
| bmmc par | 1.20 / 1.45 | 1.22 / 1.29 |
| bmmc69k det | 7.31 / 7.71 | 8.03 / 8.08 |
| bmmc69k par | 4.92 / 4.95 | 4.10 / 4.63 |

So on the same host in the same minutes the parallel mode is unchanged, and the deterministic mode costs +5 % (brain10k)
to +23 % (bmmc) at the median (+5-10 % at 69k): the price of 20 instead of 16 rounds (documented in `src/sgd.rs`:
"more rounds ... cost time"), below the 30 % threshold, and the rest of the gap to the old table (1.3 / 2.1 s) is load.
At 100k to 1M the new build is faster than the old measurements (`docs/scaling.md`: 1M deterministic 126.5 -> 95.8 s)
because of the multilevel init. Three more repeats of the three sets at load 30-38 (and again at 18-25) gave brain10k
det 1.9-2.0 s, bmmc det 2.7-3.0 s, bmmc69k det 6.5-8.6 s, bmmc69k par 5.0-5.2 s: the same picture. The old table's
0.7 / 1.1 s parallel figures were taken on a quieter host and cannot be reproduced at today's load with either binary.

Memory: unchanged against the previous run, see "Peak memory" (refreshed table).

## Previous final run on `main` 8accdf3 (HISTORIC: 16-round deterministic SGD, fast spectral init, 2026-12-14)

Superseded by the refreshed section above (kept for comparison; "previous" column there). 836 s, same suite.

| set | tool | knn_pres | trust | purity_label | in-tool s |
|---|---|---|---|---|---|
| brain10k | umapx-det | 0.2192 | 0.9319 | 0.8342 | 1.3 |
| brain10k | umapx-par | 0.2196 | 0.9316 | 0.8332 | 0.7 |
| brain10k | learn-seeded | 0.2175 | 0.9315 | 0.8336 | 6.2 |
| brain10k | learn-unseeded | 0.2188 | 0.9313 | 0.8333 | 1.6 |
| brain10k | rs-pca (patched) | 0.2216 | 0.9318 | 0.8335 | 0.5 |
| bmmc | umapx-det | 0.2327 | 0.9850 | 0.7937 | 2.1 |
| bmmc | umapx-par | 0.2324 | 0.9850 | 0.7935 | 1.1 |
| bmmc | learn-seeded | 0.2324 | 0.9852 | 0.7946 | 11.4 |
| bmmc | learn-unseeded | 0.2331 | 0.9851 | 0.7927 | 2.6 |
| bmmc | rs-pca (patched) | 0.2350 | 0.9848 | 0.7948 | 0.9 |

bmmc69k wall s: umapx-det 6.8, umapx-par 3.7, learn-unseeded 25.7, learn-seeded 64.4, rs-random 4.0, rs-pca 3.7.
Both umapx modes were within umap-learn's range on all metrics then.

## Quality (HISTORIC: mean over 3 runs; run before the init speedup, after the `fix(sgd)` round-assignment change, see "SGD quality investigation")

brain10k (n=10 043):

| tool | knn_pres | trust | sil_label | purity_label | sil_leiden |
|---|---|---|---|---|---|
| umapx-det | 0.2173 | 0.9312 | 0.1195 | 0.8331 | 0.3255 |
| umapx-par | 0.2187 | 0.9320 | 0.0926 | 0.8333 | 0.3347 |
| learn-seeded | 0.2175 | 0.9315 | 0.0633 | 0.8336 | 0.3268 |
| learn-unseeded | 0.2192 | 0.9317 | 0.2069 | 0.8334 | 0.3409 |
| rs-random | 0.2179 | 0.9323 | -0.0537 | 0.8327 | 0.2607 |
| rs-pca | 0.2217 | 0.9320 | 0.2143 | 0.8327 | 0.3543 |

bmmc (n=19 999):

| tool | knn_pres | trust | sil_label | purity_label | sil_leiden |
|---|---|---|---|---|---|
| umapx-det | 0.2333 | 0.9851 | 0.1700 | 0.7933 | 0.4220 |
| umapx-par | 0.2333 | 0.9850 | 0.1750 | 0.7933 | 0.4252 |
| learn-seeded | 0.2324 | 0.9852 | 0.1731 | 0.7946 | 0.4271 |
| learn-unseeded | 0.2329 | 0.9851 | 0.1800 | 0.7933 | 0.4256 |
| rs-random | 0.2352 | 0.9847 | 0.1120 | 0.7918 | 0.3997 |
| rs-pca | 0.2353 | 0.9853 | 0.1774 | 0.7938 | 0.4248 |

## Time (HISTORIC, first run; mean of 3, seconds)

(First run, before the round-assignment fix. In the second run, on a more loaded host, umapx-det took 2.6 s on bmmc and 2.7 s
on brain10k, umapx-par 1.7 s and 2.0 s; controlled SGD timings are in "SGD quality investigation".)

"wall" is the whole process (umapx: npy load + fit + write; umap-learn: import + numba JIT warm-up + fit; umap-rs: load
store + fit), "in-tool" is umapx's `total`, umap-learn's warm `fit_s`, umap-rs's `total_s`.

| tool | brain10k wall | brain10k in-tool | bmmc wall | bmmc in-tool |
|---|---|---|---|---|
| umapx-det | 1.46 | 1.46 | 1.62 | 1.61 |
| umapx-par | 1.37 | 1.36 | 1.44 | 1.43 |
| learn-seeded | 20.25 | 6.45 | 24.87 | 11.41 |
| learn-unseeded | 16.91 | 1.65 | 17.26 | 2.34 |
| rs-random | 0.56 | 0.55 | 0.91 | 0.89 |
| rs-pca | 0.56 | 0.55 | 0.91 | 0.90 |

umapx breakdown (seconds, brain10k det seeds 0/1/2): graph 0.02-0.03, spectral init 0.64-1.11, SGD 0.53-0.66. Spectral
init is about half of umapx's time and varies the most between runs. Curve parameters at min_dist 0.1: a 1.57694, b 0.89506,
200 epochs, same as umap-learn.

bmmc69k (n=69 243, one run each, seed 0):

| tool | wall | in-tool | knn_overlap vs learn-seeded |
|---|---|---|---|
| umapx-det | 6.2 | 6.2 | 0.3395 |
| umapx-par | 5.1 | 5.1 | 0.3239 |
| learn-unseeded | 25.3 | 10.7 | 0.3575 |
| learn-seeded | 62.0 | 47.8 | - |
| rs-random | 3.4 | 3.3 | 0.2653 |
| rs-pca | 3.5 | 3.5 | 0.3558 |

## Peak memory

Method. The lib's `run_proc` forks from the Python driver (about 750 MB) and its `ru_maxrss` starts from the parent's
peak, so it read 750-815 MB for every tool (and the earlier 616 MB for umapx-det was just that artefact). `tools/peakmem.py`
instead runs every tool as `/usr/bin/time -v TOOL ...` (GNU time is a tiny process that forks and execs the tool, so the
`wait4` rusage, "Maximum resident set size", covers the tool and its reaped descendants only). `tools/regression.py` and
`tools/memory.py` both use it (they replace the lib's `run_proc`; the lib is not edited, so `run_learn` / `run_rs` use the
fix too). umap-learn's numba threads are in-process, so its peak includes the interpreter, numba and the warm-up.

Checks (`python -I tools/peakmem.py --selftest`): an empty Python reads 8 MB; Python+numpy allocating 100 / 500 MB reads
123 / 523 MB, identical in 3 repeats; with the driver itself holding 800 MB a trivial child still reads 8 MB.

Run (about 10 min; seed 0, 16 threads, k=16, min_dist 0.1, umap-learn spectral init, umap-rs patched with pca init):

    CARGO_TARGET_DIR=$TMPDIR/cargo-target-umapx-mem cargo build --release --offline
    NUMBA_CACHE_DIR=$TMPDIR/umaprs/numba-cache /scratch/local/nano/home/bioinfo/scdeeptools/.venv/bin/python -I tools/memory.py --bin <release umapx>

Refreshed run on `main` 0787840, 2026-12-15 (10.4 min; load average at the start 16.0 / 17.9 / 17.1, at the end 19.5 / 15.8 /
16.0). Peak RSS in MB (two runs per cell; per 1000 cells uses the mean; "previous" = the 2026-12-14 run at 8accdf3, whose
two runs follow in the next table):

| dataset (cells) | tool | run 1 | run 2 | MB / 1000 cells | previous MB / 1000 cells |
|---|---|---|---|---|---|
| brain10k (10 043) | umapx-det | 36 | 34 | 3.5 | 3.5 |
| brain10k | umapx-par | 20 | 23 | 2.2 | 2.4 |
| brain10k | learn-seeded | 420 | 424 | 42.0 | 41.9 |
| brain10k | learn-unseeded | 425 | 427 | 42.4 | 42.6 |
| brain10k | rs-pca | 34 | 36 | 3.5 | 3.4 |
| bmmc (19 999) | umapx-det | 60 | 67 | 3.2 | 3.4 |
| bmmc | umapx-par | 37 | 37 | 1.9 | 2.0 |
| bmmc | learn-seeded | 446 | 446 | 22.3 | 22.3 |
| bmmc | learn-unseeded | 452 | 451 | 22.6 | 22.6 |
| bmmc | rs-pca | 57 | 58 | 2.9 | 2.8 |
| bmmc69k (69 243) | umapx-det | 239 | 239 | 3.5 | 3.5 |
| bmmc69k | umapx-par | 139 | 145 | 2.1 | 2.1 |
| bmmc69k | learn-seeded | 661 | 656 | 9.5 | 9.5 |
| bmmc69k | learn-unseeded | 663 | 662 | 9.6 | 9.6 |
| bmmc69k | rs-pca | 172 | 174 | 2.5 | 2.5 |

No change: umapx deterministic 3.2-3.5 MB / 1000 cells, parallel 1.9-2.2, umap-learn 400+ MB floor. Raw output:
`$TMPDIR/umapx-refresh/mem.out`.

Previous run (HISTORIC, 2026-12-14, 8accdf3), peak RSS in MB, two independent runs:

| dataset (cells) | tool | run 1 | run 2 |
|---|---|---|---|
| brain10k | umapx-det / umapx-par | 35 / 27 | 35 / 22 |
| bmmc | umapx-det / umapx-par | 65 / 39 | 71 / 40 |
| bmmc69k | umapx-det / umapx-par | 241 / 147 | 250 / 147 |
| bmmc69k | learn-seeded / learn-unseeded / rs-pca | 658 / 662 / 173 | 659 / 663 / 174 |

Repeat spread: umap-learn within 1 MB; umapx and umap-rs within 5 % at 69k, a few MB (up to 20 % of 27-40 MB) on the
small sets, where thread-local allocator arenas matter. umap-learn has a fixed floor of about 400 MB (interpreter, numba,
sklearn) so its per-cell figure only becomes comparable at 69k; the marginal cost 10k to 69k is about 4 MB / 1000 cells.

umapx-det vs umapx-par: the real difference is 1.4-1.7x (+99 MB at 69k), not lower. The deterministic SGD keeps, per round,
a copy of the edges plus per-vertex incidence lists and per-edge displacement buffers; parallel mode keeps one edge list.

Estimate from the code (`src/sgd.rs`; m = retained edges, about the symmetrised graph's nnz, not measured; dim 2): `Edge` is 56 bytes (id, head, tail, four f64 counters, flag). Parallel: 56 m. Deterministic, steady state per
edge: 56 (edge) + 8 (head_idx, tail_idx) + 16 (dh, da, f32 x dim x 2) = 80 m, plus four pointer arrays of n+1 usize per
round: 2 x 8 n x 16 rounds = 256 n bytes (0.26 MB / 1000 cells, 18 MB at 69k). At setup the original edge vector and the
per-round copies coexist, so the peak is about 112 m + the graph. The 99 MB gap at 69k matches this order of magnitude.
Not measured separately: spectral init allocates, in f64, a few n x (dim+4) blocks (X, MX, residuals, packed copies;
n x 6 x 8 = 48 B / cell each, tens of MB at 69k at most) and the CSR graph costs about 8 B per nonzero plus 8 B per row; both
are below the SGD structures. The displacement buffers `dh`/`da` (16 B per edge, about 25 MB at 69k) are the only
"large per-round buffers" and could be shared across rounds (one scratch of the largest round's size), and the
`edges` vector could be released while the rounds are built (drop the 56 m double-count); together roughly 70 m bytes of the 112 m setup peak (estimate, not tried). `src/sgd.rs` was not changed.

## Determinism (HISTORIC table, 2026-12-14; the refreshed run reproduces it: 3e-30 and 1.3e-29, bit-identical)

Procrustes disparity between runs with the same seed (0 = identical):

| pair | brain10k | bmmc |
|---|---|---|
| umapx deterministic, rerun, 16 threads | 2e-30 (bit-identical) | 9e-31 (bit-identical) |
| umapx deterministic, 4 vs 16 threads | 2e-30 (bit-identical) | 9e-31 (bit-identical) |
| umapx parallel, 3 runs, pairwise | 0.110 / 0.121 / 0.171 | 0.017 / 0.094 / 0.106 |

## Between-tool agreement (mean over seed pairs, 3 seeds; baseline = umap-learn seeded, seed vs seed)

| pair | brain10k procrustes | brain10k knn_overlap | bmmc procrustes | bmmc knn_overlap |
|---|---|---|---|---|
| learn seeded vs learn seeded (baseline) | 0.124 | 0.392 | 0.0127 | 0.541 |
| learn unseeded vs learn unseeded | 0.197 | 0.411 | 0.0215 | 0.511 |
| umapx-det seed vs seed | 0.204 | 0.407 | 0.068 | 0.494 |
| umapx-par seed vs seed | 0.185 | 0.382 | 0.071 | 0.512 |
| umapx-det vs learn seeded | 0.192 | 0.397 | 0.078 | 0.501 |
| umapx-par vs learn seeded | 0.172 | 0.387 | 0.052 | 0.512 |
| rs-random vs learn seeded | 0.800 | 0.382 | 0.724 | 0.465 |
| rs-pca vs learn seeded | 0.772 | 0.405 | 0.388 | 0.533 |

## min_dist 0.4 and 0.8 on brain10k (seed 0)

umapx a, b against umap-learn's `find_ab_params`: min_dist 0.4 a 0.7668737 / 0.7668736, b 1.2225636 / 1.2225638
(relative difference 8e-8, 2e-7); min_dist 0.8 a 0.23206162 / 0.23206273, b 1.6812353 / 1.6812316 (relative difference
4.8e-6, 2.2e-6; float32 storage alone would give about 1e-7, so the two curve fits differ in the sixth digit). umap-rs (both variants) uses a, b = 1.2964, 0.9806 for 0.4 and 0.9313, 0.9007 for 0.8:
wrong. The `asis` build collapses (trust 0.71, silhouette negative); the `fixed` build looks fine on metrics but its
curve is not the requested one.

| min_dist | tool | procrustes vs learn | knn_pres | trust | sil_label | purity_label | sil_leiden |
|---|---|---|---|---|---|---|---|
| 0.4 | umapx-det | 0.321 | 0.2117 | 0.9291 | 0.1077 | 0.8328 | 0.2881 |
| 0.4 | learn-seeded | 0 | 0.2169 | 0.9286 | 0.0132 | 0.8340 | 0.2946 |
| 0.4 | rs-fixed-pca | 0.758 | 0.2213 | 0.9303 | 0.2581 | 0.8337 | 0.3315 |
| 0.4 | rs-asis-pca | 0.975 | 0.0768 | 0.7137 | -0.4039 | 0.6191 | -0.2605 |
| 0.8 | umapx-det | 0.377 | 0.2032 | 0.9251 | 0.0527 | 0.8326 | 0.2320 |
| 0.8 | learn-seeded | 0 | 0.2012 | 0.9209 | 0.0727 | 0.8332 | 0.2071 |
| 0.8 | rs-fixed-pca | 0.812 | 0.2258 | 0.9321 | 0.2423 | 0.8329 | 0.3433 |
| 0.8 | rs-asis-pca | 0.970 | 0.0745 | 0.7133 | -0.3151 | 0.6194 | -0.2800 |

## Acceptance

"Within noise" = the tool's mean over three seeds lies inside the min..max of umap-learn's six runs (3 seeded + 3
unseeded). Single-seed values with this few runs are coarse; the z column of the full report gives the distance in
umap-learn standard deviations.

After the round-assignment fix (second run of the suite, same seeds): on brain10k and bmmc both umapx modes are within
umap-learn's noise range on knn_pres, trust, sil_label, purity_label and sil_leiden (bmmc det: knn_pres 0.2333 in
0.2318..0.2339, trust 0.9851 in 0.9846..0.9853, purity 0.7933 in 0.7926..0.7950; brain10k det: knn_pres 0.2173 in
0.2171..0.2191, trust 0.9312 in 0.9311..0.9323, purity 0.8331 in 0.8324..0.8341). Before the fix umapx-det was below the
range on bmmc (knn_pres 0.2305, trust 0.9841, purity 0.7908, -3.5 / -6.8 / -3.9 sd) and marginally on brain10k.

Agreement with umap-learn (second run): umapx-det vs learn Procrustes 0.192 (brain10k, baseline 0.089..0.177) and 0.078
(bmmc, baseline 0.004..0.017); umapx-par 0.172 and 0.052. These stay outside the 3-seed baseline, but that baseline is
unrepresentative: see "SGD quality investigation", where umap-learn itself, from one fixed init and 16 different seeds,
has pairwise Procrustes 0.058 on average (0.005..0.129) on bmmc, the same as umapx-det (0.068) and umapx-par (0.071). The
seed sensitivity is inherent to the data (a few discrete arrangement choices), not an umapx defect.

umap-rs (patched) differs from umap-learn by Procrustes 0.72-0.80 (random init) and 0.39-0.77 (PCA init), i.e. a
different global arrangement, while local metrics are comparable; random init loses on sil_label and sil_leiden on both
datasets (bmmc -9.9 and -7.0 sd).

## SGD quality investigation (branch `fix-sgd-quality`)

Symptom: bmmc umapx-det below umap-learn on trust / knn_pres / purity, and umapx seed-to-seed Procrustes 5x umap-learn's.
Controlled experiments (scratch scripts in `$TMPDIR/umapx-sgdq`; same graph and the same init array = umap-learn's own
spectral init dumped with `n_epochs=0` and passed as `init=npy` / `Init::Given`; 8 or 16 seeds that change only the SGD
random stream; `examples/sgd_eval.rs` runs umapx on the dumped arrays):

| config (bmmc, 16 seeds unless noted) | trust | knn_pres | purity |
|---|---|---|---|
| umap-learn serial | 0.9850 | 0.2320 | 0.7942 |
| umapx parallel, 1 thread (umap-learn's edge order) | 0.9850 | 0.2323 | 0.7934 |
| umapx parallel, 16 threads (Hogwild), 8 seeds | 0.9849 | 0.2323 | 0.7931 |
| umapx serial, edges shuffled (8 seeds) | 0.9851 | 0.2316 | 0.7933 |
| deterministic, old scheme, 4 rounds | 0.9840 | 0.2295 | 0.7917 |
| deterministic, old scheme, 8 / 16 / 64 rounds (8 seeds) | 0.9844 / 0.9845 / 0.9845 | 0.2306 / 0.2308 / 0.2311 | 0.7928 / 0.7920 / 0.7920 |
| deterministic, old scheme, 256 rounds, serial-like (8 seeds) | 0.9844 | 0.2308 | 0.7924 |
| deterministic, round by hash of directed edge, 16 / 256 rounds | 0.9848 / 0.9849 | 0.2312 / 0.2314 | 0.7930 / 0.7934 |
| deterministic, greedy degree-balanced rounds, 16 rounds (8 seeds) | 0.9849 | 0.2308 | 0.7933 |
| **deterministic, round = position in the head's edge list, 8 / 12 / 16 / 24 / 32 rounds** | 0.9847 / 0.9849 / 0.9849 / 0.9850 / 0.9850 | 0.2311 / 0.2315 / 0.2319 / 0.2320 / 0.2321 | 0.7932 / 0.7931 / 0.7933 / 0.7933 / 0.7934 |

Findings.

* Ruled out: the negative-sampling stream and counts, the `epochs_per_negative_sample` bookkeeping, the learning-rate
  schedule and the Hogwild atomics. umapx run serially (parallel mode, 1 thread, same code path) reproduces umap-learn
  (0.2323 vs 0.2320 knn_pres), and 16-thread Hogwild too. The edge visiting order is not it either (shuffled serial 0.2316).
  umapx's spectral init differs from umap-learn's (Procrustes 0.0147 on bmmc, eigensolver tolerance) but the SGD from
  the same init shows the same gap, so the init is not the cause. Suspected overshoot of hub vertices and of early
  high-learning-rate epochs was tested too (more rounds only in the first 30/100 epochs: no gain; only in the last
  epochs: no gain; the middle epochs matter): not the mechanism.
* Cause: the deterministic round assignment. Edges were put into rounds by a hash of the pair (one round per direction),
  which destroys umap-learn's row-major structure in which a head vertex walks through its neighbour list, each step
  seeing the head moved by the previous one. Even 256 hash rounds (almost no conflicts at all) stayed 0.001 below serial
  and 4 rounds 0.003 below. The back-to-back processing of the two directions of a pair also contributed (hashing each
  directed edge separately recovered half of the gap).
* Fix: the `t`-th edge of a head goes to round `t % rounds`, default 16 rounds (`src/sgd.rs`). 16 rounds reach serial
  quality within noise; the unit test `head_edges_follow_the_serial_order` pins the property (two rounds equal the
  serial order for a head with two edges, one round does not). Bit-identity across thread counts is unchanged.
* Cost: bmmc SGD, 16 threads, 3 repeats: 4 rounds (old) 1.2 s, 8 rounds 1.6 s, 16 rounds 2.3 s, 32 rounds 3.4 s; parallel mode 1.3 s;
  in the full suite (loaded host) umapx-det totals 2.6 s on bmmc (was 1.6 s) and 2.7 s on brain10k (was 1.5 s);
  bmmc69k det 7.6 s (was 6.2 s). `rounds` can be lowered (8 rounds: knn_pres 0.2311, still above the old scheme's 0.2295).
* Seed sensitivity is inherent: umap-learn from one fixed init (init array, no noise) and 16 seeds has pairwise Procrustes
  0.058 on average (0.005..0.129; several distinct global arrangements, e.g. seeds {0, 2, 6, 7} agree within 0.03 and seed 1
  is 0.10 from seed 0); changing only the 1e-4 init noise with the SGD seed fixed also moves it by 0.016..0.12. The suite's 0.013
  came from the three spectral seeds 0..2 that happen to land in the same arrangement. umapx-det / umapx-par from the same init:
  0.045..0.064 / 0.052 pairwise, and the distance to the nearest umap-learn run (0.014-0.022) is far below
  umap-learn's own seed-to-seed mean, so umapx's layouts are members of umap-learn's family of outcomes.

Reproduce: `cargo build --release --offline --examples` then, from `$TMPDIR/umapx-sgdq`, the scripts `inits.py` (dump inits),
`modes.py DATASET NSEEDS mode:rounds ...` (runs, quality, Procrustes); the suite itself:
`CARGO_TARGET_DIR=$TMPDIR/cargo-target-umapx-sgdq cargo build --release --offline` then
`python -I tools/regression.py --bin $TMPDIR/cargo-target-umapx-sgdq/release/umapx` (about 16 min).

## Concerns (HISTORIC, written at 16 rounds before the init speedup; 2026-12-15 status: the default is 20 rounds in two phases, the init is the fast one, memory unchanged, see the refreshed sections)

1. Deterministic mode now costs about 1.6-2x the parallel mode's SGD time (16 rounds); fewer rounds trade quality for time.
   The seed-to-seed gap on bmmc (0.062 vs 0.013 Procrustes) is inherent: umap-learn itself spans 0.005-0.129 from one init.
2. The spectral init was about half of umapx's time (0.5-1.1 s of 1.2-1.7 s). Addressed by the fused LOBPCG
   sweeps in `src/lobpcg.rs` (same iterations and eigenvectors; `examples/init_bench.rs` times it): spectral init alone,
   median of 7 on a loaded 128-core machine, 10 043 / 19 999 / 69 243 rows: 0.78-0.80 / 0.60-0.65 / 2.1-2.2 s before,
   0.17 / 0.14-0.16 / 0.43-0.51 s after. The end-to-end tables above predate this change.
3. Memory: deterministic mode costs 1.4-1.7x the parallel peak (see "Peak memory"); sharing the displacement buffers and
   freeing the source edge vector while the rounds are built would cut it, not done.
