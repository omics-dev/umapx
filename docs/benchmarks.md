# umapx benchmarks

Summary of the measurements behind the README. Everything here was measured on `main` 0787840 on 2026-12-15 unless a
row says otherwise. The details (per-seed numbers, load averages, commands, history of earlier runs) are in
`docs/regression.md` (real data) and `docs/scaling.md` (100k to 1M cells, synthetic).

## Setup

- Host: shared 128-core node, 16 threads per run. Load average during the runs was 14-30 (up to 45 while scoring), so
  **times carry noise of tens of percent**; compare ratios, not absolute seconds. The tables say where a time is a
  best-of-N or a mean.
- Input: the exact kNN graph of the prepared stores (first 16 columns, self first), min_dist 0.1, spread 1, 200 epochs
  at these sizes, seeds 0-2. Both tools get the same kNN arrays; only the layout step differs.
- Data: brain10k (10,043 cells, 21 labels), bmmc (19,999 cells, 22 labels), bmmc69k (69,243 cells, timing only). Scaling
  uses **synthetic** data (SMOTE-style interpolation of bmmc69k PCA cells, kNN by pynndescent): timing and memory are
  meaningful, quality there is self-consistency only.
- Tools: **umapx-det** and **umapx-par** (this crate, `Mode::Deterministic` / `Mode::Parallel`, spectral init),
  **learn-seeded** (umap-learn 0.5.12, `random_state=seed`, single-threaded SGD) and **learn-unseeded**
  (`random_state=None`, parallel), spectral init for both; **rs-pca** (umap-rs 0.4.5 with the two fixes, own a/b and a PCA
  init: the best case for it; the unpatched build gives structureless layouts, trust 0.71).

## 1. Layout quality (real data, mean of 3 seeds)

Higher is better. `umap-learn range` is min..max over six runs (3 seeded + 3 unseeded).

| set | metric | umapx-det | umapx-par | learn-seeded | learn-unseeded | umap-learn range |
|---|---|---|---|---|---|---|
| brain10k | 15-NN preservation | 0.2196 | 0.2200 | 0.2175 | 0.2183 | 0.2171..0.2195 |
| brain10k | trustworthiness | 0.9318 | 0.9321 | 0.9315 | 0.9316 | 0.9311..0.9323 |
| brain10k | label purity | 0.8326 | 0.8331 | 0.8336 | 0.8334 | 0.8332..0.8341 |
| bmmc | 15-NN preservation | 0.2334 | 0.2329 | 0.2324 | 0.2326 | 0.2318..0.2328 |
| bmmc | trustworthiness | 0.9850 | 0.9847 | 0.9852 | 0.9851 | 0.9850..0.9854 |
| bmmc | label purity | 0.7927 | 0.7930 | 0.7946 | 0.7930 | 0.7912..0.7950 |

Two marginal misses of the range: brain10k deterministic purity (0.0006 below the range minimum) and bmmc parallel trust
(0.0003 below). umapx's own seed-to-seed spread covers both (sd 0.0010 and 0.0003), the previous run had both inside the
range, and they are not treated as a regression, but they are not hidden either. knn_pres is above umap-learn's range on
both sets. Label silhouette is too noisy across seeds to compare (brain10k values jump between 0.04 and 0.31) and is
left out; the full report has it.

Layout agreement (Procrustes disparity, lower is closer): umapx-det vs umap-learn is 0.170 on brain10k (umap-learn
seed vs seed: 0.089..0.177) and 0.041 on bmmc (baseline 0.004..0.017, outside it). umap-learn from one fixed init with 16
different SGD seeds spans 0.005-0.129, so a global arrangement difference of this size is normal for UMAP.

## 2. Layout time (seconds, mean of 3 seeds, graph + init + SGD, no process start)

| set | umapx-det | umapx-par | learn-seeded (warm) | learn-unseeded (warm) | rs-pca |
|---|---|---|---|---|---|
| brain10k (10,043) | 1.87 | 1.21 | 6.35 | 1.54 | 0.85 |
| bmmc (19,999) | 2.92 | 1.43 | 11.66 | 2.45 | 1.28 |

umap-learn also pays 15-20 s per process for import and numba JIT (whole-process wall 17-26 s on these sets). bmmc69k
(69,243 cells, one run, whole-process wall seconds): umapx-det 8.6, umapx-par 4.9, learn-unseeded 27.0, learn-seeded 59.7,
rs 3.8-4.1.

umapx stage times (deterministic, bmmc): graph 0.12 s, init 0.22-0.26 s, SGD 2.5-2.6 s.

Deterministic versus parallel: the deterministic mode costs 1.4-2.0x the parallel time (20 rounds; fewer rounds are
cheaper and lower quality, see `docs/regression.md`). Against the previous build (16 rounds), measured interleaved in
the same minutes: parallel unchanged, deterministic +5 % (brain10k), +23 % (bmmc), +5-10 % (bmmc69k).

## 3. Peak memory (per process, MB, GNU time `Maximum resident set size`, mean of 2 runs)

| set | umapx-det | umapx-par | learn-seeded | learn-unseeded | rs-pca |
|---|---|---|---|---|---|
| brain10k (10,043) | 35 | 22 | 422 | 426 | 35 |
| bmmc (19,999) | 64 | 37 | 446 | 452 | 58 |
| bmmc69k (69,243) | 239 | 142 | 659 | 663 | 173 |

Per 1000 cells: umapx-det 3.2-3.5 MB, umapx-par 1.9-2.2 MB; umap-learn has a floor of about 400 MB (interpreter, numba,
sklearn). The deterministic mode keeps per-round copies of the edges: 1.4-1.7x the parallel peak (+99 MB at 69k).

## 4. Scaling to 1M cells (synthetic, best of 3 at 100k-500k and best of 2 at 1M, 16 threads)

| cells | det total s | det init s | det SGD s | det peak MB | par total s | par peak MB |
|---|---|---|---|---|---|---|
| 100k | 9.2 | 0.46 | 8.5 | 342 | 4.6 | 202 |
| 250k | 24.1 | 1.07 | 22.5 | 762 | 15.6 | 455 |
| 500k | 47.1 | 2.67 | 43.1 | 1,439 | 32.3 | 889 |
| 1M | 95.8 | 6.61 | 86.5 | 2,424 | 69.5 | 1,609 |

Log-log slope of total time against n: 1.01-1.02 deterministic, 1.18 parallel. The spectral init is 7 % of the
deterministic total at 1M (it was 34 % before the multilevel start: 41 s). 4 and 16 threads give byte-identical
deterministic layouts at 500k and 1M; 4 threads take about 3.1-3.2x longer than 16.

umap-learn on the same synthetic data (single runs from 2026-12-14, not repeated): 143 s and 826 MB at 100k, 250 s and
1,767 MB at 250k; not run at 500k and 1M.

Quality on the synthetic kNN (15-NN preservation over all cells, trustworthiness on a 2000-cell sample; seed 0):

| cells | det knn_pres / trust | par knn_pres / trust | det minus par knn_pres |
|---|---|---|---|
| 500k | 0.4282 / 0.9929 | 0.4302 / 0.9933 | -0.0020 (-0.5 %) |
| 1M | 0.5369 / 0.9884 | 0.5393 / 0.9893 | -0.0024 (-0.45 %) |

## 5. Correctness checks

| check | result |
|---|---|
| fuzzy graph vs umap-learn (300-point fixture, brain10k k=16 and k=12, mix ratio 0-1, local connectivity 2, bandwidth 2, directed graph) | identical edge set, weights bit-identical (max abs difference 0) |
| a, b vs umap-learn at min_dist 0.1 / 0.4 / 0.8 | equal (relative difference below 5e-6); umap-rs gets 0.4 and 0.8 wrong (a = 1.2964 / 0.9313 against 0.7669 / 0.2321) |
| spectral init vs umap-learn (sign-aligned) | per-column correlation at least 0.9999998 up to 69k cells; max abs error about 1e-4 on brain10k (umap-learn's own tolerance), 3e-6 on bmmc |
| deterministic mode, same seed | bit-identical on rerun and across thread counts (1/3/8 in tests; 4 against 16 at 500k and 1M) |
| n_components 1, 3, 4, 10 vs umap-learn (brain10k, bmmc) | trust, kNN preservation and purity agree to about the third decimal |
| malformed or degenerate kNN input | error listing the rows, no panic; isolated cells get NaN rows (`docs/degenerate.md`) |

## 6. Known gaps in the evidence

- **Real data above 69k cells does not exist locally.** The quality columns above 69k are on synthetic data. The last
  bmmc69k quality comparison (deterministic within umap-learn's noise) is from 2026-12-14/15 and was not repeated; the
  regression suite only times bmmc69k.
- The deterministic layout is 0.0020-0.0024 kNN preservation (0.5 %) below parallel at 500k-1M on synthetic data;
  unexplained. The 1M trust (0.9884 / 0.9893) is 0.002 below earlier experiments for both modes; probably init and
  sampling noise, not isolated.
- umap-learn was not run at 500k and 1M and not re-run at 100k and 250k. The 1-thread, 32-thread and 128-thread rows,
  the init-accuracy tables and quality at 100k and 250k are from 2026-12-14/15 (`docs/scaling.md`).
- Timing comes from a shared host; repeat before quoting a small difference.

## Reproduce

```
cd umapx
CARGO_TARGET_DIR=$TMPDIR/cargo-target-umapx cargo build --release --offline
PY=/scratch/local/nano/home/bioinfo/scdeeptools/.venv/bin/python     # has umap-learn 0.5.12
NUMBA_CACHE_DIR=$TMPDIR/umaprs/numba-cache $PY -I tools/regression.py --bin $TMPDIR/cargo-target-umapx/release/umapx   # about 15 min
NUMBA_CACHE_DIR=$TMPDIR/umaprs/numba-cache $PY -I tools/memory.py --bin $TMPDIR/cargo-target-umapx/release/umapx       # about 10 min
```

The prepared stores are read from `$TMPDIR/umaprs/stores` (built by the cellTools evaluation, see
`docs/benchmarks/umap_rs_eval.md` there); the synthetic scaling inputs are described in `docs/scaling.md` ("Data").
