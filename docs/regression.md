# umapx regression against umap-learn and umap-rs

Run on 2026-12-14. umapx at the `feat-cli` commit, umap-learn 0.5.12, patched umap-rs 0.4.5 (`fixed` variant of the
evaluation lib). The exact graph of the prepared stores (first 16 columns, self first), min_dist 0.1, spread 1, 16
threads, seeds 0, 1, 2. 128-core host. Raw runs and the full report stay out of the repo (`$TMPDIR/umapx-reg/`).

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

## Quality (mean over 3 runs)

brain10k (n=10 043):

| tool | knn_pres | trust | sil_label | purity_label | sil_leiden |
|---|---|---|---|---|---|
| umapx-det | 0.2176 | 0.9310 | 0.1617 | 0.8328 | 0.3170 |
| umapx-par | 0.2185 | 0.9320 | 0.0655 | 0.8333 | 0.3435 |
| learn-seeded | 0.2175 | 0.9315 | 0.0633 | 0.8336 | 0.3268 |
| learn-unseeded | 0.2192 | 0.9317 | 0.2069 | 0.8334 | 0.3409 |
| rs-random | 0.2179 | 0.9323 | -0.0537 | 0.8327 | 0.2607 |
| rs-pca | 0.2217 | 0.9320 | 0.2143 | 0.8327 | 0.3543 |

bmmc (n=19 999):

| tool | knn_pres | trust | sil_label | purity_label | sil_leiden |
|---|---|---|---|---|---|
| umapx-det | 0.2305 | 0.9841 | 0.1713 | 0.7908 | 0.4284 |
| umapx-par | 0.2324 | 0.9850 | 0.1742 | 0.7939 | 0.4282 |
| learn-seeded | 0.2324 | 0.9852 | 0.1731 | 0.7946 | 0.4271 |
| learn-unseeded | 0.2329 | 0.9851 | 0.1800 | 0.7933 | 0.4256 |
| rs-random | 0.2352 | 0.9847 | 0.1120 | 0.7918 | 0.3997 |
| rs-pca | 0.2353 | 0.9853 | 0.1774 | 0.7938 | 0.4248 |

## Time (mean of 3, seconds)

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

Peak RSS from the lib (`wait4` ru_maxrss) is not usable: a forked child reports at least its parent's peak (the Python
driver, about 750 MB), so every tool reads 750-815 MB. Not reported as a result.

## Determinism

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
| umapx-det seed vs seed | 0.220 | 0.410 | 0.062 | 0.520 |
| umapx-par seed vs seed | 0.182 | 0.394 | 0.071 | 0.503 |
| umapx-det vs learn seeded | 0.154 | 0.398 | 0.058 | 0.506 |
| umapx-par vs learn seeded | 0.179 | 0.394 | 0.052 | 0.511 |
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

brain10k, umapx-par: all five metrics within noise. umapx-det: knn_pres and sil_label within; trust 0.9310 (range
0.9311..0.9323), purity_label 0.8328 (0.8329..0.8341) and sil_leiden 0.3170 (0.3211..0.3760) are below the range, by
1.2, 1.7 and 0.9 umap-learn sd (the misses are within 0.0001 for trust and purity).

bmmc, umapx-par: all five within noise. umapx-det is **worse than umap-learn** on four of five: knn_pres 0.2305 (range
0.2318..0.2335, -3.5 sd), trust 0.9841 (0.9849..0.9854, -6.8 sd), purity_label 0.7908 (0.7929..0.7950, -3.9 sd),
sil_label 0.1713 (0.1718..0.1907, marginal); sil_leiden within. The gaps are small in absolute terms (trust -0.0010,
purity -0.004) but consistent in both datasets, and umapx-par does not show them, so the deterministic scheduling
costs a little quality.

Agreement with umap-learn: on brain10k umapx-det vs learn is within the umap-learn seed-to-seed baseline (Procrustes
0.154 vs baseline 0.089..0.177, knn_overlap inside); umapx-par is marginally outside on Procrustes (0.179 vs 0.177). On
bmmc both umapx modes are **not within baseline**: Procrustes 0.058 / 0.052 against 0.004..0.017, knn_overlap 0.506 /
0.511 against 0.539..0.545. The cause is run-to-run spread of umapx itself: its seed-to-seed Procrustes on bmmc is 0.062
(det) and 0.071 (par), five times umap-learn's 0.013. The initial layout is not the source (after one epoch two seeds
differ by 8e-9), so the SGD amplifies the seed more than umap-learn does. Global arrangement still agrees well
(centroid_rho 0.94 vs 0.96 for learn vs learn).

umap-rs (patched) differs from umap-learn by Procrustes 0.72-0.80 (random init) and 0.39-0.77 (PCA init), i.e. a
different global arrangement, while local metrics are comparable; random init loses on sil_label and sil_leiden on both
datasets (bmmc -9.9 and -7.0 sd).

## Concerns

1. umapx seed-to-seed spread is larger than umap-learn's on bmmc (0.062 vs 0.013 Procrustes); worth checking the SGD
   schedule (epoch/edge sampling, learning rate decay, negative sampling) against umap-learn.
2. Deterministic mode is slightly below parallel and umap-learn in trust/knn_pres/purity on bmmc.
3. umapx spends about half of its time in the spectral init (0.5-1.1 s of 1.2-1.7 s). Addressed by the fused LOBPCG
   sweeps in `src/lobpcg.rs` (same iterations and eigenvectors; `examples/init_bench.rs` times it): spectral init alone,
   median of 7 on a loaded 128-core machine, 10 043 / 19 999 / 69 243 rows: 0.78-0.80 / 0.60-0.65 / 2.1-2.2 s before,
   0.17 / 0.14-0.16 / 0.43-0.51 s after.
4. RSS numbers from the lib are unusable (see above).
