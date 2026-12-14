#![allow(clippy::chunks_exact_to_as_chunks)]
use umapx::graph::{fuzzy_simplicial_set, Csr, GraphParams};
use umapx::sgd::{default_n_epochs, optimize_layout, Mode, SgdParams};

/// Splitmix-style deterministic floats in [0, 1).
fn rnd(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

/// Three noisy 5-D blobs, exact kNN (k = 10 incl. self), fuzzy graph, random 2-D init.
fn problem(n: usize) -> (Csr, Vec<f32>) {
    let mut s = 1u64;
    let x: Vec<f32> = (0..n * 5).map(|i| (i / 5 % 3) as f32 * 4.0 + rnd(&mut s)).collect();
    let k = 10;
    let (mut idx, mut dist) = (vec![0u32; n * k], vec![0f32; n * k]);
    for i in 0..n {
        let mut d: Vec<(f32, u32)> = (0..n)
            .map(|j| ((0..5).map(|c| (x[i * 5 + c] - x[j * 5 + c]).powi(2)).sum::<f32>().sqrt(), j as u32))
            .collect();
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // self first, at distance 0
        let pos = d.iter().position(|p| p.1 == i as u32).unwrap();
        d.swap(0, pos);
        for c in 0..k {
            idx[i * k + c] = d[c].1;
            dist[i * k + c] = d[c].0;
        }
    }
    let g = fuzzy_simplicial_set(&idx, &dist, n, k, &GraphParams::default()).unwrap();
    let init = (0..n * 2).map(|_| rnd(&mut s) * 20.0 - 10.0).collect();
    (g, init)
}

fn run(g: &Csr, init: &[f32], params: &SgdParams, threads: usize) -> Vec<f32> {
    let mut e = init.to_vec();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| optimize_layout(&mut e, init.len() / 2, 2, g, 1.577, 0.895, params));
    e
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn mean_edge_len(g: &Csr, e: &[f32]) -> f64 {
    let (mut s, mut m) = (0.0f64, 0usize);
    for i in 0..g.n {
        for &j in g.row(i).0 {
            let j = j as usize;
            s += (((e[2 * i] - e[2 * j]).powi(2) + (e[2 * i + 1] - e[2 * j + 1]).powi(2)) as f64).sqrt();
            m += 1;
        }
    }
    s / m as f64
}

#[test]
fn deterministic_is_bit_identical_across_thread_counts() {
    let (g, init) = problem(600);
    let p = SgdParams { n_epochs: 100, seed: 7, mode: Mode::Deterministic, ..Default::default() };
    let r1 = run(&g, &init, &p, 1);
    for t in [2, 3, 8] {
        assert_eq!(bits(&r1), bits(&run(&g, &init, &p, t)), "threads = {t}");
    }
    assert_ne!(bits(&r1), bits(&run(&g, &init, &SgdParams { seed: 8, ..p.clone() }, 2)), "seed must matter");
    for rounds in [1, 2, 6] {
        let q = SgdParams { rounds, ..p.clone() };
        assert_eq!(bits(&run(&g, &init, &q, 1)), bits(&run(&g, &init, &q, 5)), "rounds = {rounds}");
    }
}

#[test]
fn both_modes_pull_neighbours_together() {
    let (g, init) = problem(600);
    let before = mean_edge_len(&g, &init);
    for mode in [Mode::Parallel, Mode::Deterministic] {
        let p = SgdParams { n_epochs: 200, seed: 3, mode, ..Default::default() };
        let e = run(&g, &init, &p, 4);
        assert!(e.iter().all(|x| x.is_finite()), "{mode:?}");
        let after = mean_edge_len(&g, &e);
        assert!(after < before / 4.0, "{mode:?}: {before} -> {after}");
    }
}

#[test]
fn parallel_one_thread_is_reproducible() {
    let (g, init) = problem(300);
    let p = SgdParams { n_epochs: 50, seed: 1, mode: Mode::Parallel, ..Default::default() };
    assert_eq!(bits(&run(&g, &init, &p, 1)), bits(&run(&g, &init, &p, 1)));
}

#[test]
fn default_epochs_follow_umap_learn() {
    assert_eq!(default_n_epochs(10_000), 500);
    assert_eq!(default_n_epochs(10_001), 200);
}

#[test]
fn zero_epochs_leaves_embedding_untouched() {
    let (g, init) = problem(100);
    let p = SgdParams { n_epochs: 0, ..Default::default() };
    assert_eq!(bits(&run(&g, &init, &p, 2)), bits(&init));
}

/// Real data (brain10k, written by `tools/sgd_eval.py` into `$TMPDIR/umapx-sgd`): the deterministic layout is
/// bit-identical for 1, 4 and 16 threads. Quality against umap-learn is reported by `tools/sgd_eval.py`.
#[test]
#[ignore = "needs $TMPDIR/umapx-sgd/brain10k.* from tools/sgd_eval.py"]
fn brain10k_bit_identity_across_threads() {
    let dir = std::path::PathBuf::from(std::env::var("TMPDIR").unwrap()).join("umapx-sgd");
    let rd = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let idx: Vec<u32> = rd("brain10k.knn_idx.i32").chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let dist: Vec<f32> = rd("brain10k.knn_dist.f32").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let init: Vec<f32> = rd("brain10k.init.f32").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = init.len() / 2;
    let g = fuzzy_simplicial_set(&idx, &dist, n, idx.len() / n, &GraphParams::default()).unwrap();
    let p = SgdParams { n_epochs: 100, seed: 0, mode: Mode::Deterministic, ..Default::default() };
    let r1 = run(&g, &init, &p, 1);
    for t in [4, 16] {
        assert_eq!(bits(&r1), bits(&run(&g, &init, &p, t)), "threads = {t}");
    }
}
