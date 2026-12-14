#![allow(clippy::chunks_exact_to_as_chunks)]
//! Layout driver for tools/sgd_eval.py: reads `<dir>/<name>.{knn_idx.i32,knn_dist.f32,init.f32}` (raw little endian,
//! `n x k` and `n x 2`), builds the graph, runs the SGD and writes `<out>` (raw f32 `n x 2`).
//! Prints one JSON line: layout time per repetition, FNV-1a hash of the output bits.
//!
//! usage: sgd_eval DIR NAME OUT --mode parallel|deterministic --threads T --seed S [--epochs E] [--rounds R] [--reps N] [--min-dist 0.1]
use std::time::Instant;
use umapx::curve::find_ab_params;
use umapx::graph::{fuzzy_simplicial_set, GraphParams};
use umapx::sgd::{default_n_epochs, optimize_layout, Mode, SgdParams};

fn raw<const W: usize, T>(p: &str, f: impl Fn([u8; W]) -> T) -> Vec<T> {
    let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    bytes.chunks_exact(W).map(|c| f(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |name: &str, default: &str| -> String {
        a.iter().position(|x| x == name).map(|i| a[i + 1].clone()).unwrap_or_else(|| default.to_string())
    };
    let (dir, name, out) = (&a[1], &a[2], &a[3]);
    let threads: usize = opt("--threads", "1").parse().unwrap();
    let reps: usize = opt("--reps", "1").parse().unwrap();
    let min_dist: f64 = opt("--min-dist", "0.1").parse().unwrap();
    let idx: Vec<u32> = raw(&format!("{dir}/{name}.knn_idx.i32"), |b| i32::from_le_bytes(b) as u32);
    let dist: Vec<f32> = raw(&format!("{dir}/{name}.knn_dist.f32"), f32::from_le_bytes);
    let init: Vec<f32> = raw(&format!("{dir}/{name}.init.f32"), f32::from_le_bytes);
    let n = init.len() / 2;
    let k = idx.len() / n;
    let graph = fuzzy_simplicial_set(&idx, &dist, n, k, &GraphParams::default()).unwrap();
    let (ab_a, ab_b) = find_ab_params(1.0, min_dist);
    let mode = match opt("--mode", "deterministic").as_str() {
        "parallel" => Mode::Parallel,
        _ => Mode::Deterministic,
    };
    let params = SgdParams {
        n_epochs: opt("--epochs", &default_n_epochs(n).to_string()).parse().unwrap(),
        seed: opt("--seed", "0").parse().unwrap(),
        mode,
        rounds: opt("--rounds", "16").parse().unwrap(),
        ..Default::default()
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let mut times = Vec::new();
    let mut emb = init.clone();
    for _ in 0..reps {
        emb.copy_from_slice(&init);
        let t = Instant::now();
        pool.install(|| optimize_layout(&mut emb, n, 2, &graph, ab_a as f32, ab_b as f32, &params));
        times.push(t.elapsed().as_secs_f64());
    }
    let bytes: Vec<u8> = emb.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(out, &bytes).unwrap();
    let hash = bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    println!(
        "{{\"n\":{n},\"k\":{k},\"edges\":{},\"threads\":{threads},\"mode\":\"{mode:?}\",\"rounds\":{},\"times\":{times:?},\"hash\":\"{hash:016x}\"}}",
        graph.nnz(),
        params.rounds
    );
}
