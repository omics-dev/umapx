//! `n_components != 2`: every dimension in 1..=MAX_DIM runs, deterministic mode stays thread-count independent,
//! and dimensions above MAX_DIM are an error (not a panic).

use umapx::sgd::MAX_DIM;
use umapx::{fit, Init, UmapParams};

fn lines<T: std::str::FromStr>(name: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    let p = format!("{}/tests/fixtures/graph_300_k15/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(p).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect()
}

fn run(threads: usize, p: &UmapParams) -> Result<Vec<f32>, umapx::UmapError> {
    let idx: Vec<u32> = lines("knn_idx.txt");
    let dist: Vec<f32> = lines("knn_dist.txt");
    let k = idx.len() / 300;
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| fit(&idx, &dist, 300, k, p))
}

#[test]
fn all_dims_run_and_spread() {
    for dim in [1, 2, 3, 4, 10, MAX_DIM] {
        for init in [Init::Spectral, Init::Random] {
            let p = UmapParams { n_components: dim, n_epochs: Some(80), init, ..Default::default() };
            let y = run(2, &p).unwrap();
            assert_eq!(y.len(), 300 * dim);
            assert!(y.iter().all(|v| v.is_finite()), "dim {dim}");
            let (mn, mx) = y.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            assert!(mx - mn > 1.0, "dim {dim} collapsed");
        }
    }
}

#[test]
fn deterministic_dim3_and_others_are_thread_count_independent() {
    for dim in [1, 3, 4, 10] {
        for init in [Init::Spectral, Init::Random] {
            let p = UmapParams { n_components: dim, n_epochs: Some(40), seed: 9, init, ..Default::default() };
            let a = run(1, &p).unwrap();
            assert_eq!(a, run(4, &p).unwrap(), "dim {dim}");
            assert_eq!(a, run(3, &p).unwrap(), "dim {dim}");
        }
    }
}

#[test]
fn dim_above_max_is_an_error() {
    let p = UmapParams { n_components: MAX_DIM + 1, n_epochs: Some(5), ..Default::default() };
    assert!(run(1, &p).is_err());
}

#[test]
fn given_init_must_match_dim() {
    let p = UmapParams { n_components: 3, init: Init::Given(vec![0.0; 600]), ..Default::default() };
    assert!(run(1, &p).is_err());
}
