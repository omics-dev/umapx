use umapx::{fit, Init, UmapParams};

fn lines<T: std::str::FromStr>(name: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    let p = format!("{}/tests/fixtures/graph_300_k15/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(p).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect()
}

fn data() -> (Vec<u32>, Vec<f32>, usize, usize) {
    let idx: Vec<u32> = lines("knn_idx.txt");
    let dist: Vec<f32> = lines("knn_dist.txt");
    let n = 300;
    (idx.clone(), dist, n, idx.len() / n)
}

fn run(threads: usize, p: &UmapParams) -> Vec<f32> {
    let (idx, dist, n, k) = data();
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| fit(&idx, &dist, n, k, p).unwrap())
}

#[test]
fn fit_is_finite_and_spread_out() {
    let p = UmapParams { n_epochs: Some(100), ..Default::default() };
    let y = run(2, &p);
    assert_eq!(y.len(), 600);
    assert!(y.iter().all(|v| v.is_finite()));
    let (mn, mx) = y.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    assert!(mx - mn > 1.0, "layout collapsed: range {}", mx - mn);
}

#[test]
fn deterministic_mode_is_thread_count_independent_for_all_inits() {
    for init in [Init::Spectral, Init::Random] {
        let p = UmapParams { n_epochs: Some(60), seed: 5, init, ..Default::default() };
        let a = run(1, &p);
        assert_eq!(a, run(4, &p));
        assert_eq!(a, run(1, &p));
        let q = UmapParams { seed: 6, ..p.clone() };
        assert_ne!(a, run(1, &q));
    }
}

#[test]
fn bad_input_is_rejected() {
    let (idx, dist, n, k) = data();
    let bad_init = UmapParams { init: Init::Given(vec![0.0; 7]), ..Default::default() };
    assert!(fit(&idx, &dist, n, k, &bad_init).is_err());
    let one_ab = UmapParams { a: Some(1.0), ..Default::default() };
    assert!(fit(&idx, &dist, n, k, &one_ab).is_err());
    let zero = UmapParams { n_components: 0, ..Default::default() };
    assert!(fit(&idx, &dist, n, k, &zero).is_err());
}
