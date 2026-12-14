//! Scale-related checks that are cheap enough for CI (the 100k-1M measurements are in docs/scaling.md).

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use umapx::sgd::index_limits_ok;
use umapx::{fit, UmapParams};

/// `n` points in 3 Gaussian blobs (disconnected: spectral init lays out up to 4 components) in 8-D and their exact kNN (self first), by blocked brute force.
fn blobs_knn(n: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    let d = 8;
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let centres: Vec<f32> = (0..3 * d).map(|_| rng.random_range(-20.0f32..20.0)).collect();
    let x: Vec<f32> = (0..n * d)
        .map(|i| centres[(i / d) % 3 * d + i % d] + rng.random_range(-3.0f32..3.0))
        .collect();
    let rows: Vec<Vec<(f32, u32)>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let xi = &x[i * d..(i + 1) * d];
            let mut v: Vec<(f32, u32)> = (0..n)
                .map(|j| (xi.iter().zip(&x[j * d..(j + 1) * d]).map(|(a, b)| (a - b) * (a - b)).sum::<f32>(), j as u32))
                .collect();
            // self first (distance 0), then ascending; ties broken by index
            v.select_nth_unstable_by(k - 1, |a, b| a.partial_cmp(b).unwrap());
            v.truncate(k);
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if v[0].1 as usize != i {
                let p = v.iter().position(|e| e.1 as usize == i).unwrap();
                v.swap(0, p);
            }
            v
        })
        .collect();
    let idx = rows.iter().flat_map(|r| r.iter().map(|e| e.1)).collect();
    let dist = rows.iter().flat_map(|r| r.iter().map(|e| e.0.sqrt())).collect();
    (idx, dist)
}

fn run(threads: usize, idx: &[u32], dist: &[f32], n: usize, k: usize, p: &UmapParams) -> Vec<f32> {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| fit(idx, dist, n, k, p).unwrap())
}

#[test]
fn index_limits_stop_at_u32() {
    assert!(index_limits_ok(1_000_000, 25_000_000));
    assert!(index_limits_ok(u32::MAX as usize - 1, u32::MAX as usize - 1));
    assert!(!index_limits_ok(u32::MAX as usize, 10));
    assert!(!index_limits_ok(10, u32::MAX as usize));
    assert!(!index_limits_ok(10, 1 << 33));
}

/// 12 000 cells go through the LOBPCG path (above `DENSE_MAX`) and the multi-round deterministic SGD with
/// real parallelism: finite, separated blobs, identical bits for 1, 3 and 8 threads and on a rerun.
#[test]
fn twelve_thousand_cells_deterministic_across_threads() {
    let (n, k) = (12_000, 16);
    let (idx, dist) = blobs_knn(n, k);
    let p = UmapParams { n_epochs: Some(15), seed: 3, ..Default::default() };
    let a = run(1, &idx, &dist, n, k, &p);
    assert_eq!(a.len(), 2 * n);
    assert!(a.iter().all(|v| v.is_finite()));
    assert_eq!(a, run(8, &idx, &dist, n, k, &p));
    assert_eq!(a, run(3, &idx, &dist, n, k, &p));
    // blob b holds the cells i with (i % 3) == b: its centroid must be far from the others relative to its spread
    let mut cen = [[0f64; 2]; 3];
    for i in 0..n {
        for d in 0..2 {
            cen[i % 3][d] += a[2 * i + d] as f64 / (n / 3) as f64;
        }
    }
    let spread = (0..n)
        .map(|i| ((a[2 * i] as f64 - cen[i % 3][0]).powi(2) + (a[2 * i + 1] as f64 - cen[i % 3][1]).powi(2)).sqrt())
        .sum::<f64>()
        / n as f64;
    for b in 1..3 {
        let dd = ((cen[0][0] - cen[b][0]).powi(2) + (cen[0][1] - cen[b][1]).powi(2)).sqrt();
        assert!(dd > 2.0 * spread, "blobs 0 and {b} not separated: {dd} vs mean spread {spread}");
    }
}
