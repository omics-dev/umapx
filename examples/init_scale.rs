//! Times `spectral_init` on a kNN given as npy files and compares it with a reference solve.
//!
//! `init_scale KNN_DIR RUNS [OUT.f32] [REF.f32]` with `KNN_DIR/{knn_idx,knn_dist}.npy` (int32 / float32, `n x k`, self
//! first). Builds the fuzzy graph like the CLI, runs `spectral_init(dim 2, seed 0)` RUNS times (prints each time),
//! optionally writes the last result (raw f32, row-major `n x 2`) and compares it with REF on the largest connected
//! component: per column |r|, the largest absolute error after scaling both to a maximum of 10 (sign aligned), and
//! the principal angles between the two 2-D column spaces (sin of the largest, after centring).
//! `UMAPX_INIT_TRACE=1` prints the iterations.
use std::path::Path;
use std::time::Instant;
use umapx::graph::{fuzzy_simplicial_set, GraphParams};
use umapx::init::{connected_components, spectral_init};
use umapx::npy;

fn centred(v: &[f32], rows: &[usize], c: usize) -> Vec<f64> {
    let x: Vec<f64> = rows.iter().map(|&i| v[i * 2 + c] as f64).collect();
    let m = x.iter().sum::<f64>() / x.len() as f64;
    x.iter().map(|a| a - m).collect()
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d = Path::new(&a[1]);
    let runs: usize = a.get(2).map_or(3, |s| s.parse().unwrap());
    let idx = npy::read(&d.join("knn_idx.npy")).unwrap();
    let dist = npy::read(&d.join("knn_dist.npy")).unwrap();
    let (n, k) = idx.dims2().unwrap();
    let t = Instant::now();
    let g = fuzzy_simplicial_set(&idx.to_u32().unwrap(), &dist.to_f32().unwrap(), n, k, &GraphParams::default()).unwrap();
    eprintln!("graph n={n} nnz={} {:.2} s", g.nnz(), t.elapsed().as_secs_f64());
    if let Some(dir) = std::env::var_os("UMAPX_DUMP_GRAPH") {
        let w = |name: &str, b: Vec<u8>| std::fs::write(Path::new(&dir).join(name), b).unwrap();
        w("indptr.bin", g.indptr.iter().flat_map(|x| (*x as u64).to_le_bytes()).collect());
        w("indices.bin", g.indices.iter().flat_map(|x| x.to_le_bytes()).collect());
        w("data.bin", g.data.iter().flat_map(|x| x.to_le_bytes()).collect());
        return;
    }
    let mut times = Vec::new();
    let mut got = Vec::new();
    for _ in 0..runs {
        let t = Instant::now();
        got = spectral_init(&g, 2, 0);
        times.push(t.elapsed().as_secs_f64());
        println!("init {:.3} s", times[times.len() - 1]);
    }
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    println!("n={n} threads={} runs={runs} median {:.3} s min {:.3} s max {:.3} s", rayon::current_num_threads(), times[runs / 2], times[0], times[runs - 1]);
    if let Some(out) = a.get(3).filter(|s| !s.is_empty()) {
        let bytes: Vec<u8> = got.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(out, bytes).unwrap();
    }
    if let Some(r) = a.get(4) {
        let want: Vec<f32> = std::fs::read(r).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (nc, labels) = connected_components(&g);
        let mut sizes = vec![0usize; nc];
        labels.iter().for_each(|&l| sizes[l as usize] += 1);
        let big = (0..nc).max_by_key(|&l| sizes[l]).unwrap() as u32;
        let rows: Vec<usize> = (0..n).filter(|&i| labels[i] == big).collect();
        for c in 0..2 {
            let (x, y) = (centred(&got, &rows, c), centred(&want, &rows, c));
            let (sxy, sxx, syy) = x.iter().zip(&y).fold((0.0, 0.0, 0.0), |s, (p, q)| (s.0 + p * q, s.1 + p * p, s.2 + q * q));
            let s = if sxy < 0.0 { -1.0 } else { 1.0 };
            let mx = x.iter().fold(0.0f64, |a, b| a.max(b.abs()));
            let my = y.iter().fold(0.0f64, |a, b| a.max(b.abs()));
            let err = x.iter().zip(&y).map(|(p, q)| (s * p * 10.0 / mx - q * 10.0 / my).abs()).fold(0.0, f64::max);
            let rms = (x.iter().zip(&y).map(|(p, q)| (s * p / sxx.sqrt() - q / syy.sqrt()).powi(2)).sum::<f64>()).sqrt();
            println!("col {c}: |r|={:.9} max abs err (scale 10)={err:e} rel L2 err={rms:e}", (sxy / (sxx * syy).sqrt()).abs());
        }
        // principal angles of the two column spaces
        let q = |v: &[f32]| -> [Vec<f64>; 2] {
            let a = centred(v, &rows, 0);
            let mut b = centred(v, &rows, 1);
            let na = a.iter().map(|x| x * x).sum::<f64>().sqrt();
            let a: Vec<f64> = a.iter().map(|x| x / na).collect();
            let pr: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            b.iter_mut().zip(&a).for_each(|(y, x)| *y -= pr * x);
            let nb = b.iter().map(|x| x * x).sum::<f64>().sqrt();
            [a, b.iter().map(|x| x / nb).collect()]
        };
        let (qa, qb) = (q(&got), q(&want));
        let c: Vec<f64> = (0..4).map(|t| qa[t / 2].iter().zip(&qb[t % 2]).map(|(x, y)| x * y).sum()).collect();
        // singular values of the 2x2 C: eigenvalues of C^T C
        let (e11, e12, e22) = (c[0] * c[0] + c[2] * c[2], c[0] * c[1] + c[2] * c[3], c[1] * c[1] + c[3] * c[3]);
        let tr = e11 + e22;
        let disc = ((e11 - e22).powi(2) / 4.0 + e12 * e12).sqrt();
        let smin = (tr / 2.0 - disc).max(0.0).sqrt();
        println!("subspace: sin(largest principal angle) = {:e}", (1.0 - smin * smin).max(0.0).sqrt());
    }
}
