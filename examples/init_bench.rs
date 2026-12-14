//! Times `spectral_init` on a reference graph and compares it with umap-learn's eigenvectors.
//!
//! `cargo run --release --example init_bench -- GRAPH_DIR TAG [RUNS]` with `GRAPH_DIR/{TAG}_ref_*.bin` and
//! `{TAG}_init_dim2.bin` (tools/gen_graph_reference.py brain, tools/gen_init_reference.py brain).
use std::time::Instant;
use umapx::graph::Csr;
use umapx::init::spectral_init;

#[allow(clippy::chunks_exact_to_as_chunks)]
fn bin<const W: usize, T>(p: &std::path::Path, f: impl Fn([u8; W]) -> T) -> Vec<T> {
    std::fs::read(p).unwrap().chunks_exact(W).map(|c| f(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (d, tag) = (std::path::Path::new(&a[1]), &a[2]);
    let runs: usize = a.get(3).map_or(5, |s| s.parse().unwrap());
    let indptr: Vec<usize> = bin(&d.join(format!("{tag}_ref_indptr.bin")), |b: [u8; 8]| u64::from_le_bytes(b) as usize);
    let g = Csr {
        n: indptr.len() - 1,
        indptr,
        indices: bin(&d.join(format!("{tag}_ref_indices.bin")), u32::from_le_bytes),
        data: bin(&d.join(format!("{tag}_ref_data.bin")), f32::from_le_bytes),
    };
    let want: Vec<f32> = bin(&d.join(format!("{tag}_init_dim2.bin")), f32::from_le_bytes);
    let mut times = Vec::new();
    let mut got = Vec::new();
    for _ in 0..runs {
        let t = Instant::now();
        got = spectral_init(&g, 2, 0);
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    // largest connected component only (the others are tiny, random in umap-learn, and have their own sign)
    let (nc, labels) = umapx::init::connected_components(&g);
    let mut sizes = vec![0usize; nc];
    labels.iter().for_each(|&l| sizes[l as usize] += 1);
    let big = (0..nc).max_by_key(|&l| sizes[l]).unwrap() as u32;
    let rows: Vec<usize> = (0..g.n).filter(|&i| labels[i] == big).collect();
    println!("components {nc}, largest {} rows", rows.len());
    for c in 0..2 {
        let (x, y): (Vec<f64>, Vec<f64>) = rows.iter().map(|&i| (got[i * 2 + c] as f64, want[i * 2 + c] as f64)).unzip();
        let m = x.len() as f64;
        let (mx, my) = (x.iter().sum::<f64>() / m, y.iter().sum::<f64>() / m);
        let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
        for (p, q) in x.iter().zip(&y) {
            sxy += (p - mx) * (q - my);
            sxx += (p - mx) * (p - mx);
            syy += (q - my) * (q - my);
        }
        let s = if sxy < 0.0 { -1.0 } else { 1.0 };
        let err = x.iter().zip(&y).map(|(p, q)| (s * (p - mx) - (q - my)).abs()).fold(0.0, f64::max);
        println!("col {c}: |r|={:.9} max abs err={err:e}", (sxy / (sxx * syy).sqrt()).abs());
    }
    println!(
        "n={} threads={} runs={runs} median {:.3} s min {:.3} s max {:.3} s",
        g.n,
        rayon::current_num_threads(),
        times[runs / 2],
        times[0],
        times[runs - 1]
    );
}
