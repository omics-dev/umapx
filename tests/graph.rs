use std::path::{Path, PathBuf};
use umapx::graph::{fuzzy_simplicial_set, Csr, GraphError, GraphParams};

fn text<T: std::str::FromStr>(p: &Path) -> Vec<T> {
    std::fs::read_to_string(p).unwrap().lines().map(|l| l.trim().parse().ok().unwrap()).collect()
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn bin<const W: usize, T>(p: &Path, f: impl Fn([u8; W]) -> T) -> Vec<T> {
    std::fs::read(p).unwrap().chunks_exact(W).map(|c| f(c.try_into().unwrap())).collect()
}

/// Returns (edge sets equal, max abs weight diff, relative total weight diff).
fn compare(g: &Csr, ip: &[usize], ix: &[u32], dt: &[f32]) -> (bool, f32, f64) {
    let same = g.indptr == ip && g.indices == ix;
    let maxd = if same { g.data.iter().zip(dt).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) } else { f32::NAN };
    let (sa, sb): (f64, f64) = (g.data.iter().map(|&x| x as f64).sum(), dt.iter().map(|&x| x as f64).sum());
    (same, maxd, (sa - sb).abs() / sb)
}

#[test]
fn synthetic_fixture_matches_umap_learn() {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/graph_300_k15");
    let idx: Vec<u32> = text(&d.join("knn_idx.txt"));
    let dist: Vec<f32> = text(&d.join("knn_dist.txt"));
    let ip: Vec<usize> = text(&d.join("ref_indptr.txt"));
    let ix: Vec<u32> = text(&d.join("ref_indices.txt"));
    let dt: Vec<f32> = text(&d.join("ref_data.txt"));
    let g = fuzzy_simplicial_set(&idx, &dist, 300, 15, &GraphParams::default()).unwrap();
    let (same, maxd, rel) = compare(&g, &ip, &ix, &dt);
    println!("fixture: same={same} nnz={} max|dw|={maxd:e} rel total={rel:e}", g.nnz());
    assert!(same);
    assert!(maxd < 1e-5 && rel < 1e-5);
}

#[test]
fn graph_is_symmetric_and_rejects_bad_input() {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/graph_300_k15");
    let idx: Vec<u32> = text(&d.join("knn_idx.txt"));
    let dist: Vec<f32> = text(&d.join("knn_dist.txt"));
    let g = fuzzy_simplicial_set(&idx, &dist, 300, 15, &GraphParams::default()).unwrap();
    for i in 0..300 {
        let (c, w) = g.row(i);
        for (&j, &x) in c.iter().zip(w) {
            let (cj, wj) = g.row(j as usize);
            let p = cj.binary_search(&(i as u32)).unwrap();
            assert_eq!(wj[p], x);
        }
    }
    let p = GraphParams::default();
    assert_eq!(fuzzy_simplicial_set(&idx, &dist, 299, 15, &p).unwrap_err(), GraphError::BadShape);
    assert_eq!(fuzzy_simplicial_set(&idx[..300], &dist[..300], 300, 1, &p).unwrap_err(), GraphError::KTooSmall);
    let mut bad = idx.clone();
    bad[1] = 300;
    assert_eq!(fuzzy_simplicial_set(&bad, &dist, 300, 15, &p).unwrap_err(), GraphError::IndexOutOfRange);
}

/// Needs the files written by `tools/gen_graph_reference.py brain`; set UMAPX_BRAIN_DIR to that folder.
#[test]
#[ignore]
fn brain10k_matches_umap_learn() {
    let d = PathBuf::from(std::env::var("UMAPX_BRAIN_DIR").expect("UMAPX_BRAIN_DIR"));
    for (tag, k) in [("k16", 16usize), ("k12", 12)] {
        let f = |s: &str| d.join(format!("{tag}_{s}.bin"));
        let idx = bin(&f("knn_idx"), |b: [u8; 4]| u32::from_le_bytes(b));
        let dist = bin(&f("knn_dist"), |b: [u8; 4]| f32::from_le_bytes(b));
        let ip = bin(&f("ref_indptr"), |b: [u8; 8]| u64::from_le_bytes(b) as usize);
        let ix = bin(&f("ref_indices"), |b: [u8; 4]| u32::from_le_bytes(b));
        let dt = bin(&f("ref_data"), |b: [u8; 4]| f32::from_le_bytes(b));
        let n = idx.len() / k;
        let g = fuzzy_simplicial_set(&idx, &dist, n, k, &GraphParams::default()).unwrap();
        let (same, maxd, rel) = compare(&g, &ip, &ix, &dt);
        println!("brain10k {tag}: n={n} same_edges={same} nnz={} max|dw|={maxd:e} rel total={rel:e}", g.nnz());
        assert!(same);
        assert!(maxd < 1e-5 && rel < 1e-5);
    }
}
