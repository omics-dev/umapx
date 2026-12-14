//! set_op_mix_ratio, local_connectivity, bandwidth and the directed (no set operation) graph against
//! umap-learn 0.5.12 (`tools/gen_mixratio_reference.py`), plus the directed graph through `fit`.
use std::path::{Path, PathBuf};
use umapx::graph::{fuzzy_simplicial_set, Csr, GraphParams};
use umapx::umap::{fit, Init, UmapParams};

fn text<T: std::str::FromStr>(p: &Path) -> Vec<T> {
    std::fs::read_to_string(p).unwrap().lines().map(|l| l.trim().parse().ok().unwrap()).collect()
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn bin<const W: usize, T>(p: &Path, f: impl Fn([u8; W]) -> T) -> Vec<T> {
    std::fs::read(p).unwrap().chunks_exact(W).map(|c| f(c.try_into().unwrap())).collect()
}

/// Settings from a file tag `r<ratio>_lc<local_connectivity>_bw<bandwidth>_sym<1|0>`.
fn params(tag: &str) -> GraphParams {
    let v: Vec<&str> = tag.split('_').collect();
    let num = |s: &str, pre: &str| s.strip_prefix(pre).unwrap().parse::<f32>().unwrap();
    GraphParams {
        set_op_mix_ratio: num(v[0], "r"),
        local_connectivity: num(v[1], "lc"),
        bandwidth: num(v[2], "bw"),
        symmetrize: v[3] == "sym1",
    }
}

/// Max abs weight difference; panics if the sparsity pattern differs.
fn max_diff(tag: &str, g: &Csr, ip: &[usize], ix: &[u32], dt: &[f32]) -> f32 {
    assert_eq!(g.indptr, ip, "{tag}: indptr");
    assert_eq!(g.indices, ix, "{tag}: indices");
    g.data.iter().zip(dt).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn fixture() -> (PathBuf, Vec<u32>, Vec<f32>) {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/graph_300_k15");
    let idx = text(&d.join("knn_idx.txt"));
    let dist = text(&d.join("knn_dist.txt"));
    (d, idx, dist)
}

#[test]
fn mix_ratio_local_connectivity_bandwidth_and_directed_match_umap_learn() {
    let (d, idx, dist) = fixture();
    let mut files: Vec<_> = std::fs::read_dir(&d)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|f| f.starts_with("mix_"))
        .collect();
    files.sort();
    assert!(files.len() >= 15, "fixtures missing: {files:?}");
    for f in files {
        let tag = f.strip_prefix("mix_").unwrap().strip_suffix(".txt").unwrap();
        let (mut ip, mut ix, mut dt) = (vec![0usize; 301], Vec::new(), Vec::new());
        for l in std::fs::read_to_string(d.join(&f)).unwrap().lines() {
            let mut it = l.split(' ');
            let i: usize = it.next().unwrap().parse().unwrap();
            ip[i + 1] += 1;
            ix.push(it.next().unwrap().parse::<u32>().unwrap());
            dt.push(it.next().unwrap().parse::<f32>().unwrap());
        }
        for i in 0..300 {
            ip[i + 1] += ip[i];
        }
        let g = fuzzy_simplicial_set(&idx, &dist, 300, 15, &params(tag)).unwrap();
        let m = max_diff(tag, &g, &ip, &ix, &dt);
        println!("{tag}: nnz={} max|dw|={m:e}", g.nnz());
        assert!(m < 1e-6, "{tag}: {m:e}");
    }
}

/// The directed graph is exactly the membership matrix (a subset of kNN edges, rows of `k - 1` entries here),
/// and a mix ratio has no effect on it.
#[test]
fn directed_graph_ignores_mix_ratio() {
    let (_, idx, dist) = fixture();
    let p = |r| GraphParams { symmetrize: false, set_op_mix_ratio: r, ..GraphParams::default() };
    let a = fuzzy_simplicial_set(&idx, &dist, 300, 15, &p(1.0)).unwrap();
    assert_eq!(a, fuzzy_simplicial_set(&idx, &dist, 300, 15, &p(0.0)).unwrap());
    assert!((0..300).all(|i| a.row(i).0.len() == 14));
}

/// A directed graph runs through `fit` (spectral init from its union, SGD with every stored entry one edge)
/// and separates the three well separated clusters of the fixture like the symmetric one.
#[test]
fn fit_accepts_a_directed_graph() {
    let (_, idx, dist) = fixture();
    for init in [Init::Spectral, Init::Random] {
        let mut sep = Vec::new();
        for symmetrize in [true, false] {
            let p = UmapParams {
                n_epochs: Some(200),
                init: init.clone(),
                graph: GraphParams { symmetrize, ..GraphParams::default() },
                ..UmapParams::default()
            };
            let y = fit(&idx, &dist, 300, 15, &p).unwrap();
            assert!(y.iter().all(|v| v.is_finite()));
            let cen: Vec<[f32; 2]> = (0..3)
                .map(|c| {
                    let s = (c * 100..c * 100 + 100).fold([0.0f32; 2], |a, i| [a[0] + y[2 * i], a[1] + y[2 * i + 1]]);
                    [s[0] / 100.0, s[1] / 100.0]
                })
                .collect();
            // fraction of points whose nearest centroid is their own cluster's
            let ok = (0..300)
                .filter(|&i| {
                    let dd = |c: usize| (y[2 * i] - cen[c][0]).powi(2) + (y[2 * i + 1] - cen[c][1]).powi(2);
                    (0..3).min_by(|&a, &b| dd(a).total_cmp(&dd(b))).unwrap() == i / 100
                })
                .count();
            sep.push(ok as f32 / 300.0);
        }
        println!("{init:?}: nearest-centroid accuracy symmetric {} directed {}", sep[0], sep[1]);
        assert!(sep[0] > 0.97 && sep[1] > 0.97, "{sep:?}");
    }
}

/// Brain10k kNN (k = 16): needs `tools/gen_graph_reference.py brain` output in UMAPX_BRAIN_DIR and
/// `tools/gen_mixratio_reference.py brain` output in UMAPX_MIX_DIR.
#[test]
#[ignore]
fn brain10k_mix_settings_match_umap_learn() {
    let b = PathBuf::from(std::env::var("UMAPX_BRAIN_DIR").expect("UMAPX_BRAIN_DIR"));
    let m = PathBuf::from(std::env::var("UMAPX_MIX_DIR").expect("UMAPX_MIX_DIR"));
    let idx = bin(&b.join("k16_knn_idx.bin"), |x: [u8; 4]| u32::from_le_bytes(x));
    let dist = bin(&b.join("k16_knn_dist.bin"), |x: [u8; 4]| f32::from_le_bytes(x));
    let n = idx.len() / 16;
    let mut tags: Vec<String> = std::fs::read_dir(&m)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter_map(|f| f.strip_suffix("_indptr.bin").and_then(|t| t.strip_prefix("mix_")).map(String::from))
        .collect();
    tags.sort();
    assert!(tags.len() >= 15, "{tags:?}");
    for tag in tags {
        let f = |s: &str| m.join(format!("mix_{tag}_{s}.bin"));
        let ip = bin(&f("indptr"), |x: [u8; 8]| u64::from_le_bytes(x) as usize);
        let ix = bin(&f("indices"), |x: [u8; 4]| u32::from_le_bytes(x));
        let dt = bin(&f("data"), |x: [u8; 4]| f32::from_le_bytes(x));
        let g = fuzzy_simplicial_set(&idx, &dist, n, 16, &params(&tag)).unwrap();
        let d = max_diff(&tag, &g, &ip, &ix, &dt);
        println!("brain10k {tag}: nnz={} max|dw|={d:e}", g.nnz());
        assert!(d < 1e-6, "{tag}: {d:e}");
    }
}
