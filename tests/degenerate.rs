//! Degenerate inputs: duplicates, NaN/inf, isolated cells, bad kNN arrays, many components, tiny n.
//! Reference numbers come from umap-learn 0.5.12 (tools/gen_degenerate_reference.py); see docs/degenerate.md.

use std::path::PathBuf;
use umapx::graph::{fuzzy_simplicial_set, GraphParams};
use umapx::validate::isolated_vertices;
use umapx::{fit, fit_timed, validate_knn, Init, KnnError, UmapError, UmapParams};

fn text<T: std::str::FromStr>(dir: &str, name: &str) -> Vec<T> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(dir).join(format!("{name}.txt"));
    std::fs::read_to_string(p).unwrap().lines().map(|l| l.trim().parse().ok().unwrap()).collect()
}

/// kNN of the five-cluster fixture: n = 400, k = 10, cluster of cell i = i / 80.
fn five() -> (Vec<u32>, Vec<f32>, usize, usize) {
    (text("degenerate_5cl", "knn_idx"), text("degenerate_5cl", "knn_dist"), 400, 10)
}

fn params() -> UmapParams {
    UmapParams { n_epochs: Some(200), seed: 3, ..Default::default() }
}

#[test]
fn duplicates_graph_matches_umap_learn() {
    let (idx, dist): (Vec<u32>, Vec<f32>) = (text("degenerate_dup", "knn_idx"), text("degenerate_dup", "knn_dist"));
    let (n, k) = (150, 10);
    // rows 10..40 are 30 identical points: all-zero distance rows
    assert!((10..40).all(|i| dist[i * k..(i + 1) * k].iter().all(|&d| d == 0.0)));
    let g = fuzzy_simplicial_set(&idx, &dist, n, k, &GraphParams::default()).unwrap();
    let (ip, ix, dt): (Vec<usize>, Vec<u32>, Vec<f32>) = (text("degenerate_dup", "ref_indptr"), text("degenerate_dup", "ref_indices"), text("degenerate_dup", "ref_data"));
    assert_eq!((&g.indptr, &g.indices), (&ip, &ix));
    let err = g.data.iter().zip(&dt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err < 1e-6, "max weight difference {err}");
    assert!(g.data.iter().all(|w| w.is_finite() && *w > 0.0));
    assert!(isolated_vertices(&g).is_empty());
    let y = fit(&idx, &dist, n, k, &params()).unwrap();
    assert!(y.iter().all(|v| v.is_finite()));
}

#[test]
fn all_points_identical_is_finite() {
    let (n, k) = (60, 8);
    let idx: Vec<u32> = (0..n).flat_map(|i| std::iter::once(i as u32).chain((0..n as u32).filter(move |&j| j != i as u32).take(k - 1))).collect();
    let y = fit(&idx, &vec![0.0; n * k], n, k, &params()).unwrap();
    assert_eq!(y.len(), n * 2);
    assert!(y.iter().all(|v| v.is_finite()));
}

fn knn_err(idx: &[u32], dist: &[f32], n: usize, k: usize) -> KnnError {
    match fit(idx, dist, n, k, &params()) {
        Err(UmapError::Knn(e)) => {
            assert_eq!(validate_knn(idx, dist, n, k), Err(e.clone()));
            e
        }
        other => panic!("expected a knn error, got {other:?}"),
    }
}

#[test]
fn bad_knn_arrays_are_rejected_with_the_rows() {
    let (idx, dist, n, k) = five();
    assert_eq!(validate_knn(&idx, &dist, n, k), Ok(()));
    // NaN and inf: umap-learn turns them into NaN graph weights for the whole row (checked), here an error
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut d = dist.clone();
        d[5 * k + 3] = bad;
        d[200 * k + 1] = bad;
        match knn_err(&idx, &d, n, k) {
            KnnError::NonFinite(r) => assert_eq!((r.count, r.first), (2, vec![5, 200])),
            e => panic!("{e:?}"),
        }
    }
    let mut d = dist.clone();
    d[9 * k + 2] = -1.0;
    assert!(matches!(knn_err(&idx, &d, n, k), KnnError::Negative(r) if r.first == [9]));
    // u32::MAX sentinel and plain out-of-range
    let mut i = idx.clone();
    i[7 * k + 4] = u32::MAX;
    match knn_err(&i, &dist, n, k) {
        KnnError::IndexOutOfRange { rows, sentinel } => assert!(sentinel && rows.first == [7]),
        e => panic!("{e:?}"),
    }
    let msg = fit(&i, &dist, n, k, &params()).unwrap_err().to_string();
    assert!(msg.contains("sentinel") && msg.contains('7'), "{msg}");
    let mut i = idx.clone();
    i[3 * k + 1] = 400;
    assert!(matches!(knn_err(&i, &dist, n, k), KnnError::IndexOutOfRange { sentinel: false, .. }));
    // self first, ascending
    let mut i = idx.clone();
    i.swap(11 * k, 11 * k + 1);
    let mut d = dist.clone();
    d.swap(11 * k, 11 * k + 1);
    assert!(matches!(knn_err(&i, &d, n, k), KnnError::NotAscending(_) | KnnError::NotSelfFirst(_)));
    let mut i = idx.clone();
    i.swap(11 * k, 11 * k + 1);
    let mut d = dist.clone();
    d[11 * k] = d[11 * k + 1] / 2.0;
    assert!(matches!(knn_err(&i, &d, n, k), KnnError::NotSelfFirst(r) if r.first == [11]));
    let mut d = dist.clone();
    d.swap(12 * k + 4, 12 * k + 5);
    if d[12 * k + 4] != d[12 * k + 5] {
        assert!(matches!(knn_err(&idx, &d, n, k), KnnError::NotAscending(r) if r.first == [12]));
    }
    // a zero-distance twin in column 0 (duplicates) is fine
    let mut i = idx.clone();
    i.swap(0, 1);
    let mut d = dist.clone();
    d[1] = 0.0;
    assert_eq!(validate_knn(&i, &d, n, k), Ok(()));
}

#[test]
fn tiny_and_malformed_shapes_return_errors_not_panics() {
    let p = params();
    assert_eq!(validate_knn(&[], &[], 0, 5), Err(KnnError::Empty));
    assert!(matches!(fit(&[], &[], 0, 0, &p), Err(UmapError::Knn(KnnError::Empty))));
    assert!(matches!(fit(&[], &[], 0, 15, &p), Err(UmapError::Knn(KnnError::Empty))));
    // shapes
    assert!(matches!(fit(&[0, 1, 1, 0], &[0.0; 3], 2, 2, &p), Err(UmapError::Knn(KnnError::BadShape { .. }))));
    assert!(matches!(fit(&[0, 1, 1], &[0.0; 4], 2, 2, &p), Err(UmapError::Knn(KnnError::BadShape { .. }))));
    // k = 1 with n > 1, k > n
    assert!(matches!(fit(&[0, 1], &[0.0, 0.0], 2, 1, &p), Err(UmapError::Knn(KnnError::KTooSmall { k: 1 }))));
    assert!(fit(&[0, 1, 2, 1, 0, 2, 2, 0, 1], &[0.0; 9], 3, 3, &p).is_ok());
    assert!(matches!(fit(&[0, 1, 1, 0], &[0.0, 1.0, 0.0, 1.0], 2, 4, &p), Err(UmapError::Knn(KnnError::BadShape { .. }))));
    let (idx, dist) = (vec![0, 1, 0, 1, 1, 0, 1, 0], vec![0.0, 1.0, 1.0, 2.0, 0.0, 1.0, 1.0, 2.0]);
    assert!(matches!(fit(&idx, &dist, 2, 4, &p), Err(UmapError::Knn(KnnError::KTooLarge { k: 4, n: 2 }))));
    // n = 1: the origin (umap-learn does the same); k must be 1
    assert_eq!(fit(&[0], &[0.0], 1, 1, &p).unwrap(), vec![0.0, 0.0]);
    assert!(matches!(fit(&[0, 0], &[0.0, 0.0], 1, 2, &p), Err(UmapError::Knn(KnnError::KTooLarge { .. }))));
    // n = 2, k = 2: umap-learn raises; here a finite layout of the two cells
    let y = fit(&[0, 1, 1, 0], &[0.0, 1.0, 0.0, 1.0], 2, 2, &p).unwrap();
    assert_eq!(y.len(), 4);
    assert!(y.iter().all(|v| v.is_finite()));
    // n = 3 (umap-learn raises in its eigensolver), n = 5 with k = 5 (all cells see all others)
    for n in [3usize, 5] {
        let k = n.min(5);
        let idx: Vec<u32> = (0..n).flat_map(|i| std::iter::once(i as u32).chain((0..n as u32).filter(move |&j| j != i as u32)).take(k)).collect();
        let dist: Vec<f32> = (0..n).flat_map(|_| (0..k).map(|j| j as f32)).collect();
        let y = fit(&idx, &dist, n, k, &p).unwrap();
        assert!(y.iter().all(|v| v.is_finite()), "n = {n}");
    }
    // n_components 0 / above the supported maximum, a NaN initial layout
    let (idx, dist, n, k) = five();
    for dim in [0usize, 17] {
        assert!(matches!(fit(&idx, &dist, n, k, &UmapParams { n_components: dim, ..params() }), Err(UmapError::BadInput(_))));
    }
    let mut init = vec![0.0f32; n * 2];
    init[2 * 9 + 1] = f32::NAN;
    let e = fit(&idx, &dist, n, k, &UmapParams { init: Init::Given(init), ..params() }).unwrap_err();
    assert!(e.to_string().contains('9'), "{e}");
}

/// The five-cluster kNN with cell `v` cut off from the graph: its row holds only itself, and the other rows drop it.
fn isolate(idx: &mut [u32], dist: &mut [f32], k: usize, vs: &[usize]) {
    let n = idx.len() / k;
    for i in 0..n {
        let keep: Vec<(u32, f32)> = (0..k).map(|j| (idx[i * k + j], dist[i * k + j])).filter(|&(c, _)| c as usize == i || !vs.contains(&(c as usize))).collect();
        for j in 0..k {
            // pad with the row itself at the last kept distance (ascending, and self entries are skipped by the graph)
            let (c, d) = keep.get(j).copied().unwrap_or((i as u32, keep.last().unwrap().1));
            idx[i * k + j] = if vs.contains(&i) { i as u32 } else { c };
            dist[i * k + j] = if vs.contains(&i) { 0.0 } else { d };
        }
    }
}

#[test]
fn isolated_cells_get_nan_rows_and_do_not_disturb_the_others() {
    let (mut idx, mut dist, n, k) = five();
    isolate(&mut idx, &mut dist, k, &[7, 250]);
    let g = fuzzy_simplicial_set(&idx, &dist, n, k, &GraphParams::default()).unwrap();
    assert_eq!(isolated_vertices(&g), vec![7, 250]);
    for init in [Init::Spectral, Init::Random] {
        let p = UmapParams { init, ..params() };
        let r = fit_timed(&idx, &dist, n, k, &p).unwrap();
        assert_eq!(r.isolated, vec![7, 250]);
        assert_eq!(r.embedding.len(), n * 2);
        for i in 0..n {
            let row = &r.embedding[2 * i..2 * i + 2];
            if i == 7 || i == 250 {
                assert!(row.iter().all(|v| v.is_nan()));
            } else {
                assert!(row.iter().all(|v| v.is_finite()), "row {i} {row:?}");
            }
        }
        // deterministic
        assert_eq!(r.embedding.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), fit_timed(&idx, &dist, n, k, &p).unwrap().embedding.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
    // a given layout loses the rows of the isolated cells
    let given: Vec<f32> = (0..n * 2).map(|i| (i % 17) as f32).collect();
    let r = fit_timed(&idx, &dist, n, k, &UmapParams { init: Init::Given(given), ..params() }).unwrap();
    assert!(r.embedding.iter().enumerate().all(|(i, v)| v.is_nan() == (i / 2 == 7 || i / 2 == 250)));
}

#[test]
fn every_cell_isolated_gives_all_nan_without_panic() {
    let (n, k) = (10, 3);
    let idx: Vec<u32> = (0..n as u32).flat_map(|i| [i, i, i]).collect();
    let r = fit_timed(&idx, &vec![0.0; n * k], n, k, &params()).unwrap();
    assert_eq!(r.isolated.len(), n);
    assert!(r.embedding.iter().all(|v| v.is_nan()));
}

fn silhouette(y: &[f32], lab: &[usize]) -> f64 {
    let n = lab.len();
    let d = |a: usize, b: usize| (((y[2 * a] - y[2 * b]) as f64).powi(2) + ((y[2 * a + 1] - y[2 * b + 1]) as f64).powi(2)).sqrt();
    let classes = lab.iter().max().unwrap() + 1;
    let mut total = 0.0;
    for i in 0..n {
        let (mut sum, mut cnt) = (vec![0.0; classes], vec![0usize; classes]);
        for j in 0..n {
            if j != i {
                sum[lab[j]] += d(i, j);
                cnt[lab[j]] += 1;
            }
        }
        let a = sum[lab[i]] / cnt[lab[i]] as f64;
        let b = (0..classes).filter(|&c| c != lab[i]).map(|c| sum[c] / cnt[c] as f64).fold(f64::INFINITY, f64::min);
        total += (b - a) / a.max(b);
    }
    total / n as f64
}

/// (silhouette, min centroid distance / max cluster radius) for the five clusters (cell i in cluster i / 80).
fn cluster_quality(y: &[f32]) -> (f64, f64) {
    let lab: Vec<usize> = (0..400).map(|i| i / 80).collect();
    let cen: Vec<[f64; 2]> = (0..5).map(|c| [0, 1].map(|d| (c * 80..(c + 1) * 80).map(|i| y[2 * i + d] as f64).sum::<f64>() / 80.0)).collect();
    let radius = (0..400).map(|i| ((y[2 * i] as f64 - cen[lab[i]][0]).powi(2) + (y[2 * i + 1] as f64 - cen[lab[i]][1]).powi(2)).sqrt()).fold(0.0, f64::max);
    let sep = (0..5).flat_map(|a| (0..a).map(move |b| (a, b))).map(|(a, b)| ((cen[a][0] - cen[b][0]).powi(2) + (cen[a][1] - cen[b][1]).powi(2)).sqrt()).fold(f64::INFINITY, f64::min);
    (silhouette(y, &lab), sep / radius)
}

#[test]
fn five_clusters_stay_separate_with_the_grid_and_with_centroids() {
    let (idx, dist, n, k) = five();
    let g = fuzzy_simplicial_set(&idx, &dist, n, k, &GraphParams::default()).unwrap();
    assert_eq!(umapx::init::connected_components(&g).0, 5);
    let centroids: Vec<f32> = text("degenerate_5cl", "centroids");
    let grid = fit(&idx, &dist, n, k, &params()).unwrap();
    let cent = fit(&idx, &dist, n, k, &UmapParams { component_centroids: Some(centroids), ..params() }).unwrap();
    let rand = fit(&idx, &dist, n, k, &UmapParams { init: Init::Random, ..params() }).unwrap();
    for (name, y) in [("grid", &grid), ("centroids", &cent), ("random", &rand)] {
        assert!(y.iter().all(|v| v.is_finite()));
        let (s, sep) = cluster_quality(y);
        println!("5 clusters, init {name}: silhouette {s:.4}, min centroid distance / max radius {sep:.2}");
    }
    for y in [&grid, &cent] {
        let (s, sep) = cluster_quality(y);
        assert!(s > 0.85, "silhouette {s}");
        assert!(sep > 2.0, "clusters too close: {sep}");
    }
    // the grid is deterministic and thread-count independent
    assert_eq!(grid, fit(&idx, &dist, n, k, &params()).unwrap());
    // wrong number of centroids / NaN centroids: an error, not garbage
    let bad = UmapParams { component_centroids: Some(vec![1.0; 7]), ..params() };
    assert!(matches!(fit(&idx, &dist, n, k, &bad), Err(UmapError::Init(umapx::init::InitError::BadCentroids(_)))));
    let nan = UmapParams { component_centroids: Some(vec![f32::NAN; 25]), ..params() };
    assert!(matches!(fit(&idx, &dist, n, k, &nan), Err(UmapError::Init(_))));
}
