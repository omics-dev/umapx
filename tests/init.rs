use std::path::{Path, PathBuf};
use std::time::Instant;
use umapx::graph::Csr;
use umapx::init::{connected_components, rescale_init, spectral_init, try_spectral_init, InitError};

fn text<T: std::str::FromStr>(p: &Path) -> Vec<T> {
    std::fs::read_to_string(p).unwrap().lines().map(|l| l.trim().parse().ok().unwrap()).collect()
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn bin<const W: usize, T>(p: &Path, f: impl Fn([u8; W]) -> T) -> Vec<T> {
    std::fs::read(p).unwrap().chunks_exact(W).map(|c| f(c.try_into().unwrap())).collect()
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn graph_300() -> Csr {
    let d = fixtures().join("graph_300_k15");
    Csr { n: 300, indptr: text(&d.join("ref_indptr.txt")), indices: text(&d.join("ref_indices.txt")), data: text(&d.join("ref_data.txt")) }
}

/// Per column: (|r|, max abs error after aligning the sign of `a` to `b`) for row-major n x dim arrays.
fn compare(a: &[f32], b: &[f32], dim: usize) -> Vec<(f64, f64)> {
    (0..dim)
        .map(|c| {
            let (x, y): (Vec<f64>, Vec<f64>) = a.chunks(dim).zip(b.chunks(dim)).map(|(p, q)| (p[c] as f64, q[c] as f64)).unzip();
            let m = x.len() as f64;
            let (mx, my) = (x.iter().sum::<f64>() / m, y.iter().sum::<f64>() / m);
            let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
            for (p, q) in x.iter().zip(&y) {
                sxy += (p - mx) * (q - my);
                sxx += (p - mx) * (p - mx);
                syy += (q - my) * (q - my);
            }
            let s = if sxy < 0.0 { -1.0 } else { 1.0 };
            // centred error: a sign flip of a component's eigenvector leaves its offset (meta position) unchanged
            let err = x.iter().zip(&y).map(|(p, q)| (s * (p - mx) - (q - my)).abs()).fold(0.0, f64::max);
            ((sxy / (sxx * syy).sqrt()).abs(), err)
        })
        .collect()
}

fn graph_dir(d: &Path) -> Csr {
    Csr { n: 300, indptr: text(&d.join("indptr.txt")), indices: text(&d.join("indices.txt")), data: text(&d.join("data.txt")) }
}

/// Compares per connected component (the sign is free per component and column); returns the worst (|r|, err).
fn check_case(name: &str, g: &Csr, dir: &Path, dims: &[usize], want_nc: usize) {
    let (nc, labels) = connected_components(g);
    assert_eq!(nc, want_nc);
    for &dim in dims {
        let want: Vec<f32> = text(&dir.join(format!("spectral_dim{dim}.txt")));
        let got = spectral_init(g, dim, 0);
        assert_eq!(got.len(), g.n * dim);
        for l in 0..nc as u32 {
            let rows: Vec<usize> = (0..g.n).filter(|&i| labels[i] == l).collect();
            let pick = |v: &[f32]| -> Vec<f32> { rows.iter().flat_map(|&i| v[i * dim..(i + 1) * dim].to_vec()).collect() };
            for (c, (r, err)) in compare(&pick(&got), &pick(&want), dim).into_iter().enumerate() {
                println!("{name} dim={dim} comp {l} ({} pts) col {c}: |r|={r:.9} max abs err={err:e}", rows.len());
                assert!(r > 0.999 && err < 1e-4, "{name} dim {dim} comp {l} col {c}: r={r} err={err}");
            }
        }
    }
}

#[test]
fn connected_fixture_matches_umap_learn() {
    let d = fixtures().join("init_conn_k15");
    check_case("connected", &graph_dir(&d), &d, &[2, 3], 1);
}

#[test]
fn three_component_fixture_matches_umap_learn() {
    check_case("3comp", &graph_300(), &fixtures().join("init_300_k15"), &[2, 3], 3);
}

#[test]
fn two_component_fixture_matches_umap_learn() {
    let d = fixtures().join("init_2comp_k15");
    let g = graph_dir(&d);
    check_case("2comp", &g, &d, &[2, 3], 2);
    // placement for dim 2: component centres at +-e_0, extent at most the half meta distance (1)
    let got = spectral_init(&g, 2, 0);
    let (nc, labels) = connected_components(&g);
    assert_eq!(nc, 2);
    for (i, p) in got.chunks(2).enumerate() {
        let c = if labels[i] == 0 { 1.0 } else { -1.0 };
        assert!((p[0] - c).abs() <= 1.0 + 1e-5 && p[1].abs() <= 1.0 + 1e-5);
    }
}

#[test]
fn too_many_components_is_an_error_and_spectral_init_falls_back() {
    // 5 disjoint cliques of 10, dim 2: 5 > 2 * 2
    let (m, k) = (10usize, 5usize);
    let (mut indptr, mut indices, mut data) = (vec![0usize], vec![], vec![]);
    for v in 0..m * k {
        let base = v / m * m;
        for u in base..base + m {
            if u != v {
                indices.push(u as u32);
                data.push(1.0f32);
            }
        }
        indptr.push(indices.len());
    }
    let g = Csr { n: m * k, indptr, indices, data };
    assert_eq!(try_spectral_init(&g, 2, 1), Err(InitError::TooManyComponents { components: 5, max: 4 }));
    let f = spectral_init(&g, 2, 1);
    assert_eq!(f.len(), m * k * 2);
    assert!(f.iter().all(|x| x.abs() <= 10.0));
    assert_eq!(f, spectral_init(&g, 2, 1));
    assert!(try_spectral_init(&g, 0, 1).is_err());
}

/// Connected expander-like graph with n >= 2048 (iterative solver): ring plus pseudo-random chords.
fn big_graph(n: usize) -> Csr {
    let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    let mut state = 12345u64;
    let mut add = |a: usize, b: usize, w: f32| {
        if a != b {
            adj[a].push((b as u32, w));
            adj[b].push((a as u32, w));
        }
    };
    for i in 0..n {
        add(i, (i + 1) % n, 1.0);
        for _ in 0..6 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            add(i, (state >> 33) as usize % n, 0.2 + ((state >> 20) & 7) as f32 / 8.0);
        }
    }
    let (mut indptr, mut indices, mut data) = (vec![0usize], vec![], vec![]);
    for row in adj.iter_mut() {
        row.sort_by_key(|e| e.0);
        row.dedup_by_key(|e| e.0);
        for &(j, w) in row.iter() {
            indices.push(j);
            data.push(w);
        }
        indptr.push(indices.len());
    }
    // symmetric after dedup? weights of duplicate edges may differ between rows: symmetrise by min over both views
    let g = Csr { n, indptr, indices, data };
    let mut data = g.data.clone();
    for i in 0..n {
        for q in g.indptr[i]..g.indptr[i + 1] {
            let j = g.indices[q] as usize;
            let (cj, wj) = g.row(j);
            let w2 = wj[cj.binary_search(&(i as u32)).unwrap()];
            data[q] = data[q].min(w2);
        }
    }
    Csr { data, ..g }
}

#[test]
fn iterative_solver_is_thread_count_independent_and_converged() {
    let g = big_graph(3000);
    assert_eq!(connected_components(&g).0, 1);
    let run = |t: usize| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap().install(|| spectral_init(&g, 3, 5));
    let a = run(1);
    assert_eq!(a, run(4));
    assert_eq!(a, run(3));
    assert_eq!(a, run(16));
    assert_eq!(a, run(1));
    // eigen-residual of L v = (1 - theta) v and orthogonality to the trivial eigenvector sqrt(deg)
    let deg: Vec<f64> = (0..g.n).map(|i| g.row(i).1.iter().map(|&x| x as f64).sum()).collect();
    for c in 0..3 {
        let v: Vec<f64> = (0..g.n).map(|i| a[i * 3 + c] as f64).collect();
        let mv: Vec<f64> = (0..g.n)
            .map(|i| {
                let (cols, w) = g.row(i);
                cols.iter().zip(w).map(|(&j, &x)| x as f64 / (deg[i] * deg[j as usize]).sqrt() * v[j as usize]).sum()
            })
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let theta = v.iter().zip(&mv).map(|(x, y)| x * y).sum::<f64>() / (norm * norm);
        let res = v.iter().zip(&mv).map(|(x, y)| (y - theta * x).powi(2)).sum::<f64>().sqrt() / norm;
        let ortho = v.iter().zip(&deg).map(|(x, d)| x * d.sqrt()).sum::<f64>().abs() / norm / deg.iter().sum::<f64>().sqrt();
        println!("big col {c}: norm {norm:.6} theta {theta:.6} residual {res:e} overlap with trivial {ortho:e}");
        assert!((norm - 1.0).abs() < 1e-5 && res < 1e-4 && ortho < 1e-5);
    }
}

#[test]
fn deterministic_for_a_seed() {
    let g = graph_300();
    let a = spectral_init(&g, 2, 5);
    assert_eq!(a, spectral_init(&g, 2, 5));
}

#[test]
fn rescale_init_scales_to_ten_and_adds_seeded_noise() {
    let n = 20_000;
    let mut e: Vec<f32> = (0..n * 2).map(|i| ((i * 7919) % 1000) as f32 / 37.0 - 13.0).collect();
    let orig = e.clone();
    let mut plain = e.clone();
    rescale_init(&mut plain, n, 2, 3, false);
    let max = plain.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
    assert!((max - 10.0).abs() < 1e-5, "max {max}");
    rescale_init(&mut e, n, 2, 3, true);
    let diff: Vec<f64> = e.iter().zip(&plain).map(|(a, b)| (*a - *b) as f64).collect();
    let mean = diff.iter().sum::<f64>() / diff.len() as f64;
    let sd = (diff.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / diff.len() as f64).sqrt();
    println!("noise mean {mean:e} sd {sd:e}");
    assert!((sd - 1e-4).abs() < 5e-6 && mean.abs() < 5e-6);
    let mut again = orig.clone();
    rescale_init(&mut again, n, 2, 3, true);
    assert_eq!(again, e);
    let mut other = orig;
    rescale_init(&mut other, n, 2, 4, true);
    assert_ne!(other, e);
    let mut zeros = vec![0.0f32; 6];
    rescale_init(&mut zeros, 3, 2, 0, false);
    assert!(zeros.iter().all(|&x| x == 0.0));
}

/// `$UMAPX_GRAPH_DIR`, default `$TMPDIR/umapx-graph`.
fn graph_dir_env() -> PathBuf {
    std::env::var_os("UMAPX_GRAPH_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var("TMPDIR").unwrap()).join("umapx-graph"))
}

fn brain(tag: &str) -> (Csr, Vec<f32>) {
    let d = graph_dir_env();
    let g = Csr {
        n: 0,
        indptr: bin(&d.join(format!("{tag}_ref_indptr.bin")), |b: [u8; 8]| u64::from_le_bytes(b) as usize),
        indices: bin(&d.join(format!("{tag}_ref_indices.bin")), u32::from_le_bytes),
        data: bin(&d.join(format!("{tag}_ref_data.bin")), f32::from_le_bytes),
    };
    let want = bin(&d.join(format!("{tag}_init_dim2.bin")), f32::from_le_bytes);
    (Csr { n: g.indptr.len() - 1, ..g }, want)
}

/// Also works on the 69k BMMC graph with `UMAPX_GRAPH_DIR` pointing at its files and `UMAPX_TAGS=k16`.
/// Needs `$TMPDIR/umapx-graph/{k16,k12}_*.bin` (tools/gen_graph_reference.py brain, tools/gen_init_reference.py brain).
#[test]
#[ignore]
fn brain10k_matches_umap_learn() {
    let tags = std::env::var("UMAPX_TAGS").unwrap_or_else(|_| "k16,k12".into());
    for tag in tags.split(',') {
        let (g, want) = brain(tag);
        let (nc, labels) = connected_components(&g);
        let t = Instant::now();
        let got = spectral_init(&g, 2, 0);
        println!("brain10k {tag}: n={} umapx spectral_init {:.3} s", g.n, t.elapsed().as_secs_f64());
        for l in 0..nc as u32 {
            let rows: Vec<usize> = (0..g.n).filter(|&i| labels[i] == l).collect();
            if rows.len() < 10 {
                continue; // tiny components are random in umap-learn
            }
            let pick = |v: &[f32]| -> Vec<f32> { rows.iter().flat_map(|&i| v[i * 2..i * 2 + 2].to_vec()).collect() };
            for (c, (r, err)) in compare(&pick(&got), &pick(&want), 2).into_iter().enumerate() {
                println!("brain10k {tag} comp {l} ({} pts) col {c}: |r|={r:.9} max abs err={err:e}", rows.len());
                assert!(r > 0.999, "{tag} comp {l} col {c}: r={r}");
            }
        }
        let mut a = got.clone();
        let mut b = got;
        rescale_init(&mut a, g.n, 2, 1, true);
        rescale_init(&mut b, g.n, 2, 1, true);
        assert_eq!(a, b);
    }
}

/// Residual of `L v = (1 - theta) v` and overlap with the trivial eigenvector for column `c` of an `n x dim` embedding.
fn column_residual(g: &Csr, a: &[f32], dim: usize, c: usize) -> (f64, f64) {
    let deg: Vec<f64> = (0..g.n).map(|i| g.row(i).1.iter().map(|&x| x as f64).sum()).collect();
    let v: Vec<f64> = (0..g.n).map(|i| a[i * dim + c] as f64).collect();
    let mv: Vec<f64> = (0..g.n)
        .map(|i| {
            let (cols, w) = g.row(i);
            cols.iter().zip(w).map(|(&j, &x)| x as f64 / (deg[i] * deg[j as usize]).sqrt() * v[j as usize]).sum()
        })
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let theta = v.iter().zip(&mv).map(|(x, y)| x * y).sum::<f64>() / (norm * norm);
    let res = v.iter().zip(&mv).map(|(x, y)| (y - theta * x).powi(2)).sum::<f64>().sqrt() / norm;
    let ortho = v.iter().zip(&deg).map(|(x, d)| x * d.sqrt()).sum::<f64>().abs() / norm / deg.iter().sum::<f64>().sqrt();
    (res, ortho)
}

/// 100 000 vertices: the multilevel start (graphs from `MULTILEVEL_MIN` = 100 000 vertices) and its looser tolerance.
#[test]
fn large_graph_is_thread_count_independent_and_converged() {
    let g = big_graph(100_000);
    assert_eq!(connected_components(&g).0, 1);
    let run = |t: usize| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap().install(|| spectral_init(&g, 2, 5));
    let a = run(4);
    assert_eq!(a, run(1));
    assert_eq!(a, run(16));
    for c in 0..2 {
        let (res, ortho) = column_residual(&g, &a, 2, c);
        println!("large col {c}: residual {res:e} overlap with trivial {ortho:e}");
        assert!(res < 2e-5 && ortho < 1e-5, "col {c}: residual {res}, overlap {ortho}");
    }
}
