//! UMAP spectral initialisation, following umap-learn 0.5.12 (`umap.spectral.spectral_layout` and
//! `umap_.noisy_scale_coords`).
//!
//! The embedding is made of the eigenvectors of the normalised Laplacian `L = I - D^-1/2 A D^-1/2` of the
//! symmetric fuzzy graph `A`, for the `dim` smallest eigenvalues after the trivial one (`D^1/2 1`). Eigenvectors
//! are defined up to sign (and up to rotation inside degenerate eigenspaces), so the signs here can differ
//! from umap-learn's.
//!
//! Solvers (pure Rust, no C dependencies):
//! * `n < DENSE_MAX`: dense symmetric eigendecomposition of `L` (faer).
//! * otherwise: block LOBPCG on `D^-1/2 A D^-1/2` for its largest eigenpairs, with the trivial eigenvector
//!   deflated (see [`crate::lobpcg`]). Results do not depend on the number of threads.
//!
//! Disconnected graphs: components are laid out like `multi_component_layout` (each one embedded on its own,
//! scaled and placed at a meta position). umap-learn computes the meta positions of the components from
//! the data centroids when there are more than `2 * dim` components; the data is not available here, so that
//! case is an error ([`InitError::TooManyComponents`]) and [`spectral_init`] falls back to uniform random
//! coordinates in `[-10, 10]` (what umap-learn itself does when its eigensolver fails). Up to `2 * dim`
//! components are fully supported (meta positions `+-e_i`, no data needed).
//!
//! Random draws use ChaCha8 seeded from `seed`: deterministic, but not numpy's stream.

use crate::graph::Csr;
use faer::Mat;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Graphs smaller than this use the dense eigensolver.
pub const DENSE_MAX: usize = 2048;

#[derive(Debug, Clone, PartialEq)]
pub enum InitError {
    /// `n_components` is zero or too large for the graph.
    BadInput(String),
    /// `component_centroids` has the wrong length or non-finite values.
    BadCentroids(String),
    /// More than `2 * dim` connected components: needs the data centroids, which are not available.
    TooManyComponents { components: usize, max: usize },
    /// The eigensolver did not reach the tolerance (best residual norm given).
    NoConvergence { residual: f64 },
    /// A vertex with zero total weight in a connected graph part (cannot normalise).
    ZeroDegree,
}

impl std::fmt::Display for InitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InitError::BadInput(s) => write!(f, "bad input: {s}"),
            InitError::BadCentroids(s) => write!(f, "bad component centroids: {s}"),
            InitError::TooManyComponents { components, max } => write!(
                f,
                "graph has {components} connected components, spectral init supports at most {max} (2 * dim) without data centroids"
            ),
            InitError::NoConvergence { residual } => write!(f, "eigensolver did not converge (residual {residual:e})"),
            InitError::ZeroDegree => write!(f, "vertex with zero degree"),
        }
    }
}

impl std::error::Error for InitError {}

/// Connected components of the (symmetric) graph: (count, label per vertex). Labels are numbered in order of the
/// lowest vertex of each component, as scipy does.
pub fn connected_components(graph: &Csr) -> (usize, Vec<u32>) {
    let n = graph.n;
    let mut labels = vec![u32::MAX; n];
    let mut count = 0u32;
    let mut stack = Vec::new();
    for s in 0..n {
        if labels[s] != u32::MAX {
            continue;
        }
        labels[s] = count;
        stack.push(s);
        while let Some(u) = stack.pop() {
            for &v in &graph.indices[graph.indptr[u]..graph.indptr[u + 1]] {
                if labels[v as usize] == u32::MAX {
                    labels[v as usize] = count;
                    stack.push(v as usize);
                }
            }
        }
        count += 1;
    }
    (count as usize, labels)
}

/// Spectral initialisation, row-major `n x n_components`. Falls back to uniform random coordinates in
/// `[-10, 10]` (with a warning on stderr) when [`try_spectral_init`] fails, like umap-learn does.
pub fn spectral_init(graph: &Csr, n_components: usize, seed: u64) -> Vec<f32> {
    match try_spectral_init(graph, n_components, seed) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("umapx: spectral initialisation failed ({e}); falling back to random initialisation");
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5eed_f00d);
            (0..graph.n * n_components).map(|_| rng.random_range(-10.0f32..10.0)).collect()
        }
    }
}

/// Like [`spectral_init`] but reports failures instead of falling back.
pub fn try_spectral_init(graph: &Csr, n_components: usize, seed: u64) -> Result<Vec<f32>, InitError> {
    if n_components == 0 {
        return Err(InitError::BadInput("n_components is 0".into()));
    }
    let t = std::time::Instant::now();
    let (nc, labels) = connected_components(graph);
    if std::env::var_os("UMAPX_INIT_TRACE").is_some() {
        eprintln!("umapx init: connected components {:.3} s", t.elapsed().as_secs_f64());
    }
    if nc > 1 {
        return multi_component_layout(graph, nc, &labels, n_components, seed, None);
    }
    Ok(connected_layout(graph, n_components, seed)?.into_iter().map(|x| x as f32).collect())
}

/// Like [`try_spectral_init`], but with more than `2 * n_components` components the components are placed by
/// [`crate::placement`] instead of failing: on a grid (ordered by size), or, with `centroids` (row-major, one
/// row per component in [`connected_components`] label order), from a spectral embedding of the centroids.
pub fn try_spectral_init_placed(graph: &Csr, n_components: usize, seed: u64, centroids: Option<&[f32]>) -> Result<Vec<f32>, InitError> {
    if n_components == 0 {
        return Err(InitError::BadInput("n_components is 0".into()));
    }
    let (nc, labels) = connected_components(graph);
    if nc <= 1 {
        return Ok(connected_layout(graph, n_components, seed)?.into_iter().map(|x| x as f32).collect());
    }
    let meta = if nc > 2 * n_components {
        let mut sizes = vec![0usize; nc];
        for &l in &labels {
            sizes[l as usize] += 1;
        }
        Some(match centroids {
            Some(c) => crate::placement::centroid_meta(c, &sizes, n_components)?,
            None => crate::placement::grid_meta(&sizes, n_components),
        })
    } else {
        None
    };
    multi_component_layout(graph, nc, &labels, n_components, seed, meta)
}

fn multi_component_layout(graph: &Csr, nc: usize, labels: &[u32], dim: usize, seed: u64, placed: Option<Vec<f64>>) -> Result<Vec<f32>, InitError> {
    let meta = match placed {
        Some(m) => m,
        None => {
            if nc > 2 * dim {
                return Err(InitError::TooManyComponents { components: nc, max: 2 * dim });
            }
            // meta positions: +e_i for the first ceil(nc/2) components, then -e_i
            let k = nc.div_ceil(2);
            let mut meta = vec![0.0f64; nc * dim];
            for c in 0..nc {
                if c < k {
                    meta[c * dim + c] = 1.0;
                } else {
                    meta[c * dim + (c - k)] = -1.0;
                }
            }
            meta
        }
    };
    let ts = std::time::Instant::now();
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); nc];
    for (v, &l) in labels.iter().enumerate() {
        members[l as usize].push(v);
    }
    let mut local = vec![0usize; graph.n];
    let mut result = vec![0.0f32; graph.n * dim];
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xc0ffee);
    for (c, nodes) in members.iter().enumerate() {
        let mc = &meta[c * dim..(c + 1) * dim];
        let data_range = (0..nc)
            .filter(|&o| o != c)
            .map(|o| meta[o * dim..(o + 1) * dim].iter().zip(mc).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt())
            .filter(|&d| d > 0.0)
            .fold(f64::INFINITY, f64::min)
            / 2.0;
        // identical meta positions (centroids that coincide) leave no distance to scale by
        let data_range = if data_range.is_finite() && data_range > 0.0 { data_range } else { 1.0 };
        let m = nodes.len();
        if m < 2 * dim || m <= dim + 1 {
            for &v in nodes {
                for d in 0..dim {
                    result[v * dim + d] = (rng.random_range(-data_range..data_range) + mc[d]) as f32;
                }
            }
            continue;
        }
        for (i, &v) in nodes.iter().enumerate() {
            local[v] = i;
        }
        let mut indptr = Vec::with_capacity(m + 1);
        indptr.push(0usize);
        for &v in nodes {
            indptr.push(indptr[indptr.len() - 1] + graph.indptr[v + 1] - graph.indptr[v]);
        }
        let (mut indices, mut data) = (vec![0u32; indptr[m]], vec![0.0f32; indptr[m]]);
        // rows in blocks, copied in parallel (a pure per-entry mapping: any split gives the same arrays)
        const BLOCK: usize = 4096;
        let mut blocks = Vec::with_capacity(m / BLOCK + 1);
        let (mut ri, mut rd) = (&mut indices[..], &mut data[..]);
        for a in (0..m).step_by(BLOCK) {
            let len = indptr[(a + BLOCK).min(m)] - indptr[a];
            let (hi, ti) = ri.split_at_mut(len);
            let (hd, td) = rd.split_at_mut(len);
            blocks.push((a, hi, hd));
            ri = ti;
            rd = td;
        }
        blocks.into_par_iter().for_each(|(a, bi, bd)| {
            let mut o = 0;
            for &v in &nodes[a..(a + BLOCK).min(m)] {
                for p in graph.indptr[v]..graph.indptr[v + 1] {
                    bi[o] = local[graph.indices[p] as usize] as u32;
                    bd[o] = graph.data[p];
                    o += 1;
                }
            }
        });
        let sub = Csr { n: m, indptr, indices, data };
        if std::env::var_os("UMAPX_INIT_TRACE").is_some() {
            eprintln!("umapx init: subgraph {c} built at {:.3} s", ts.elapsed().as_secs_f64());
        }
        let emb = connected_layout(&sub, dim, seed.wrapping_add(c as u64 + 1))?;
        let expansion = data_range / emb.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
        for (i, &v) in nodes.iter().enumerate() {
            for d in 0..dim {
                result[v * dim + d] = (emb[i * dim + d] * expansion + mc[d]) as f32;
            }
        }
    }
    Ok(result)
}

/// Eigenvectors 1..=dim (ascending eigenvalue of L) of a connected graph, row-major `n x dim`, f64.
fn connected_layout(graph: &Csr, dim: usize, seed: u64) -> Result<Vec<f64>, InitError> {
    let n = graph.n;
    if n <= dim + 1 {
        return Err(InitError::BadInput(format!("{n} vertices is too few for {dim} components")));
    }
    let deg: Vec<f64> = (0..n)
        .map(|i| graph.data[graph.indptr[i]..graph.indptr[i + 1]].iter().map(|&x| x as f64).sum())
        .collect();
    if deg.iter().any(|&d| d <= 0.0) {
        return Err(InitError::ZeroDegree);
    }
    let isd: Vec<f64> = deg.iter().map(|d| 1.0 / d.sqrt()).collect();
    if std::env::var_os("UMAPX_INIT_TRACE").is_some() {
        eprintln!("umapx init: degrees of {n} vertices done");
    }
    if n < DENSE_MAX {
        let mut l = vec![0.0f64; n * n];
        for i in 0..n {
            l[i * n + i] += 1.0;
            for p in graph.indptr[i]..graph.indptr[i + 1] {
                let j = graph.indices[p] as usize;
                l[i * n + j] -= isd[i] * graph.data[p] as f64 * isd[j];
            }
        }
        let (_, vecs) = eigh(&l, n);
        return Ok((0..n).flat_map(|i| (1..=dim).map(move |c| (i, c))).map(|(i, c)| vecs[i * n + c]).collect());
    }
    // the kernels are small (a few flops per row): more than about one thread per 1000 rows (and than 32 in all)
    // only adds synchronisation overhead (measured at n = 10k, 20k and 69k)
    // (the cap rises to 64 from 500k rows: at 1M rows 64 threads were 1.2x faster than 32, measured)
    let cap = if n >= 500_000 { 64 } else { 32 };
    let threads = rayon::current_num_threads().min((n / 1000).clamp(1, cap));
    match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
        Ok(pool) => pool.install(|| crate::lobpcg::layout(graph, &isd, &deg, dim, seed)),
        Err(_) => crate::lobpcg::layout(graph, &isd, &deg, dim, seed),
    }
}

/// Dense symmetric eigendecomposition: (ascending eigenvalues, row-major eigenvector matrix with vectors in columns).
pub(crate) fn eigh(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let m = Mat::<f64>::from_fn(n, n, |i, j| 0.5 * (a[i * n + j] + a[j * n + i]));
    let e = m.self_adjoint_eigen(faer::Side::Lower).expect("symmetric eigendecomposition");
    let s = e.S().column_vector();
    let u = e.U();
    ((0..n).map(|i| s[i]).collect(), (0..n * n).map(|x| u[(x / n, x % n)]).collect())
}

pub(crate) fn normal(rng: &mut ChaCha8Rng) -> f64 {
    let (u1, u2): (f64, f64) = (1.0 - rng.random::<f64>(), rng.random::<f64>());
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// umap-learn's `noisy_scale_coords(max_coord=10, noise=1e-4)` on a row-major `n x dim` embedding, in place:
/// scale so that the largest absolute coordinate is 10, then (if `noise`) add `N(0, 1e-4)` noise from a
/// ChaCha8 stream seeded with `seed`. An all-zero embedding is left unscaled.
pub fn rescale_init(emb: &mut [f32], n: usize, dim: usize, seed: u64, noise: bool) {
    assert_eq!(emb.len(), n * dim, "embedding length must be n * dim");
    let max = emb.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
    if max > 0.0 && max.is_finite() {
        let expansion = 10.0f64 / max as f64;
        for x in emb.iter_mut() {
            *x = (*x as f64 * expansion) as f32;
        }
    }
    if noise {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for x in emb.iter_mut() {
            *x += (normal(&mut rng) * 1e-4) as f32;
        }
    }
}
