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
//!   deflated (cf. the randomised block iteration in `scdeeptools/rust/src/spectral.rs`). Sparse products and
//!   Gram matrices run in parallel over fixed row chunks and are summed in a fixed order, so results do not
//!   depend on the number of threads.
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
const ROW_CHUNK: usize = 1024;
/// Minimum rows per rayon task in the row-wise kernels (the work per row is tiny; more tasks only add overhead).
const MIN_ROWS: usize = 1024;
const TOL: f64 = 1e-6;
const ACCEPT_TOL: f64 = 1e-4;
const MAX_ITER: usize = 5000;

#[derive(Debug, Clone, PartialEq)]
pub enum InitError {
    /// `n_components` is zero or too large for the graph.
    BadInput(String),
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
    let (nc, labels) = connected_components(graph);
    if nc > 1 {
        return multi_component_layout(graph, nc, &labels, n_components, seed);
    }
    Ok(connected_layout(graph, n_components, seed)?.into_iter().map(|x| x as f32).collect())
}

fn multi_component_layout(graph: &Csr, nc: usize, labels: &[u32], dim: usize, seed: u64) -> Result<Vec<f32>, InitError> {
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
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for &v in nodes {
            for p in graph.indptr[v]..graph.indptr[v + 1] {
                indices.push(local[graph.indices[p] as usize] as u32);
                data.push(graph.data[p]);
            }
            indptr.push(indices.len());
        }
        let sub = Csr { n: m, indptr, indices, data };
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
    // the kernels are small (a few flops per row): more than about one thread per 2500 rows only adds overhead
    let threads = rayon::current_num_threads().min((n / 2500).max(1));
    match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
        Ok(pool) => pool.install(|| lobpcg_layout(graph, &isd, &deg, dim, seed)),
        Err(_) => lobpcg_layout(graph, &isd, &deg, dim, seed),
    }
}

/// Dense symmetric eigendecomposition: (ascending eigenvalues, row-major eigenvector matrix with vectors in columns).
fn eigh(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let m = Mat::<f64>::from_fn(n, n, |i, j| 0.5 * (a[i * n + j] + a[j * n + i]));
    let e = m.self_adjoint_eigen(faer::Side::Lower).expect("symmetric eigendecomposition");
    let s = e.S().column_vector();
    let u = e.U();
    ((0..n).map(|i| s[i]).collect(), (0..n * n).map(|x| u[(x / n, x % n)]).collect())
}

/// Normalised adjacency `D^-1/2 A D^-1/2` in CSR form (f64 values).
struct Norm<'a> {
    g: &'a Csr,
    w: Vec<f64>,
}

impl Norm<'_> {
    /// `y = M x` for row-major `n x p` blocks.
    fn apply(&self, x: &[f64], p: usize) -> Vec<f64> {
        let mut y = vec![0.0f64; x.len()];
        y.par_chunks_mut(p).enumerate().with_min_len(MIN_ROWS).for_each(|(i, yi)| {
            for q in self.g.indptr[i]..self.g.indptr[i + 1] {
                let xj = &x[self.g.indices[q] as usize * p..][..p];
                let w = self.w[q];
                for (a, b) in yi.iter_mut().zip(xj) {
                    *a += w * b;
                }
            }
        });
        y
    }
}

/// `A^T B` for row-major `n x qa`, `n x qb`; fixed chunking and summation order (thread-count independent).
fn gram(a: &[f64], qa: usize, b: &[f64], qb: usize) -> Vec<f64> {
    gram_impl(a, qa, b, qb, false)
}

/// Like [`gram`] for a matrix known to be symmetric (`A^T A`, or `S^T M S`): computes the upper triangle and mirrors it.
fn gram_sym(a: &[f64], b: &[f64], q: usize) -> Vec<f64> {
    gram_impl(a, q, b, q, true)
}

fn gram_impl(a: &[f64], qa: usize, b: &[f64], qb: usize, sym: bool) -> Vec<f64> {
    let parts: Vec<Vec<f64>> = a
        .par_chunks(ROW_CHUNK * qa)
        .zip(b.par_chunks(ROW_CHUNK * qb))
        .map(|(ca, cb)| {
            let mut g = vec![0.0f64; qa * qb];
            for (ra, rb) in ca.chunks_exact(qa).zip(cb.chunks_exact(qb)) {
                for (i, &x) in ra.iter().enumerate() {
                    let from = if sym { i } else { 0 };
                    for (gij, &y) in g[i * qb + from..(i + 1) * qb].iter_mut().zip(&rb[from..]) {
                        *gij += x * y;
                    }
                }
            }
            g
        })
        .collect();
    let mut g = vec![0.0f64; qa * qb];
    for part in parts {
        for (a, b) in g.iter_mut().zip(part) {
            *a += b;
        }
    }
    if sym {
        for i in 0..qa {
            for j in 0..i {
                g[i * qb + j] = g[j * qb + i];
            }
        }
    }
    g
}

/// `S C` for row-major `n x q` and `q x p`.
fn mul_small(s: &[f64], q: usize, c: &[f64], p: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; s.len() / q * p];
    out.par_chunks_mut(p).zip(s.par_chunks(q)).with_min_len(MIN_ROWS).for_each(|(o, row)| {
        for (k, &x) in row.iter().enumerate() {
            for (a, &b) in o.iter_mut().zip(&c[k * p..(k + 1) * p]) {
                *a += x * b;
            }
        }
    });
    out
}

/// `S[:, p..] C[p.., :]` for row-major `n x q` `s` and `q x p` `c`.
fn mul_small_cols(s: &[f64], q: usize, p: usize, c: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; s.len() / q * p];
    out.par_chunks_mut(p).zip(s.par_chunks(q)).with_min_len(MIN_ROWS).for_each(|(o, row)| {
        for (k, &x) in row.iter().enumerate().skip(p) {
            for (a, &b) in o.iter_mut().zip(&c[k * p..(k + 1) * p]) {
                *a += x * b;
            }
        }
    });
    out
}

/// Row-wise concatenation of blocks with `p` columns each.
fn hcat(blocks: &[&[f64]], p: usize) -> Vec<f64> {
    let q = blocks.len() * p;
    let mut out = vec![0.0f64; blocks[0].len() / p * q];
    out.par_chunks_mut(q).enumerate().with_min_len(MIN_ROWS).for_each(|(i, row)| {
        for (b, blk) in blocks.iter().enumerate() {
            row[b * p..(b + 1) * p].copy_from_slice(&blk[i * p..(i + 1) * p]);
        }
    });
    out
}

/// SVQB orthonormalisation from the Gram matrix `g` (q x q) of a block `S`: returns `W` (q x r) such that
/// `S W` is orthonormal, dropping directions with Gram eigenvalue below `1e-10` of the largest.
fn svqb_weights(g: &[f64], q: usize) -> (Vec<f64>, usize) {
    let (vals, vecs) = eigh(g, q);
    let keep: Vec<usize> = (0..q).filter(|&j| vals[j] > 1e-10 * vals[q - 1].max(1e-300)).collect();
    let r = keep.len();
    let mut w = vec![0.0f64; q * r];
    for (c, &j) in keep.iter().enumerate() {
        let sc = 1.0 / vals[j].sqrt();
        for i in 0..q {
            w[i * r + c] = vecs[i * q + j] * sc;
        }
    }
    (w, r)
}

fn deflate(v0: &[f64], x: &mut [f64], p: usize) {
    let d = gram(v0, 1, x, p);
    x.par_chunks_mut(p).zip(v0.par_iter()).with_min_len(MIN_ROWS).for_each(|(row, &v)| {
        for (a, &dd) in row.iter_mut().zip(&d) {
            *a -= dd * v;
        }
    });
}

fn normal(rng: &mut ChaCha8Rng) -> f64 {
    let (u1, u2): (f64, f64) = (1.0 - rng.random::<f64>(), rng.random::<f64>());
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Block LOBPCG for the largest eigenpairs of `D^-1/2 A D^-1/2` orthogonal to `D^1/2 1`.
fn lobpcg_layout(graph: &Csr, isd: &[f64], deg: &[f64], dim: usize, seed: u64) -> Result<Vec<f64>, InitError> {
    let n = graph.n;
    let p = dim + 4;
    let mut w = vec![0.0f64; graph.nnz()];
    for i in 0..n {
        for q in graph.indptr[i]..graph.indptr[i + 1] {
            w[q] = graph.data[q] as f64 * isd[i] * isd[graph.indices[q] as usize];
        }
    }
    let m = Norm { g: graph, w };
    let tn = deg.iter().sum::<f64>().sqrt();
    let v0: Vec<f64> = deg.iter().map(|d| d.sqrt() / tn).collect();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut x: Vec<f64> = (0..n * p).map(|_| normal(&mut rng)).collect();
    deflate(&v0, &mut x, p);
    // orthonormalise and Rayleigh-Ritz on the start block
    let (wt, r) = svqb_weights(&gram_sym(&x, &x, p), p);
    debug_assert_eq!(r, p);
    x = mul_small(&x, p, &wt, r);
    let mut mx = m.apply(&x, p);
    let (mut theta, mut xp) = ritz(&gram_sym(&x, &mx, p), p);
    x = mul_small(&x, p, &xp, p);
    mx = mul_small(&mx, p, &xp, p);
    xp.clear();
    let mut pdir: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut best = f64::INFINITY;
    for it in 0..MAX_ITER {
        if it > 0 && it % 25 == 0 {
            // refresh: re-orthonormalise X and recompute M X to stop recurrence drift
            deflate(&v0, &mut x, p);
            let (wt, r) = svqb_weights(&gram_sym(&x, &x, p), p);
            if r == p {
                x = mul_small(&x, p, &wt, r);
                mx = m.apply(&x, p);
                let (th, y) = ritz(&gram_sym(&x, &mx, p), p);
                theta = th;
                x = mul_small(&x, p, &y, p);
                mx = mul_small(&mx, p, &y, p);
            }
        }
        // residual R = M X - X theta
        let mut res = vec![0.0f64; n * p];
        res.par_chunks_mut(p).zip(x.par_chunks(p)).zip(mx.par_chunks(p)).with_min_len(MIN_ROWS).for_each(|((r, xr), mr)| {
            for c in 0..p {
                r[c] = mr[c] - xr[c] * theta[c];
            }
        });
        deflate(&v0, &mut res, p);
        let rg = gram_sym(&res, &res, p);
        let norms: Vec<f64> = (0..p).map(|c| rg[c * p + c].sqrt()).collect();
        let worst = norms[..dim].iter().cloned().fold(0.0, f64::max);
        best = best.min(worst);
        if worst <= TOL {
            best = worst;
            break;
        }
        // normalise residual columns
        res.par_chunks_mut(p).with_min_len(MIN_ROWS).for_each(|row| {
            for (a, &nr) in row.iter_mut().zip(&norms) {
                if nr > 1e-300 {
                    *a /= nr;
                }
            }
        });
        let mr = m.apply(&res, p);
        let (s, ms, nb) = match &pdir {
            None => (hcat(&[&x, &res], p), hcat(&[&mx, &mr], p), 2),
            Some((pd, mpd)) => (hcat(&[&x, &res, pd], p), hcat(&[&mx, &mr, mpd], p), 3),
        };
        let q = nb * p;
        let (wt, r) = svqb_weights(&gram_sym(&s, &s, q), q);
        let t = gram_sym(&s, &ms, q);
        // T' = W^T T W
        let tw = {
            let mut o = vec![0.0f64; q * r];
            for i in 0..q {
                for k in 0..q {
                    for c in 0..r {
                        o[i * r + c] += t[i * q + k] * wt[k * r + c];
                    }
                }
            }
            o
        };
        let mut tp = vec![0.0f64; r * r];
        for a in 0..r {
            for i in 0..q {
                for c in 0..r {
                    tp[a * r + c] += wt[i * r + a] * tw[i * r + c];
                }
            }
        }
        let (vals, vecs) = eigh(&tp, r);
        // top p eigenpairs, descending; C = W Y (q x p)
        let mut cmat = vec![0.0f64; q * p];
        for c in 0..p {
            let col = r - 1 - c;
            theta[c] = vals[col];
            for i in 0..q {
                cmat[i * p + c] = (0..r).map(|a| wt[i * r + a] * vecs[a * r + col]).sum();
            }
        }
        // P_new = (R, P) part of S C; X_new = P_new + X C_X (S has X in its first p columns)
        let mut cp = cmat.clone();
        cp[..p * p].iter_mut().for_each(|v| *v = 0.0);
        let cx = &cmat[..p * p];
        let rest = |b: &[f64], bx: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let pn = mul_small_cols(b, q, p, &cp);
            let mut xn = mul_small(bx, p, cx, p);
            xn.par_iter_mut().zip(pn.par_iter()).for_each(|(a, b)| *a += b);
            (pn, xn)
        };
        let (pn, xn) = rest(&s, &x);
        let (mpn, mxn) = rest(&ms, &mx);
        x = xn;
        mx = mxn;
        pdir = Some((pn, mpn));
    }
    if best > ACCEPT_TOL {
        return Err(InitError::NoConvergence { residual: best });
    }
    Ok((0..n).flat_map(|i| (0..dim).map(move |c| (i, c))).map(|(i, c)| x[i * p + c]).collect())
}

/// Rayleigh-Ritz on a symmetric `p x p` matrix: eigenvalues descending, eigenvectors as columns (row-major).
fn ritz(t: &[f64], p: usize) -> (Vec<f64>, Vec<f64>) {
    let (vals, vecs) = eigh(t, p);
    let theta = (0..p).map(|c| vals[p - 1 - c]).collect();
    let mut y = vec![0.0f64; p * p];
    for c in 0..p {
        for i in 0..p {
            y[i * p + c] = vecs[i * p + (p - 1 - c)];
        }
    }
    (theta, y)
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
