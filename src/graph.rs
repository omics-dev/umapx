//! Fuzzy simplicial set (UMAP graph) from precomputed kNN arrays.
//!
//! Follows umap-learn 0.5.12 (`smooth_knn_dist`, `compute_membership_strengths`,
//! `fuzzy_simplicial_set`). Input: row-major `n x k` arrays where row `i` starts with `i`
//! itself at distance 0, then its neighbours in ascending distance. Output: symmetric CSR.
//! The structure of the bisection follows umap-rs (BSD-3, wilsonzlin/umap-rs) and umap-learn.

use rayon::prelude::*;

const SMOOTH_K_TOLERANCE: f64 = 1e-5;
const MIN_K_DIST_SCALE: f64 = 1e-3;
const N_ITER: usize = 64;

/// Parameters of the graph construction (defaults equal umap-learn's).
#[derive(Clone, Debug)]
pub struct GraphParams {
    pub local_connectivity: f32,
    pub bandwidth: f32,
    /// 1.0 = fuzzy union, 0.0 = fuzzy intersection.
    pub set_op_mix_ratio: f32,
    /// `true` (default): combine the directed memberships with the set operation. `false`: return the
    /// directed membership graph unchanged, like umap-learn's `apply_set_operations=False` (and umap-rs's
    /// `symmetrize=false`); `set_op_mix_ratio` is then unused. See docs/graph_options.md.
    pub symmetrize: bool,
}

impl Default for GraphParams {
    fn default() -> Self {
        Self { local_connectivity: 1.0, bandwidth: 1.0, set_op_mix_ratio: 1.0, symmetrize: true }
    }
}

/// Square sparse matrix in CSR form; column indices ascend within each row.
#[derive(Clone, Debug, PartialEq)]
pub struct Csr {
    pub n: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<u32>,
    pub data: Vec<f32>,
}

impl Csr {
    pub fn nnz(&self) -> usize {
        self.data.len()
    }
    pub fn row(&self, i: usize) -> (&[u32], &[f32]) {
        let r = self.indptr[i]..self.indptr[i + 1];
        (&self.indices[r.clone()], &self.data[r])
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum GraphError {
    /// Array length does not equal `n * k`.
    BadShape,
    /// `k < 2` (need self plus at least one neighbour).
    KTooSmall,
    /// A neighbour index is `>= n`.
    IndexOutOfRange,
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::BadShape => "knn arrays must both have n * k elements",
            Self::KTooSmall => "k must be at least 2",
            Self::IndexOutOfRange => "knn index out of range",
        };
        f.write_str(s)
    }
}
impl std::error::Error for GraphError {}

/// Per-row `(sigma, rho)` as in umap-learn's `smooth_knn_dist` with `target = log2(k) * bandwidth`.
pub fn smooth_knn_dist(dist: &[f32], k: usize, params: &GraphParams) -> (Vec<f32>, Vec<f32>) {
    let n = dist.len() / k;
    let target = (k as f64).log2() * params.bandwidth as f64;
    let mean_all = dist.iter().map(|&d| d as f64).sum::<f64>() / dist.len().max(1) as f64;
    let lc = params.local_connectivity;
    let mut out: Vec<(f32, f32)> = vec![(0.0, 0.0); n];
    out.par_iter_mut().enumerate().for_each(|(i, o)| {
        let row = &dist[i * k..(i + 1) * k];
        let mut rho = 0.0f32;
        let nz: Vec<f32> = row.iter().copied().filter(|&d| d > 0.0).collect();
        if nz.len() as f32 >= lc {
            let index = lc.floor() as usize;
            let interp = lc - index as f32;
            if index > 0 {
                rho = nz[index - 1];
                if interp as f64 > SMOOTH_K_TOLERANCE {
                    rho += interp * (nz[index] - nz[index - 1]);
                }
            } else {
                rho = interp * nz[0];
            }
        } else if !nz.is_empty() {
            rho = nz.iter().copied().fold(f32::MIN, f32::max);
        }
        let (mut lo, mut hi, mut mid) = (0.0f64, f32::MAX as f64, 1.0f64);
        for _ in 0..N_ITER {
            let mut psum = 0.0f64;
            for &dj in &row[1..] {
                let d = dj - rho;
                psum += if d > 0.0 { (-(d as f64 / mid)).exp() } else { 1.0 };
            }
            if (psum - target).abs() < SMOOTH_K_TOLERANCE {
                break;
            }
            if psum > target {
                hi = mid;
                mid = (lo + hi) / 2.0;
            } else {
                lo = mid;
                mid = if hi >= f32::MAX as f64 { mid * 2.0 } else { (lo + hi) / 2.0 };
            }
        }
        let floor_scale = if rho > 0.0 {
            MIN_K_DIST_SCALE * (row.iter().map(|&d| d as f64).sum::<f64>() / k as f64)
        } else {
            MIN_K_DIST_SCALE * mean_all
        };
        *o = (mid.max(floor_scale) as f32, rho);
    });
    out.into_iter().unzip()
}

/// Build the symmetric fuzzy graph. `knn_idx` / `knn_dist` are row-major `n x k`.
pub fn fuzzy_simplicial_set(
    knn_idx: &[u32],
    knn_dist: &[f32],
    n: usize,
    k: usize,
    params: &GraphParams,
) -> Result<Csr, GraphError> {
    if k < 2 {
        return Err(GraphError::KTooSmall);
    }
    if knn_idx.len() != n * k || knn_dist.len() != n * k {
        return Err(GraphError::BadShape);
    }
    if knn_idx.par_iter().any(|&j| j as usize >= n) {
        return Err(GraphError::IndexOutOfRange);
    }
    let (sigmas, rhos) = smooth_knn_dist(knn_dist, k, params);

    // Directed membership strengths, rows sorted by column, duplicates summed, zeros dropped.
    let rows: Vec<Vec<(u32, f32)>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (rho, sigma) = (rhos[i], sigmas[i]);
            let mut r: Vec<(u32, f32)> = (0..k)
                .filter(|&j| knn_idx[i * k + j] as usize != i)
                .map(|j| {
                    let d = knn_dist[i * k + j];
                    let w = if d - rho <= 0.0 || sigma == 0.0 { 1.0 } else { (-((d - rho) / sigma)).exp() };
                    (knn_idx[i * k + j], w)
                })
                .collect();
            r.sort_by_key(|e| e.0);
            let mut merged: Vec<(u32, f32)> = Vec::with_capacity(r.len());
            for (c, w) in r {
                match merged.last_mut() {
                    Some(l) if l.0 == c => l.1 += w,
                    _ => merged.push((c, w)),
                }
            }
            merged.retain(|e| e.1 != 0.0);
            merged
        })
        .collect();
    let a = to_csr(n, rows);
    Ok(if params.symmetrize { set_operations(&a, params.set_op_mix_ratio) } else { a })
}

/// `r * (A + A^T - A.*A^T) + (1 - r) * A.*A^T` for a directed membership matrix `A` (symmetric result).
pub fn set_operations(a: &Csr, r: f32) -> Csr {
    let (n, at) = (a.n, transpose(a));
    let out_rows: Vec<Vec<(u32, f32)>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let ((ac, av), (bc, bv)) = (a.row(i), at.row(i));
            let mut out = Vec::with_capacity(ac.len() + bc.len());
            let (mut p, mut q) = (0, 0);
            while p < ac.len() || q < bc.len() {
                let (c, x, y) = if q == bc.len() || (p < ac.len() && ac[p] < bc[q]) {
                    p += 1;
                    (ac[p - 1], av[p - 1], 0.0)
                } else if p == ac.len() || bc[q] < ac[p] {
                    q += 1;
                    (bc[q - 1], 0.0, bv[q - 1])
                } else {
                    p += 1;
                    q += 1;
                    (ac[p - 1], av[p - 1], bv[q - 1])
                };
                let prod = x * y;
                let w = r * (x + y - prod) + (1.0 - r) * prod;
                if w != 0.0 {
                    out.push((c, w));
                }
            }
            out
        })
        .collect();
    to_csr(n, out_rows)
}

fn to_csr(n: usize, rows: Vec<Vec<(u32, f32)>>) -> Csr {
    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0);
    for r in &rows {
        indptr.push(indptr.last().unwrap() + r.len());
    }
    let nnz = indptr[n];
    let (mut indices, mut data) = (Vec::with_capacity(nnz), Vec::with_capacity(nnz));
    for (c, w) in rows.into_iter().flatten() {
        indices.push(c);
        data.push(w);
    }
    Csr { n, indptr, indices, data }
}

/// Transpose by counting sort; rows of the result stay sorted because source rows are visited in order.
fn transpose(a: &Csr) -> Csr {
    let mut indptr = vec![0usize; a.n + 1];
    for &c in &a.indices {
        indptr[c as usize + 1] += 1;
    }
    for i in 0..a.n {
        indptr[i + 1] += indptr[i];
    }
    let mut next = indptr.clone();
    let mut indices = vec![0u32; a.nnz()];
    let mut data = vec![0f32; a.nnz()];
    for i in 0..a.n {
        let (cols, vals) = a.row(i);
        for (&c, &v) in cols.iter().zip(vals) {
            let pos = next[c as usize];
            next[c as usize] += 1;
            indices[pos] = i as u32;
            data[pos] = v;
        }
    }
    Csr { n: a.n, indptr, indices, data }
}
