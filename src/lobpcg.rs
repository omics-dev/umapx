//! Block LOBPCG for the largest eigenpairs of `M = D^-1/2 A D^-1/2` orthogonal to its trivial eigenvector
//! `v0 = D^1/2 1 / |D^1/2 1|` (eigenvalue 1), used by the spectral initialisation.
//!
//! Each iteration is two sweeps over the rows, in fixed chunks of [`ROW_CHUNK`] rows whose partial sums are
//! added in chunk order (so results are the same for any number of threads):
//! 1. `gram_pass`: sparse product `M R` of the residual block, fused with the Gram matrices `S^T S` and
//!    `S^T M S` of `S = [X, P, R]` (small dense products per chunk);
//! 2. `update_pass`: the new Ritz block and search direction `[X, P] <- S [C, C_P]` (and the same for `M S`,
//!    so `M X` is never recomputed), then the new residual with its column norms.
//!
//! The recurrences for `M X` and `M P` drift slowly; every [`REFRESH`] iterations `X` is re-orthonormalised and
//! `M X` recomputed.

use crate::graph::Csr;
use crate::init::{eigh, normal, InitError};
use faer::linalg::matmul::matmul;
use faer::mat::{MatMut, MatRef};
use faer::{Accum, Par};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const ROW_CHUNK: usize = 1024;
/// Minimum rows per rayon task in the row-wise kernels (the work per row is tiny; more tasks only add overhead).
const MIN_ROWS: usize = 1024;
const TOL: f64 = 1e-6;
const ACCEPT_TOL: f64 = 1e-4;
const MAX_ITER: usize = 5000;
const REFRESH: usize = 25;

/// Normalised adjacency `D^-1/2 A D^-1/2` in CSR form (f64 values).
struct Norm<'a> {
    g: &'a Csr,
    w: Vec<f64>,
}

impl Norm<'_> {
    /// `out = (M x)[i]` for a row-major `n x p` block `x`.
    #[inline]
    fn row(&self, i: usize, x: &[f64], p: usize, out: &mut [f64]) {
        match p {
            5 => self.row_fixed::<5>(i, x, out),
            6 => self.row_fixed::<6>(i, x, out),
            7 => self.row_fixed::<7>(i, x, out),
            8 => self.row_fixed::<8>(i, x, out),
            _ => {
                out.iter_mut().for_each(|a| *a = 0.0);
                for q in self.g.indptr[i]..self.g.indptr[i + 1] {
                    let xj = &x[self.g.indices[q] as usize * p..][..p];
                    let w = self.w[q];
                    for (a, b) in out.iter_mut().zip(xj) {
                        *a += w * b;
                    }
                }
            }
        }
    }

    /// [`Self::row`] for a block width known at compile time (the common `dim` 1..=4).
    #[inline]
    fn row_fixed<const P: usize>(&self, i: usize, x: &[f64], out: &mut [f64]) {
        let mut acc = [0.0f64; P];
        for q in self.g.indptr[i]..self.g.indptr[i + 1] {
            let xj: &[f64; P] = x[self.g.indices[q] as usize * P..][..P].try_into().unwrap();
            let w = self.w[q];
            for c in 0..P {
                acc[c] += w * xj[c];
            }
        }
        out.copy_from_slice(&acc);
    }

    /// `y = M x` for a row-major `n x p` block.
    fn apply(&self, x: &[f64], p: usize) -> Vec<f64> {
        let mut y = vec![0.0f64; x.len()];
        y.par_chunks_mut(p).enumerate().with_min_len(MIN_ROWS).for_each(|(i, yi)| self.row(i, x, p, yi));
        y
    }
}

/// Sum of per-chunk partial results, in chunk order.
fn sum_parts(parts: Vec<Vec<f64>>, len: usize) -> Vec<f64> {
    let mut g = vec![0.0f64; len];
    for part in parts {
        for (a, b) in g.iter_mut().zip(part) {
            *a += b;
        }
    }
    g
}

/// `A^T B` for row-major `n x qa`, `n x qb`; fixed chunking and summation order.
fn gram(a: &[f64], qa: usize, b: &[f64], qb: usize) -> Vec<f64> {
    let parts: Vec<Vec<f64>> = a
        .par_chunks(ROW_CHUNK * qa)
        .zip(b.par_chunks(ROW_CHUNK * qb))
        .map(|(ca, cb)| {
            let mut g = vec![0.0f64; qa * qb];
            for (ra, rb) in ca.chunks_exact(qa).zip(cb.chunks_exact(qb)) {
                for (i, &x) in ra.iter().enumerate() {
                    for (gij, &y) in g[i * qb..(i + 1) * qb].iter_mut().zip(rb) {
                        *gij += x * y;
                    }
                }
            }
            g
        })
        .collect();
    sum_parts(parts, qa * qb)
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

/// `[x | 0]` for a row-major `n x p` block (the `[X | P]` layout with an empty direction block).
fn pack(x: &[f64], p: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len() * 2];
    out.par_chunks_mut(2 * p).zip(x.par_chunks(p)).with_min_len(MIN_ROWS).for_each(|(o, r)| o[..p].copy_from_slice(r));
    out
}

/// First `p` columns of a row-major `n x 2p` block.
fn unpack(xp: &[f64], p: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; xp.len() / 2];
    out.par_chunks_mut(p).zip(xp.par_chunks(2 * p)).with_min_len(MIN_ROWS).for_each(|(o, r)| o.copy_from_slice(&r[..p]));
    out
}

/// Chunk-local scratch: `S = [X, P, R]` and `M S`, `rows x 3p` row-major.
struct Scratch {
    s: Vec<f64>,
    ms: Vec<f64>,
}

impl Scratch {
    fn new(p: usize) -> Self {
        Scratch { s: vec![0.0; ROW_CHUNK * 3 * p], ms: vec![0.0; ROW_CHUNK * 3 * p] }
    }

    /// Row `k` of the chunk: `[X, P]` from `xp`/`mxp`, and the residual (with the `v0` component `d` removed,
    /// columns scaled by `sc`) from `r`/`mr`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn fill_row(&mut self, k: usize, p: usize, xp: &[f64], mxp: &[f64], r: &[f64], mr: &[f64], v: f64, d: &[f64], sc: &[f64]) {
        let q = 3 * p;
        self.s[k * q..k * q + 2 * p].copy_from_slice(xp);
        self.ms[k * q..k * q + 2 * p].copy_from_slice(mxp);
        for c in 0..p {
            self.s[k * q + 2 * p + c] = (r[c] - v * d[c]) * sc[c];
            self.ms[k * q + 2 * p + c] = (mr[c] - v * d[c]) * sc[c];
        }
    }
}

/// Residual `R = M X - X theta` of a Ritz block (first `p` columns of `xp`/`mxp`), with per-column `|R|^2` and
/// `v0^T R` (fixed-order sums).
fn residual_pass(p: usize, xp: &[f64], mxp: &[f64], theta: &[f64], res: &mut [f64], v0: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let parts: Vec<Vec<f64>> = res
        .par_chunks_mut(ROW_CHUNK * p)
        .zip(xp.par_chunks(ROW_CHUNK * 2 * p))
        .zip(mxp.par_chunks(ROW_CHUNK * 2 * p))
        .zip(v0.par_chunks(ROW_CHUNK))
        .map(|(((r, xc), mc), vc)| {
            let mut acc = vec![0.0f64; 2 * p];
            for (((rr, xr), mr), &v) in r.chunks_exact_mut(p).zip(xc.chunks_exact(2 * p)).zip(mc.chunks_exact(2 * p)).zip(vc) {
                for c in 0..p {
                    let e = mr[c] - xr[c] * theta[c];
                    rr[c] = e;
                    acc[c] += e * e;
                    acc[p + c] += v * e;
                }
            }
            acc
        })
        .collect();
    let s = sum_parts(parts, 2 * p);
    (s[..p].to_vec(), s[p..].to_vec())
}

/// Sweep 1: `MR = M R` (stored raw in `mres`) fused with `S^T S` and `S^T M S` (each `3p x 3p`, row-major,
/// concatenated) for `S = [X, P, R']`, where `R'` is the residual with its `v0` component `d` removed and its
/// columns scaled by `sc`.
#[allow(clippy::too_many_arguments)]
fn gram_pass(m: &Norm, p: usize, xp: &[f64], mxp: &[f64], res: &[f64], mres: &mut [f64], v0: &[f64], d: &[f64], sc: &[f64]) -> Vec<f64> {
    let q = 3 * p;
    let parts: Vec<Vec<f64>> = mres
        .par_chunks_mut(ROW_CHUNK * p)
        .zip(xp.par_chunks(ROW_CHUNK * 2 * p))
        .zip(mxp.par_chunks(ROW_CHUNK * 2 * p))
        .zip(v0.par_chunks(ROW_CHUNK))
        .enumerate()
        .map_init(
            || Scratch::new(p),
            |buf, (ci, (((mr, xc), mxc), vc))| {
                let rows = vc.len();
                for (k, mrow) in mr.chunks_exact_mut(p).enumerate() {
                    let i = ci * ROW_CHUNK + k;
                    m.row(i, res, p, mrow);
                }
                for (k, mrow) in mr.chunks_exact(p).enumerate() {
                    let i = ci * ROW_CHUNK + k;
                    buf.fill_row(k, p, &xc[k * 2 * p..][..2 * p], &mxc[k * 2 * p..][..2 * p], &res[i * p..][..p], mrow, vc[k], d, sc);
                }
                let s = MatRef::from_row_major_slice(&buf.s[..rows * q], rows, q);
                let ms = MatRef::from_row_major_slice(&buf.ms[..rows * q], rows, q);
                let mut out = vec![0.0f64; 2 * q * q];
                let (g, t) = out.split_at_mut(q * q);
                matmul(MatMut::from_row_major_slice_mut(g, q, q), Accum::Replace, s.transpose(), s, 1.0, Par::Seq);
                matmul(MatMut::from_row_major_slice_mut(t, q, q), Accum::Replace, s.transpose(), ms, 1.0, Par::Seq);
                out
            },
        )
        .collect();
    sum_parts(parts, 2 * q * q)
}

/// Sweep 2: `[X, P] <- S W` and `[MX, MP] <- (M S) W` for the `3p x 2p` coefficients `w = [C | C_P]`, then the new
/// residual `M X - X theta` with its per-column `|R|^2` and `v0^T R`.
#[allow(clippy::too_many_arguments)]
fn update_pass(
    p: usize,
    xp: &mut [f64],
    mxp: &mut [f64],
    res: &mut [f64],
    mres: &[f64],
    v0: &[f64],
    d: &[f64],
    sc: &[f64],
    w: &[f64],
    theta: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let q = 3 * p;
    let wm = MatRef::from_row_major_slice(w, q, 2 * p);
    let parts: Vec<Vec<f64>> = xp
        .par_chunks_mut(ROW_CHUNK * 2 * p)
        .zip(mxp.par_chunks_mut(ROW_CHUNK * 2 * p))
        .zip(res.par_chunks_mut(ROW_CHUNK * p))
        .zip(mres.par_chunks(ROW_CHUNK * p))
        .zip(v0.par_chunks(ROW_CHUNK))
        .map_init(
            || Scratch::new(p),
            |buf, ((((xc, mxc), rc), mrc), vc)| {
                let rows = vc.len();
                for k in 0..rows {
                    buf.fill_row(k, p, &xc[k * 2 * p..][..2 * p], &mxc[k * 2 * p..][..2 * p], &rc[k * p..][..p], &mrc[k * p..][..p], vc[k], d, sc);
                }
                let s = MatRef::from_row_major_slice(&buf.s[..rows * q], rows, q);
                let ms = MatRef::from_row_major_slice(&buf.ms[..rows * q], rows, q);
                matmul(MatMut::from_row_major_slice_mut(xc, rows, 2 * p), Accum::Replace, s, wm, 1.0, Par::Seq);
                matmul(MatMut::from_row_major_slice_mut(mxc, rows, 2 * p), Accum::Replace, ms, wm, 1.0, Par::Seq);
                let mut acc = vec![0.0f64; 2 * p];
                for k in 0..rows {
                    let v = vc[k];
                    for c in 0..p {
                        let e = mxc[k * 2 * p + c] - xc[k * 2 * p + c] * theta[c];
                        rc[k * p + c] = e;
                        acc[c] += e * e;
                        acc[p + c] += v * e;
                    }
                }
                acc
            },
        )
        .collect();
    let s = sum_parts(parts, 2 * p);
    (s[..p].to_vec(), s[p..].to_vec())
}

/// Eigenvectors for the `dim` largest eigenvalues of `M` orthogonal to `v0`, row-major `n x dim`.
pub(crate) fn layout(graph: &Csr, isd: &[f64], deg: &[f64], dim: usize, seed: u64) -> Result<Vec<f64>, InitError> {
    let n = graph.n;
    let p = dim + 4;
    let q = 3 * p;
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
    let (wt, r) = svqb_weights(&gram(&x, p, &x, p), p);
    debug_assert_eq!(r, p);
    x = mul_small(&x, p, &wt, r);
    let mut mx = m.apply(&x, p);
    let (mut theta, y) = ritz(&gram(&x, p, &mx, p), p);
    x = mul_small(&x, p, &y, p);
    mx = mul_small(&mx, p, &y, p);

    let t_start = std::time::Instant::now();
    let mut xp = pack(&x, p);
    let mut mxp = pack(&mx, p);
    drop((x, mx));
    let mut res = vec![0.0f64; n * p];
    let mut mres = vec![0.0f64; n * p];
    let (mut rr, mut dv) = residual_pass(p, &xp, &mxp, &theta, &mut res, &v0);
    let mut best = f64::INFINITY;
    let mut iters = 0;
    for it in 0..MAX_ITER {
        if it > 0 && it % REFRESH == 0 {
            // refresh: re-orthonormalise X and recompute M X to stop recurrence drift
            let mut x = unpack(&xp, p);
            deflate(&v0, &mut x, p);
            let (wt, r) = svqb_weights(&gram(&x, p, &x, p), p);
            if r == p {
                x = mul_small(&x, p, &wt, r);
                let mx = m.apply(&x, p);
                let (th, y) = ritz(&gram(&x, p, &mx, p), p);
                theta = th;
                let (x, mx) = (mul_small(&x, p, &y, p), mul_small(&mx, p, &y, p));
                xp.par_chunks_mut(2 * p).zip(mxp.par_chunks_mut(2 * p)).zip(x.par_chunks(p).zip(mx.par_chunks(p))).with_min_len(MIN_ROWS).for_each(
                    |((a, b), (c, d))| {
                        a[..p].copy_from_slice(c);
                        b[..p].copy_from_slice(d);
                    },
                );
            }
            (rr, dv) = residual_pass(p, &xp, &mxp, &theta, &mut res, &v0);
        }
        // norms of the residual with its v0 component removed
        let norms: Vec<f64> = (0..p).map(|c| (rr[c] - dv[c] * dv[c]).max(0.0).sqrt()).collect();
        let worst = norms[..dim].iter().cloned().fold(0.0, f64::max);
        best = best.min(worst);
        iters = it;
        if worst <= TOL {
            best = worst;
            break;
        }
        let scale: Vec<f64> = norms.iter().map(|&nr| if nr > 1e-300 { 1.0 / nr } else { 1.0 }).collect();
        // Gram matrices of S = [X, P, R scaled to unit columns]; the first iteration has P = 0, which SVQB drops
        let gt = gram_pass(&m, p, &xp, &mxp, &res, &mut mres, &v0, &dv, &scale);
        let (g, t) = gt.split_at(q * q);
        let (wt, r) = svqb_weights(g, q);
        if r < p {
            break;
        }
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
        // top p eigenpairs, descending; C = W Y (q x p); the coefficients of [X', P'] are [C | C with the X rows zeroed]
        let mut coef = vec![0.0f64; q * 2 * p];
        for c in 0..p {
            let col = r - 1 - c;
            theta[c] = vals[col];
            for i in 0..q {
                let v: f64 = (0..r).map(|a| wt[i * r + a] * vecs[a * r + col]).sum();
                coef[i * 2 * p + c] = v;
                coef[i * 2 * p + p + c] = if i < p { 0.0 } else { v };
            }
        }
        (rr, dv) = update_pass(p, &mut xp, &mut mxp, &mut res, &mres, &v0, &dv, &scale, &coef, &theta);
    }
    if std::env::var_os("UMAPX_INIT_TRACE").is_some() {
        eprintln!("umapx lobpcg: n={n} p={p} iterations={iters} residual={best:e} time={:.3} s", t_start.elapsed().as_secs_f64());
    }
    if best > ACCEPT_TOL {
        return Err(InitError::NoConvergence { residual: best });
    }
    Ok((0..n).flat_map(|i| (0..dim).map(move |c| (i, c))).map(|(i, c)| xp[i * 2 * p + c]).collect())
}
