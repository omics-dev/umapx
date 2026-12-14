//! Meta positions of the connected components of a graph with more than `2 * dim` components.
//!
//! umap-learn places such components from the centroids of their data (`component_layout`); this crate only
//! sees the kNN graph. Two placements:
//! * [`grid_meta`] (no data): components sorted by size (largest first, ties by label) take the cells of a
//!   regular grid in `[-1, 1]^dim`, nearest to the centre first. Deterministic; the order carries no
//!   information about which components are related.
//! * [`centroid_meta`] (caller supplies one centroid per component): like umap-learn, a spectral embedding of
//!   the centroid affinity matrix. Differs from umap-learn in that distances are divided by their mean before
//!   `exp(-d^2)`, so that centroids far apart on the scale of the data do not underflow to a disconnected
//!   affinity matrix.

use crate::init::{eigh, InitError, DENSE_MAX};

/// Largest number of grid cells enumerated (above it the first `nc` cells in row-major order are used).
const MAX_CELLS: usize = 1 << 20;

/// Row-major `nc x dim` positions on a grid in `[-1, 1]^dim`; `sizes[c]` is the vertex count of component `c`.
pub(crate) fn grid_meta(sizes: &[usize], dim: usize) -> Vec<f64> {
    let nc = sizes.len();
    let mut g = 2usize;
    while (g as f64).powi(dim as i32) < nc as f64 {
        g += 1;
    }
    let cells = (g as f64).powi(dim as i32).min(MAX_CELLS as f64) as usize;
    let coord = |cell: usize, d: usize| -> f64 {
        let j = (cell / g.pow(d as u32)) % g;
        -1.0 + 2.0 * j as f64 / (g - 1) as f64
    };
    let mut order: Vec<(f64, usize)> = (0..cells.max(nc))
        .map(|c| ((0..dim).map(|d| coord(c, d).powi(2)).sum::<f64>(), c))
        .collect();
    if cells == MAX_CELLS {
        order.truncate(nc);
    } else {
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    }
    let mut comps: Vec<usize> = (0..nc).collect();
    comps.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]).then(a.cmp(&b)));
    let mut meta = vec![0.0f64; nc * dim];
    for (rank, &c) in comps.iter().enumerate() {
        for d in 0..dim {
            meta[c * dim + d] = coord(order[rank].1, d);
        }
    }
    meta
}

/// Row-major `nc x dim` positions from per-component centroids (`centroids` is row-major `nc x data_dim`).
/// Falls back to [`grid_meta`] when `nc` is above [`DENSE_MAX`] or the affinity matrix is degenerate.
pub(crate) fn centroid_meta(centroids: &[f32], sizes: &[usize], dim: usize) -> Result<Vec<f64>, InitError> {
    let nc = sizes.len();
    if centroids.is_empty() || !centroids.len().is_multiple_of(nc) {
        return Err(InitError::BadCentroids(format!(
            "component_centroids has {} values, not a multiple of the {nc} connected components",
            centroids.len()
        )));
    }
    if centroids.iter().any(|x| !x.is_finite()) {
        return Err(InitError::BadCentroids("component_centroids contains NaN or inf".into()));
    }
    if nc > DENSE_MAX {
        return Ok(grid_meta(sizes, dim));
    }
    let w = centroids.len() / nc;
    let mut d2 = vec![0.0f64; nc * nc];
    let mut total = 0.0;
    for a in 0..nc {
        for b in 0..a {
            let s: f64 = (0..w).map(|j| (centroids[a * w + j] as f64 - centroids[b * w + j] as f64).powi(2)).sum();
            d2[a * nc + b] = s;
            d2[b * nc + a] = s;
            total += s.sqrt();
        }
    }
    let scale = total / (nc * (nc - 1) / 2) as f64;
    if scale <= 0.0 || !scale.is_finite() {
        return Ok(grid_meta(sizes, dim));
    }
    let mut aff = vec![0.0f64; nc * nc];
    for i in 0..nc * nc {
        aff[i] = (-d2[i] / (scale * scale)).exp();
    }
    for i in 0..nc {
        aff[i * nc + i] = 0.0;
    }
    let deg: Vec<f64> = (0..nc).map(|i| aff[i * nc..(i + 1) * nc].iter().sum()).collect();
    if deg.iter().any(|&d| d.is_nan() || d <= 1e-12) {
        return Ok(grid_meta(sizes, dim));
    }
    let mut l = vec![0.0f64; nc * nc];
    for i in 0..nc {
        for j in 0..nc {
            l[i * nc + j] = f64::from(i == j) - aff[i * nc + j] / (deg[i] * deg[j]).sqrt();
        }
    }
    let (_, vecs) = eigh(&l, nc);
    let mut meta: Vec<f64> = (0..nc).flat_map(|i| (1..=dim).map(move |c| (i, c))).map(|(i, c)| vecs[i * nc + c] / deg[i].sqrt()).collect();
    let max = meta.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
    if max.is_nan() || max <= 0.0 || !max.is_finite() {
        return Ok(grid_meta(sizes, dim));
    }
    for x in meta.iter_mut() {
        *x /= max;
    }
    Ok(meta)
}
