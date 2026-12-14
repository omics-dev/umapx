//! Input checks for [`crate::fit`]: [`validate_knn`] for the kNN arrays, plus helpers for vertices the graph
//! leaves isolated. See `docs/degenerate.md` for the policy.

use crate::graph::Csr;
use rayon::prelude::*;

/// How many offending rows an error lists.
const LISTED: usize = 10;

/// Offending rows of one kind: how many, and the first few (ascending).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rows {
    pub count: usize,
    pub first: Vec<usize>,
}

impl Rows {
    fn from_flags(flags: &[bool]) -> Option<Rows> {
        let count = flags.iter().filter(|&&f| f).count();
        if count == 0 {
            return None;
        }
        Some(Rows { count, first: flags.iter().enumerate().filter(|(_, &f)| f).map(|(i, _)| i).take(LISTED).collect() })
    }
}

impl std::fmt::Display for Rows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list: Vec<String> = self.first.iter().map(|r| r.to_string()).collect();
        write!(f, "{} row(s): {}", self.count, list.join(", "))?;
        if self.count > self.first.len() {
            write!(f, ", ...")?;
        }
        Ok(())
    }
}

/// Why a kNN input was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KnnError {
    /// `n == 0` or `k == 0`.
    Empty,
    /// An array does not have `n * k` elements.
    BadShape { n: usize, k: usize, idx_len: usize, dist_len: usize },
    /// `k < 2` with `n > 1` (self plus at least one neighbour).
    KTooSmall { k: usize },
    /// `k > n`: a row cannot hold `k` distinct neighbours.
    KTooLarge { k: usize, n: usize },
    /// An index is `>= n`; `sentinel` when one of them is `u32::MAX` (missing-neighbour marker).
    IndexOutOfRange { rows: Rows, sentinel: bool },
    /// NaN or infinite distance.
    NonFinite(Rows),
    /// Negative distance.
    Negative(Rows),
    /// Column 0 is not the row itself (and not a zero-distance duplicate of it).
    NotSelfFirst(Rows),
    /// Distances decrease along the row.
    NotAscending(Rows),
}

impl std::fmt::Display for KnnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "empty knn input (n or k is 0)"),
            Self::BadShape { n, k, idx_len, dist_len } => {
                write!(f, "knn arrays must both have n * k = {n} * {k} = {} elements, got {idx_len} (indices) and {dist_len} (distances)", n * k)
            }
            Self::KTooSmall { k } => write!(f, "k = {k} is too small: need self plus at least one neighbour (k >= 2)"),
            Self::KTooLarge { k, n } => write!(f, "k = {k} is larger than the number of cells n = {n}"),
            Self::IndexOutOfRange { rows, sentinel } => {
                write!(f, "knn index out of range in {rows}")?;
                if *sentinel {
                    write!(f, " (u32::MAX is a missing-neighbour sentinel: drop or replace those entries)")?;
                }
                Ok(())
            }
            Self::NonFinite(r) => write!(f, "knn distances contain NaN or inf in {r}"),
            Self::Negative(r) => write!(f, "knn distances are negative in {r}"),
            Self::NotSelfFirst(r) => write!(f, "knn row does not start with the cell itself in {r}"),
            Self::NotAscending(r) => write!(f, "knn distances are not ascending along the row in {r}"),
        }
    }
}
impl std::error::Error for KnnError {}

/// Checks kNN arrays (row-major `n x k`) for [`crate::fit`]: shape, `k` in `2..=n` (`n == 1` allows `k == 1`), indices
/// `< n`, finite and non-negative distances, ascending distances, column 0 = the row itself. A row whose column 0 is
/// another cell at distance 0 is accepted (exact duplicates: kNN libraries may return the twin first, umap-learn
/// treats that like the self-first order). Reports the first failing check in that order, with the offending rows.
pub fn validate_knn(knn_idx: &[u32], knn_dist: &[f32], n: usize, k: usize) -> Result<(), KnnError> {
    if n == 0 || k == 0 {
        return Err(KnnError::Empty);
    }
    if n.checked_mul(k) != Some(knn_idx.len()) || knn_idx.len() != knn_dist.len() {
        return Err(KnnError::BadShape { n, k, idx_len: knn_idx.len(), dist_len: knn_dist.len() });
    }
    if k < 2 && n > 1 {
        return Err(KnnError::KTooSmall { k });
    }
    if k > n {
        return Err(KnnError::KTooLarge { k, n });
    }
    // per row: bit 0 index out of range, 1 sentinel, 2 non-finite, 3 negative, 4 not self first, 5 not ascending
    let flags: Vec<u8> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (ix, d) = (&knn_idx[i * k..(i + 1) * k], &knn_dist[i * k..(i + 1) * k]);
            let mut f = 0u8;
            if ix.iter().any(|&j| j as usize >= n) {
                f |= 1;
            }
            if ix.contains(&u32::MAX) {
                f |= 2;
            }
            if d.iter().any(|x| !x.is_finite()) {
                f |= 4;
            }
            if d.iter().any(|&x| x < 0.0) {
                f |= 8;
            }
            if ix[0] as usize != i && d[0] != 0.0 {
                f |= 16;
            }
            if d.windows(2).any(|w| w[1] < w[0]) {
                f |= 32;
            }
            f
        })
        .collect();
    let rows = |bit: u8| Rows::from_flags(&flags.iter().map(|&f| f & bit != 0).collect::<Vec<_>>());
    if let Some(r) = rows(1) {
        return Err(KnnError::IndexOutOfRange { rows: r, sentinel: flags.iter().any(|&f| f & 2 != 0) });
    }
    if let Some(r) = rows(4) {
        return Err(KnnError::NonFinite(r));
    }
    if let Some(r) = rows(8) {
        return Err(KnnError::Negative(r));
    }
    if let Some(r) = rows(16) {
        return Err(KnnError::NotSelfFirst(r));
    }
    if let Some(r) = rows(32) {
        return Err(KnnError::NotAscending(r));
    }
    Ok(())
}

/// Vertices with no edge in the graph (ascending). umap-learn gives these a NaN embedding row.
pub fn isolated_vertices(graph: &Csr) -> Vec<usize> {
    (0..graph.n).filter(|&i| graph.indptr[i] == graph.indptr[i + 1]).collect()
}

/// The graph restricted to the vertices that are not isolated, renumbered in order. `isolated` is the ascending list
/// from [`isolated_vertices`]; the vertices left have all their neighbours left too (an edge is symmetric).
pub fn drop_isolated(graph: &Csr, isolated: &[usize]) -> Csr {
    let mut new_id = vec![u32::MAX; graph.n];
    let mut next = 0u32;
    let mut skip = isolated.iter().peekable();
    for (v, id) in new_id.iter_mut().enumerate() {
        if skip.peek() == Some(&&v) {
            skip.next();
        } else {
            *id = next;
            next += 1;
        }
    }
    let m = next as usize;
    let (mut indptr, mut indices, mut data) = (Vec::with_capacity(m + 1), Vec::new(), Vec::new());
    indptr.push(0usize);
    for v in 0..graph.n {
        if new_id[v] == u32::MAX {
            continue;
        }
        let (cols, ws) = graph.row(v);
        indices.extend(cols.iter().map(|&c| new_id[c as usize]));
        data.extend_from_slice(ws);
        indptr.push(indices.len());
    }
    Csr { n: m, indptr, indices, data }
}

/// Rows of a row-major `n x dim` array that contain NaN or inf.
pub fn nonfinite_rows(v: &[f32], dim: usize) -> Option<Rows> {
    let flags: Vec<bool> = v.chunks(dim).map(|r| r.iter().any(|x| !x.is_finite())).collect();
    Rows::from_flags(&flags)
}
