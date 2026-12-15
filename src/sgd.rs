//! UMAP layout optimiser (stochastic gradient descent on the fuzzy-set cross entropy).
//!
//! Semantics follow umap-learn 0.5.12 `umap.layouts.optimize_layout_euclidean` (`move_other=True`):
//!
//! * edges with weight `< max / n_epochs` are dropped (when `n_epochs <= 10` the threshold uses
//!   [`default_n_epochs`] instead, like umap-learn); `epochs_per_sample = max / w`;
//! * an edge is active in epoch `n` when `epoch_of_next_sample <= n` (so the heaviest edge first fires in
//!   epoch 1); learning rate of epoch 0 is `lr`, of epoch `n >= 1` it is `lr * (1 - (n-1)/n_epochs)`
//!   (umap-learn updates `alpha` after the epoch, hence the shift by one);
//! * attraction `gc = -2ab d^(2(b-1)) / (a d^(2b) + 1)`, each gradient component clipped to `[-4, 4]`,
//!   head and tail are both moved, in place on the one array;
//! * `n_neg = int((n - epoch_of_next_negative_sample) / epochs_per_negative_sample)` negative samples,
//!   `gc = 2 gamma b / ((0.001 + d^2)(a d^(2b) + 1))`, the head alone moves; coincident points do not move.
//!
//! Two execution modes:
//!
//! * [`Mode::Parallel`]: Hogwild over edges with rayon. Embedding coordinates are shared as relaxed atomics
//!   (no data race, no `&mut` aliasing; on x86 these are plain loads and stores). Not reproducible.
//!   With one thread it visits the edges in umap-learn's serial order.
//! * [`Mode::Deterministic`]: bit-identical for a given seed whatever the rayon thread count. Randomness is
//!   counter based (a function of `(seed, epoch, edge, k)`, no state), and an epoch is executed in
//!   `rounds` conflict-free-by-construction steps: each round computes every active edge's displacement
//!   from the positions at the start of the round (in parallel, each edge writes only its own slot),
//!   then a second parallel pass sums, per vertex, the displacements of its incident edges in ascending
//!   edge order and applies them. Rounds run in sequence, so the update is Jacobi (synchronous) inside a
//!   round and Gauss-Seidel between rounds. A head walks through its neighbour list one edge per round,
//!   like umap-learn's row-major edge order, so that only tails (and the rare head with more edges than
//!   its phase has rounds) collect several displacements in one round. The rounds are split in two
//!   phases, the first half for the edges whose tail has the larger id (`head < tail`), the second half for
//!   the others: the two directions of a symmetric pair `(i, j)`, `(j, i)` are therefore never in the same
//!   round. Without the split (round `t % rounds` for the `t`-th edge of a head) mutual neighbours, whose
//!   ranks in each other's lists are similar, were stepped twice from the same positions: on 500k synthetic
//!   cells that cost 0.006 kNN preservation against the parallel mode (docs/scaling.md). This matters: assigning edges to rounds by a hash of the pair
//!   (the earlier scheme) loses 0.003 kNN preservation on bmmc at 4 rounds and does not reach serial quality
//!   even at 256 rounds, because the head's feedback between its consecutive edges is lost.
//!   The differences from umap-learn's serial order are: positions inside a round are not refreshed
//!   between edges, and negative samples are drawn from a counter-based generator.

use crate::graph::Csr;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Largest supported embedding dimension.
pub const MAX_DIM: usize = 16;

/// Execution strategy, see the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Parallel,
    Deterministic,
}

#[derive(Clone, Debug)]
pub struct SgdParams {
    pub n_epochs: usize,
    pub learning_rate: f32,
    pub negative_sample_rate: usize,
    /// `gamma` in umap-learn.
    pub repulsion_strength: f32,
    pub seed: u64,
    pub mode: Mode,
    /// Deterministic mode only: rounds per epoch (at least 1; 1 is plain Jacobi). 20 by default (see the module docs for the
    /// two phases): more rounds follow umap-learn's serial order more closely and cost time (bmmc, 20k cells: 8 rounds 1.6 s,
    /// 16 rounds 2.3 s).
    pub rounds: usize,
}

impl Default for SgdParams {
    fn default() -> Self {
        Self {
            n_epochs: 500,
            learning_rate: 1.0,
            negative_sample_rate: 5,
            repulsion_strength: 1.0,
            seed: 0,
            mode: Mode::Parallel,
            rounds: 20,
        }
    }
}

/// umap-learn's default: 500 epochs up to 10 000 vertices, 200 above.
pub fn default_n_epochs(n: usize) -> usize {
    if n <= 10_000 {
        500
    } else {
        200
    }
}

// ---------------------------------------------------------------- kernels

#[inline(always)]
fn clip(x: f32) -> f32 {
    x.clamp(-4.0, 4.0)
}

/// `gc` of the attractive force for squared distance `d2` (0 for coincident points).
#[inline(always)]
pub fn attraction_coeff(d2: f32, a: f32, b: f32) -> f32 {
    if d2 > 0.0 {
        let pb = d2.powf(b);
        -2.0 * a * b * (pb / d2) / (a * pb + 1.0)
    } else {
        0.0
    }
}

/// `gc` of the repulsive force for squared distance `d2` (0 for coincident points).
#[inline(always)]
pub fn repulsion_coeff(d2: f32, a: f32, b: f32, gamma: f32) -> f32 {
    if d2 > 0.0 {
        2.0 * gamma * b / ((0.001 + d2) * (a * d2.powf(b) + 1.0))
    } else {
        0.0
    }
}

#[inline(always)]
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// Counter-based stream key for `(seed, epoch, edge)`.
#[inline(always)]
fn stream(seed: u64, epoch: u64, edge: u64) -> u64 {
    mix(mix(seed ^ GOLDEN.wrapping_mul(epoch + 1)) ^ GOLDEN.wrapping_mul(edge.wrapping_mul(2) + 1))
}

/// The `p`-th random vertex of a stream (multiply-shift bounded draw, no modulo bias worth caring about).
#[inline(always)]
fn draw(key: u64, p: u64, n: usize) -> usize {
    let r = mix(key.wrapping_add(GOLDEN.wrapping_mul(p + 1))) >> 32;
    ((r * n as u64) >> 32) as usize
}

// ---------------------------------------------------------------- edges

struct Edge {
    id: u32,
    head: u32,
    tail: u32,
    eps: f64,
    eps_neg: f64,
    next: f64,
    next_neg: f64,
    active: bool,
}

impl Edge {
    /// Advance the schedule; `Some(n_neg)` when the edge fires in `epoch`.
    #[inline(always)]
    fn plan(&mut self, epoch: usize, nsr: usize) -> Option<usize> {
        self.active = false;
        if self.next > epoch as f64 {
            return None;
        }
        self.active = true;
        self.next += self.eps;
        let n_neg = if nsr == 0 { 0 } else { ((epoch as f64 - self.next_neg) / self.eps_neg) as usize };
        self.next_neg += n_neg as f64 * self.eps_neg;
        Some(n_neg)
    }
}

fn build_edges(graph: &Csr, n: usize, n_epochs: usize, nsr: usize) -> Vec<Edge> {
    let max_w = graph.data.iter().copied().fold(0.0f32, f32::max);
    let denom = if n_epochs > 10 { n_epochs } else { default_n_epochs(n) } as f32;
    let thresh = max_w / denom;
    let mut edges = Vec::new();
    for i in 0..graph.n {
        let (cols, ws) = graph.row(i);
        for (&j, &w) in cols.iter().zip(ws) {
            if w <= 0.0 || w < thresh {
                continue;
            }
            let eps = max_w as f64 / w as f64;
            let eps_neg = eps / nsr.max(1) as f64;
            edges.push(Edge {
                id: edges.len() as u32,
                head: i as u32,
                tail: j,
                eps,
                eps_neg,
                next: eps,
                next_neg: eps_neg,
                active: false,
            });
        }
    }
    edges
}

#[inline(always)]
fn alpha_of(lr: f32, epoch: usize, n_epochs: usize) -> f32 {
    if epoch == 0 {
        lr
    } else {
        lr * (1.0 - (epoch - 1) as f32 / n_epochs as f32)
    }
}

/// One edge firing. `load(v, out)` reads vertex `v` into `out`; the closure results are the head
/// displacement (attraction plus negatives) and the attraction step (the tail moves by its negative).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn edge_step(
    e: &Edge,
    n_neg: usize,
    epoch: usize,
    dim: usize,
    n: usize,
    (a, b, gamma, alpha, seed): (f32, f32, f32, f32, u64),
    load: impl Fn(usize, &mut [f32; MAX_DIM]),
    dh: &mut [f32],
    da: &mut [f32],
) {
    let (j, k) = (e.head as usize, e.tail as usize);
    let (mut cur, mut oth) = ([0f32; MAX_DIM], [0f32; MAX_DIM]);
    load(j, &mut cur);
    load(k, &mut oth);
    let start = cur;
    let mut d2 = 0.0;
    for d in 0..dim {
        let t = cur[d] - oth[d];
        d2 += t * t;
    }
    let gc = attraction_coeff(d2, a, b);
    for d in 0..dim {
        let g = clip(gc * (cur[d] - oth[d])) * alpha;
        da[d] = g;
        cur[d] += g;
    }
    if n_neg > 0 {
        let key = stream(seed, epoch as u64, e.id as u64);
        for p in 0..n_neg {
            let r = draw(key, p as u64, n);
            if r == j {
                continue;
            }
            load(r, &mut oth);
            let mut d2 = 0.0;
            for d in 0..dim {
                let t = cur[d] - oth[d];
                d2 += t * t;
            }
            let gc = repulsion_coeff(d2, a, b, gamma);
            if gc > 0.0 {
                for d in 0..dim {
                    cur[d] += clip(gc * (cur[d] - oth[d])) * alpha;
                }
            }
        }
    }
    for d in 0..dim {
        dh[d] = cur[d] - start[d];
    }
}

// ---------------------------------------------------------------- entry point

/// Vertex ids, edge ids and the per-round edge positions are `u32` (they would wrap silently): true when `n`
/// vertices and at most `nnz` edges still fit (`u32::MAX` itself is the "no head yet" sentinel).
pub fn index_limits_ok(n: usize, nnz: usize) -> bool {
    n < u32::MAX as usize && nnz < u32::MAX as usize
}

/// Optimise `emb` (`n x dim`, row-major) in place. `graph` is the fuzzy graph (`graph.n == n`), normally
/// symmetric; a directed graph also works: every stored entry `(i, j)` is one edge (head `i`, tail `j`), used
/// once, and both ends move, exactly as in umap-learn.
///
/// Panics when `emb.len() != n * dim`, `graph.n != n` or `dim` is 0 or above [`MAX_DIM`].
pub fn optimize_layout(emb: &mut [f32], n: usize, dim: usize, graph: &Csr, a: f32, b: f32, params: &SgdParams) {
    assert!((1..=MAX_DIM).contains(&dim), "dim must be in 1..={MAX_DIM}");
    assert_eq!(emb.len(), n * dim, "emb must hold n * dim values");
    assert_eq!(graph.n, n, "graph size differs from n");
    if params.n_epochs == 0 || n == 0 {
        return;
    }
    assert!(index_limits_ok(n, graph.nnz()), "{n} vertices / {} graph entries exceed the u32 vertex and edge ids", graph.nnz());
    let edges = build_edges(graph, n, params.n_epochs, params.negative_sample_rate);
    match params.mode {
        Mode::Parallel => hogwild(emb, n, dim, edges, a, b, params),
        Mode::Deterministic => deterministic(emb, n, dim, edges, a, b, params),
    }
}

// ---------------------------------------------------------------- Hogwild

fn hogwild(emb: &mut [f32], n: usize, dim: usize, mut edges: Vec<Edge>, a: f32, b: f32, p: &SgdParams) {
    // SAFETY: `f32` and `AtomicU32` have the same size and alignment and every bit pattern is valid for
    // both. `emb` is exclusively borrowed for this whole function, so after the cast the atomics are the
    // only way the memory is accessed while `shared` lives; concurrent access is then data-race free
    // (relaxed atomics), only lost updates are possible, which is what Hogwild tolerates.
    let shared: &[AtomicU32] = unsafe { std::slice::from_raw_parts(emb.as_mut_ptr() as *const AtomicU32, emb.len()) };
    let load = |v: usize, out: &mut [f32; MAX_DIM]| {
        for d in 0..dim {
            out[d] = f32::from_bits(shared[v * dim + d].load(Relaxed));
        }
    };
    let chunk = (edges.len() / (rayon::current_num_threads() * 8)).clamp(64, 4096);
    for epoch in 0..p.n_epochs {
        let alpha = alpha_of(p.learning_rate, epoch, p.n_epochs);
        let cfg = (a, b, p.repulsion_strength, alpha, p.seed);
        edges.par_chunks_mut(chunk).for_each(|part| {
            let (mut dh, mut da) = ([0f32; MAX_DIM], [0f32; MAX_DIM]);
            for e in part {
                let Some(n_neg) = e.plan(epoch, p.negative_sample_rate) else { continue };
                edge_step(e, n_neg, epoch, dim, n, cfg, load, &mut dh, &mut da);
                let (j, k) = (e.head as usize, e.tail as usize);
                // head: attraction + negatives; the head is re-read so that a concurrent writer's
                // update is not lost needlessly (the displacement is what we add)
                for d in 0..dim {
                    let h = &shared[j * dim + d];
                    h.store((f32::from_bits(h.load(Relaxed)) + dh[d]).to_bits(), Relaxed);
                    let t = &shared[k * dim + d];
                    t.store((f32::from_bits(t.load(Relaxed)) - da[d]).to_bits(), Relaxed);
                }
            }
        });
    }
}

// ---------------------------------------------------------------- deterministic

struct Round {
    edges: Vec<Edge>,
    /// Per-vertex incident edge lists (positions in `edges`, ascending).
    head_ptr: Vec<usize>,
    head_idx: Vec<u32>,
    tail_ptr: Vec<usize>,
    tail_idx: Vec<u32>,
    dh: Vec<f32>,
    da: Vec<f32>,
}

fn incidence(n: usize, key: impl Fn(usize) -> usize, m: usize) -> (Vec<usize>, Vec<u32>) {
    let mut ptr = vec![0usize; n + 1];
    for e in 0..m {
        ptr[key(e) + 1] += 1;
    }
    for v in 0..n {
        ptr[v + 1] += ptr[v];
    }
    let mut fill = ptr.clone();
    let mut idx = vec![0u32; m];
    for e in 0..m {
        let v = key(e);
        idx[fill[v]] = e as u32;
        fill[v] += 1;
    }
    (ptr, idx)
}

fn deterministic(emb: &mut [f32], n: usize, dim: usize, edges: Vec<Edge>, a: f32, b: f32, p: &SgdParams) {
    let rounds = p.rounds.max(1);
    let mut parts: Vec<Vec<Edge>> = (0..rounds).map(|_| Vec::new()).collect();
    // Edges come in row-major order (build_edges). Rounds are split in two phases: the "forward" edges of a head
    // (tail > head) walk through the first `fwd` rounds, its "backward" edges (tail < head) through the other
    // `rounds - fwd`, each in list order (t-th of its kind goes to round t % phase length). In a symmetric graph
    // the two directions of a pair are then never in one round, see the module docs.
    let fwd = (rounds / 2).max(1);
    let bwd = (rounds - fwd).max(1);
    let (mut last_head, mut tf, mut tb) = (u32::MAX, 0usize, 0usize);
    for e in edges {
        if e.head != last_head {
            last_head = e.head;
            (tf, tb) = (0, 0);
        }
        if e.head < e.tail {
            parts[tf % fwd].push(e);
            tf += 1;
        } else {
            parts[(fwd + tb % bwd) % rounds].push(e);
            tb += 1;
        }
    }
    let mut rs: Vec<Round> = parts
        .into_iter()
        .map(|edges| {
            let m = edges.len();
            let (head_ptr, head_idx) = incidence(n, |e| edges[e].head as usize, m);
            let (tail_ptr, tail_idx) = incidence(n, |e| edges[e].tail as usize, m);
            Round { edges, head_ptr, head_idx, tail_ptr, tail_idx, dh: vec![0.0; m * dim], da: vec![0.0; m * dim] }
        })
        .collect();
    for epoch in 0..p.n_epochs {
        let alpha = alpha_of(p.learning_rate, epoch, p.n_epochs);
        let cfg = (a, b, p.repulsion_strength, alpha, p.seed);
        for r in rs.iter_mut() {
            let Round { edges, head_ptr, head_idx, tail_ptr, tail_idx, dh, da } = r;
            {
                let snap: &[f32] = emb;
                let load = |v: usize, out: &mut [f32; MAX_DIM]| out[..dim].copy_from_slice(&snap[v * dim..(v + 1) * dim]);
                // each edge owns its slots: no sharing, no unsafe
                edges.par_iter_mut().zip(dh.par_chunks_mut(dim)).zip(da.par_chunks_mut(dim)).for_each(|((e, dh), da)| {
                    if let Some(n_neg) = e.plan(epoch, p.negative_sample_rate) {
                        edge_step(e, n_neg, epoch, dim, n, cfg, load, dh, da);
                    }
                });
            }
            let (edges, dh, da) = (&*edges, &*dh, &*da);
            emb.par_chunks_mut(dim).enumerate().for_each(|(v, row)| {
                let mut acc = [0f32; MAX_DIM];
                for &e in &head_idx[head_ptr[v]..head_ptr[v + 1]] {
                    if edges[e as usize].active {
                        for d in 0..dim {
                            acc[d] += dh[e as usize * dim + d];
                        }
                    }
                }
                for &e in &tail_idx[tail_ptr[v]..tail_ptr[v + 1]] {
                    if edges[e as usize].active {
                        for d in 0..dim {
                            acc[d] -= da[e as usize * dim + d];
                        }
                    }
                }
                for d in 0..dim {
                    row[d] += acc[d];
                }
            });
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pair_graph() -> Csr {
        Csr { n: 2, indptr: vec![0, 1, 2], indices: vec![1, 0], data: vec![1.0, 1.0] }
    }

    #[test]
    fn attraction_coefficient_by_hand() {
        // a = b = 1, d^2 = 4: -2 / (4 + 1) = -0.4
        assert!((attraction_coeff(4.0, 1.0, 1.0) + 0.4).abs() < 1e-6);
        // a = 2, b = 0.5, d^2 = 4: -2*2*0.5 * 4^(-0.5) / (2*2 + 1) = -1 / 5 = -0.2
        assert!((attraction_coeff(4.0, 2.0, 0.5) + 0.2).abs() < 1e-6);
        assert_eq!(attraction_coeff(0.0, 1.0, 1.0), 0.0);
    }

    #[test]
    fn repulsion_coefficient_by_hand() {
        // a = b = 1, gamma = 1, d^2 = 4: 2 / (4.001 * 5)
        assert!((repulsion_coeff(4.0, 1.0, 1.0, 1.0) - 2.0 / (4.001 * 5.0)).abs() < 1e-6);
        assert_eq!(repulsion_coeff(0.0, 1.0, 1.0, 1.0), 0.0);
    }

    /// Two points at x = 0 and x = 2, a = b = 1, 2 epochs (epoch 0 fires nothing, epoch 1 has alpha = 1),
    /// no negatives. Serial order (Parallel, one thread): edge (0,1): gc = -0.4, step 0.8, x = (0.8, 1.2);
    /// edge (1,0): d2 = 0.16, gc = -2/1.16, step on point 1 = -(2/1.16)*0.4 = -0.689655,
    /// x = (0.8 + 0.689655, 1.2 - 0.689655) = (1.489655, 0.510345).
    #[test]
    fn serial_attraction_step_by_hand() {
        let mut emb = vec![0.0, 0.0, 2.0, 0.0];
        let p = SgdParams { n_epochs: 2, negative_sample_rate: 0, mode: Mode::Parallel, ..Default::default() };
        rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
            optimize_layout(&mut emb, 2, 2, &pair_graph(), 1.0, 1.0, &p);
        });
        let want = [1.489_655, 0.0, 0.510_345, 0.0];
        for (g, w) in emb.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "{emb:?}");
        }
    }

    /// One round (Jacobi): both edges see the start positions, each point is moved by 0.8 twice.
    #[test]
    fn jacobi_attraction_step_by_hand() {
        let mut emb = vec![0.0, 0.0, 2.0, 0.0];
        let p = SgdParams { n_epochs: 2, negative_sample_rate: 0, mode: Mode::Deterministic, rounds: 1, ..Default::default() };
        optimize_layout(&mut emb, 2, 2, &pair_graph(), 1.0, 1.0, &p);
        let want = [1.6, 0.0, 0.4, 0.0];
        for (g, w) in emb.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "{emb:?}");
        }
    }

    /// A symmetric pair: the two directions fall in different rounds, so two rounds reproduce the serial
    /// order (1.489655, 0.510345, see above), not the Jacobi step of `jacobi_attraction_step_by_hand`.
    #[test]
    fn pair_directions_are_in_different_rounds() {
        let mut emb = vec![0.0, 0.0, 2.0, 0.0];
        let p = SgdParams { n_epochs: 2, negative_sample_rate: 0, mode: Mode::Deterministic, rounds: 2, ..Default::default() };
        optimize_layout(&mut emb, 2, 2, &pair_graph(), 1.0, 1.0, &p);
        let want = [1.489_655, 0.0, 0.510_345, 0.0];
        for (g, w) in emb.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "{emb:?}");
        }
    }

    /// A head with two edges, one forward (tail 2 > head 1) and one backward (tail 0): the forward edge is in
    /// the first half of the rounds, the backward one in the second, so two rounds reproduce the serial run
    /// over the row `[2, 0]` (the second edge sees the head moved by the first), one round does not.
    #[test]
    fn head_edges_follow_the_serial_order() {
        // vertex 1 at x = 2 with edges to vertex 2 (x = 3, forward) and vertex 0 (x = 0, backward), in this row order
        let g = Csr { n: 3, indptr: vec![0, 0, 2, 2], indices: vec![2, 0], data: vec![1.0, 1.0] };
        let start = vec![0.0, 0.0, 2.0, 0.0, 3.0, 0.0];
        let base = SgdParams { n_epochs: 2, negative_sample_rate: 0, ..Default::default() };
        let mut serial = start.clone();
        let p = SgdParams { mode: Mode::Parallel, ..base.clone() };
        rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| optimize_layout(&mut serial, 3, 2, &g, 1.0, 1.0, &p));
        let mut two = start.clone();
        optimize_layout(&mut two, 3, 2, &g, 1.0, 1.0, &SgdParams { mode: Mode::Deterministic, rounds: 2, ..base.clone() });
        let mut one = start.clone();
        optimize_layout(&mut one, 3, 2, &g, 1.0, 1.0, &SgdParams { mode: Mode::Deterministic, rounds: 1, ..base });
        for (g, w) in two.iter().zip(&serial) {
            assert!((g - w).abs() < 1e-5, "two rounds {two:?} serial {serial:?}");
        }
        assert!((one[0] - serial[0]).abs() > 1e-3, "one round {one:?} serial {serial:?}");
    }

    /// Negative sampling pushes the head away from every sampled vertex: with 3 points and a graph whose only
    /// edge is the heaviest one, repulsion moves the head along +x by the hand-computed amount per draw.
    #[test]
    fn repulsion_step_by_hand() {
        // head at 0, sampled vertex at (2, 0): gc = 2 / (4.001 * 5), step = gc * (0 - 2) -> -0.19995 (away)
        let gc = repulsion_coeff(4.0, 1.0, 1.0, 1.0);
        let step = clip(gc * (0.0 - 2.0));
        assert!((step + 0.399_9 / 2.0 * 1.0).abs() < 1e-4, "{step}");
        // full pipeline: lone repulsion (all draws hit the other vertex), 1 round, so head 0 ends left of 0
        let g = Csr { n: 2, indptr: vec![0, 1, 1], indices: vec![1], data: vec![1.0] };
        let mut emb = vec![0.0, 0.0, 2.0, 0.0];
        let p = SgdParams { n_epochs: 2, mode: Mode::Deterministic, rounds: 1, ..Default::default() };
        optimize_layout(&mut emb, 2, 2, &g, 1.0, 1.0, &p);
        // attraction first (+0.8 -> 0.8), then 4 negative draws (epoch 1: (1 - 0.2)/0.2 = 4); draws of the head
        // itself are skipped, each other draw repels from vertex 1 (still at 2 in the snapshot)
        assert!(emb[0] < 0.8 && emb[0] > 0.8 - 4.0 * 0.5, "{emb:?}");
        assert!((emb[2] - 1.2).abs() < 1e-6, "tail moved by attraction only: {emb:?}");
    }
}
