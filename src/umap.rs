//! One-call UMAP layout from precomputed kNN arrays: graph, a/b, init, SGD.

use crate::curve::find_ab_params;
use crate::graph::{fuzzy_simplicial_set, set_operations, GraphError, GraphParams};
use crate::init::{rescale_init, try_spectral_init_placed, InitError};
use crate::validate::{drop_isolated, isolated_vertices, nonfinite_rows, validate_knn, KnnError};
use crate::sgd::{default_n_epochs, optimize_layout, Mode, SgdParams, MAX_DIM};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

/// Starting layout of the SGD.
#[derive(Clone, Debug)]
pub enum Init {
    /// umap-learn's default: spectral layout, scaled to +-10 with 1e-4 noise. With more than `2 * n_components`
    /// connected components they are placed on a size-ordered grid (or from `component_centroids`). Falls back to
    /// `Random` (with a warning on stderr) if the eigensolver fails or the graph is too small.
    Spectral,
    /// Uniform in [-10, 10], seeded.
    Random,
    /// Row-major `n * n_components` values, used as given (scale it like umap-learn does, see [`rescale_init`]).
    Given(Vec<f32>),
}

#[derive(Clone, Debug)]
pub struct UmapParams {
    pub n_components: usize,
    pub min_dist: f64,
    pub spread: f64,
    /// Curve parameters; `None` fits them from `min_dist` and `spread` like umap-learn.
    pub a: Option<f32>,
    pub b: Option<f32>,
    /// `None`: 500 up to 10 000 cells, 200 above (umap-learn).
    pub n_epochs: Option<usize>,
    pub learning_rate: f32,
    pub negative_sample_rate: usize,
    pub repulsion_strength: f32,
    /// Seeds the random init, the init noise and the SGD.
    pub seed: u64,
    /// `Deterministic`: same output for the same seed on any thread count.
    pub mode: Mode,
    pub rounds: usize,
    pub init: Init,
    pub graph: GraphParams,
    /// Optional data centroid of each connected component (row-major, one row per component in
    /// [`crate::init::connected_components`] label order, isolated vertices excluded), used by `Init::Spectral` to
    /// place the components when there are more than `2 * n_components` of them. `None`: a size-ordered grid.
    pub component_centroids: Option<Vec<f32>>,
}

impl Default for UmapParams {
    fn default() -> Self {
        let s = SgdParams::default();
        Self {
            n_components: 2,
            min_dist: 0.1,
            spread: 1.0,
            a: None,
            b: None,
            n_epochs: None,
            learning_rate: s.learning_rate,
            negative_sample_rate: s.negative_sample_rate,
            repulsion_strength: s.repulsion_strength,
            seed: 0,
            mode: Mode::Deterministic,
            rounds: s.rounds,
            init: Init::Spectral,
            graph: GraphParams::default(),
            component_centroids: None,
        }
    }
}

#[derive(Debug)]
pub enum UmapError {
    Graph(GraphError),
    Init(InitError),
    /// The kNN arrays are malformed, see [`validate_knn`].
    Knn(KnnError),
    /// `Init::Given` has the wrong length or non-finite values, or `n_components` is 0 or too large.
    BadInput(String),
}

impl std::fmt::Display for UmapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Knn(e) => write!(f, "knn: {e}"),
            Self::Graph(e) => write!(f, "graph: {e}"),
            Self::Init(e) => write!(f, "init: {e:?}"),
            Self::BadInput(s) => write!(f, "bad input: {s}"),
        }
    }
}
impl std::error::Error for UmapError {}
impl From<GraphError> for UmapError {
    fn from(e: GraphError) -> Self {
        Self::Graph(e)
    }
}

fn random_init(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n * dim).map(|_| rng.random_range(-10.0f32..10.0)).collect()
}

/// UMAP layout of `n` cells from kNN arrays `knn_idx`/`knn_dist` (`n * k`, row-major, each row self first at
/// distance 0, then neighbours ascending; scanpy/cellNeighbors order). Returns `n * n_components` values.
pub fn fit(knn_idx: &[u32], knn_dist: &[f32], n: usize, k: usize, p: &UmapParams) -> Result<Vec<f32>, UmapError> {
    fit_timed(knn_idx, knn_dist, n, k, p).map(|r| r.embedding)
}

/// What [`fit_timed`] returns: the layout, the curve parameters used and the seconds spent in each stage.
#[derive(Clone, Debug)]
pub struct FitReport {
    pub embedding: Vec<f32>,
    pub a: f32,
    pub b: f32,
    pub n_epochs: usize,
    pub graph_s: f64,
    pub init_s: f64,
    pub sgd_s: f64,
    /// Cells with no edge in the graph (ascending). Their embedding rows are NaN, like umap-learn's.
    pub isolated: Vec<usize>,
}

/// Same as [`fit`], with the stage timings and the a, b and epochs actually used.
pub fn fit_timed(knn_idx: &[u32], knn_dist: &[f32], n: usize, k: usize, p: &UmapParams) -> Result<FitReport, UmapError> {
    let t0 = Instant::now();
    let dim = p.n_components;
    if dim == 0 || dim > crate::sgd::MAX_DIM {
        return Err(UmapError::BadInput(format!("n_components is {dim}, must be in 1..={}", crate::sgd::MAX_DIM)));
    }
    if dim > MAX_DIM {
        return Err(UmapError::BadInput(format!("n_components {dim} is above the supported maximum {MAX_DIM}")));
    }
    validate_knn(knn_idx, knn_dist, n, k)?;
    if let Init::Given(v) = &p.init {
        if v.len() != n * dim {
            return Err(UmapError::BadInput(format!("init has {} values, expected {}", v.len(), n * dim)));
        }
        if let Some(r) = nonfinite_rows(v, dim) {
            return Err(UmapError::BadInput(format!("init has NaN or inf in {r}")));
        }
    }
    if n == 1 {
        // umap-learn returns the origin for a single cell
        return Ok(FitReport { embedding: vec![0.0; dim], a: 0.0, b: 0.0, n_epochs: 0, graph_s: 0.0, init_s: 0.0, sgd_s: 0.0, isolated: vec![] });
    }
    let full = fuzzy_simplicial_set(knn_idx, knn_dist, n, k, &p.graph)?;
    // Cells without an edge get a NaN row (umap-learn does the same); the layout of the others is computed
    // without them, so that no NaN reaches the SGD (as a negative sample) or the component placement.
    let isolated = isolated_vertices(&full);
    let (graph, n_all, n) = if isolated.is_empty() {
        (full, n, n)
    } else {
        let g = drop_isolated(&full, &isolated);
        let m = g.n;
        (g, n, m)
    };
    let graph_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let (a, b) = match (p.a, p.b) {
        (Some(a), Some(b)) => (a, b),
        (None, None) => {
            let (a, b) = find_ab_params(p.spread, p.min_dist);
            (a as f32, b as f32)
        }
        _ => return Err(UmapError::BadInput("give both a and b, or neither".into())),
    };
    if n == 0 {
        let embedding = vec![f32::NAN; n_all * dim];
        return Ok(FitReport { embedding, a, b, n_epochs: 0, graph_s, init_s: 0.0, sgd_s: 0.0, isolated });
    }
    // the eigensolvers need a symmetric matrix: a directed graph is unioned for the init only
    let init_graph = (!p.graph.symmetrize && matches!(p.init, Init::Spectral)).then(|| set_operations(&graph, 1.0));
    let mut emb = match &p.init {
        Init::Given(v) if isolated.is_empty() => v.clone(),
        Init::Given(v) => {
            let mut skip = isolated.iter().peekable();
            let mut kept = Vec::with_capacity(n * dim);
            for (i, row) in v.chunks(dim).enumerate() {
                if skip.peek() == Some(&&i) {
                    skip.next();
                } else {
                    kept.extend_from_slice(row);
                }
            }
            kept
        }
        Init::Random => random_init(n, dim, p.seed),
        Init::Spectral => match try_spectral_init_placed(init_graph.as_ref().unwrap_or(&graph), dim, p.seed, p.component_centroids.as_deref()) {
            Ok(mut v) => {
                rescale_init(&mut v, n, dim, p.seed, true);
                v
            }
            Err(e @ InitError::BadCentroids(_)) => return Err(UmapError::Init(e)),
            Err(e) => {
                eprintln!("umapx: spectral init failed ({e:?}); using a random init");
                random_init(n, dim, p.seed)
            }
        },
    };
    let init_s = t1.elapsed().as_secs_f64();
    let n_epochs = p.n_epochs.unwrap_or_else(|| default_n_epochs(n));
    let sgd = SgdParams {
        n_epochs,
        learning_rate: p.learning_rate,
        negative_sample_rate: p.negative_sample_rate,
        repulsion_strength: p.repulsion_strength,
        seed: p.seed,
        mode: p.mode,
        rounds: p.rounds,
    };
    let t2 = Instant::now();
    optimize_layout(&mut emb, n, dim, &graph, a, b, &sgd);
    let sgd_s = t2.elapsed().as_secs_f64();
    let embedding = if isolated.is_empty() {
        emb
    } else {
        let mut full = vec![f32::NAN; n_all * dim];
        let (mut skip, mut src) = (isolated.iter().peekable(), emb.chunks(dim));
        for (i, row) in full.chunks_mut(dim).enumerate() {
            if skip.peek() == Some(&&i) {
                skip.next();
            } else if let Some(s) = src.next() {
                row.copy_from_slice(s);
            }
        }
        full
    };
    Ok(FitReport { embedding, a, b, n_epochs, graph_s, init_s, sgd_s, isolated })
}

impl From<KnnError> for UmapError {
    fn from(e: KnnError) -> Self {
        Self::Knn(e)
    }
}
