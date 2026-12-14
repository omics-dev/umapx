//! One-call UMAP layout from precomputed kNN arrays: graph, a/b, init, SGD.

use crate::curve::find_ab_params;
use crate::graph::{fuzzy_simplicial_set, set_operations, GraphError, GraphParams};
use crate::init::{rescale_init, try_spectral_init, InitError};
use crate::sgd::{default_n_epochs, optimize_layout, Mode, SgdParams};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

/// Starting layout of the SGD.
#[derive(Clone, Debug)]
pub enum Init {
    /// umap-learn's default: spectral layout, scaled to +-10 with 1e-4 noise. Falls back to `Random` (with a
    /// warning on stderr) if the graph has too many components or the eigensolver fails.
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
        }
    }
}

#[derive(Debug)]
pub enum UmapError {
    Graph(GraphError),
    Init(InitError),
    /// `Init::Given` has the wrong length, or `n_components` is 0.
    BadInput(String),
}

impl std::fmt::Display for UmapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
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
}

/// Same as [`fit`], with the stage timings and the a, b and epochs actually used.
pub fn fit_timed(knn_idx: &[u32], knn_dist: &[f32], n: usize, k: usize, p: &UmapParams) -> Result<FitReport, UmapError> {
    let t0 = Instant::now();
    let dim = p.n_components;
    if dim == 0 {
        return Err(UmapError::BadInput("n_components is 0".into()));
    }
    let graph = fuzzy_simplicial_set(knn_idx, knn_dist, n, k, &p.graph)?;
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
    // the eigensolvers need a symmetric matrix: a directed graph is unioned for the init only
    let init_graph = (!p.graph.symmetrize && matches!(p.init, Init::Spectral)).then(|| set_operations(&graph, 1.0));
    let mut emb = match &p.init {
        Init::Given(v) => {
            if v.len() != n * dim {
                return Err(UmapError::BadInput(format!("init has {} values, expected {}", v.len(), n * dim)));
            }
            v.clone()
        }
        Init::Random => random_init(n, dim, p.seed),
        Init::Spectral => match try_spectral_init(init_graph.as_ref().unwrap_or(&graph), dim, p.seed) {
            Ok(mut v) => {
                rescale_init(&mut v, n, dim, p.seed, true);
                v
            }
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
    Ok(FitReport { embedding: emb, a, b, n_epochs, graph_s, init_s, sgd_s: t2.elapsed().as_secs_f64() })
}
