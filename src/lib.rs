//! umapx: UMAP layout from a precomputed kNN graph (umap-learn parity, deterministic, parallel).
//!
//! One call: [`fit`] (or [`fit_timed`] for stage times and the isolated cells) takes the kNN arrays (`n * k`, each row
//! self first, neighbours ascending) and a [`UmapParams`] and returns the row-major `n * n_components` layout. The
//! building blocks are public: [`graph`], [`curve`], [`init`], [`sgd`], [`validate`], [`npy`]. See README.md for the
//! behaviour, the verified numbers and what is not covered.
pub mod curve;
pub mod graph;
pub mod init;
mod lobpcg;
pub mod npy;
mod placement;
pub mod sgd;
pub mod umap;
pub mod validate;

pub use umap::{fit, fit_timed, FitReport, Init, UmapError, UmapParams};
pub use validate::{validate_knn, KnnError};
