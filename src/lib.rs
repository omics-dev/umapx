//! umapx: UMAP layout from a precomputed kNN graph. Work in progress; see README.md.
pub mod curve;
pub mod graph;
pub mod init;
mod lobpcg;
pub mod npy;
pub mod sgd;
pub mod umap;

pub use umap::{fit, fit_timed, FitReport, Init, UmapError, UmapParams};
