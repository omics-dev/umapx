//! `umapx`: UMAP layout from precomputed kNN `.npy` arrays. One JSON line with timings goes to stdout.

use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;
use umapx::npy;
use umapx::sgd::Mode;
use umapx::{fit_timed, Init, UmapParams};

#[derive(Clone, Copy, ValueEnum)]
enum ModeArg {
    Parallel,
    Deterministic,
}

#[derive(Clone, Copy, ValueEnum)]
enum InitArg {
    Spectral,
    Random,
}

/// UMAP layout (2-D by default) from a kNN graph with each cell first in its own row (scanpy / cellNeighbors order).
#[derive(Parser)]
#[command(
    version,
    about,
    after_help = "OUTPUT:\n  \
  The layout is written to --output as float32 .npy. One JSON line with timings goes to stdout.\n  \
  Cells with no neighbours other than themselves (isolated) get NaN rows; a warning goes to stderr.\n  \
  Bad input (shape mismatch, invalid kNN indices, bad options) prints an error to stderr and exits non-zero.\n\n\
EXAMPLE:\n  \
  umapx --knn-idx knn_idx.npy --knn-dist knn_dist.npy -o layout.npy --seed 0 --mode deterministic"
)]
struct Cli {
    /// kNN indices, n x k, int32/uint32/int64, C order, self first
    #[arg(long)]
    knn_idx: PathBuf,
    /// kNN distances, n x k, float32/float64, C order, self first
    #[arg(long)]
    knn_dist: PathBuf,
    /// Starting layout, n x n-components float32/float64 (used as is; overrides --init-kind)
    #[arg(long)]
    init: Option<PathBuf>,
    /// Embedding dimension, 1 to 16
    #[arg(long, default_value_t = 2)]
    n_components: usize,
    /// Output layout, n x n-components float32 .npy
    #[arg(short, long)]
    output: PathBuf,
    /// Minimum distance between embedded points; smaller packs clusters tighter
    #[arg(long, default_value_t = 0.1)]
    min_dist: f64,
    /// Scale of the embedded points; with --min-dist sets the curve (a, b)
    #[arg(long, default_value_t = 1.0)]
    spread: f64,
    /// Curve parameter a (give with --b); default: fitted from min-dist and spread
    #[arg(long, requires = "b")]
    a: Option<f32>,
    /// Curve parameter b (give with --a)
    #[arg(long, requires = "a")]
    b: Option<f32>,
    /// Default: 500 up to 10 000 cells, 200 above
    #[arg(long)]
    epochs: Option<usize>,
    /// Random seed (same seed and mode: same layout)
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// deterministic: identical output on any thread count; parallel: fastest, output differs between runs
    #[arg(long, value_enum, default_value = "deterministic")]
    mode: ModeArg,
    /// Starting layout when --init is not given: spectral (Laplacian eigenvectors) or random
    #[arg(long, value_enum, default_value = "spectral")]
    init_kind: InitArg,
    /// Size of the rayon global pool (default: all cores)
    #[arg(long)]
    threads: Option<usize>,
}

fn run(c: &Cli) -> Result<String, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    if let Some(t) = c.threads {
        if t == 0 {
            return Err("--threads must be at least 1".into());
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()?;
    }
    let idx = npy::read(&c.knn_idx)?;
    let dist = npy::read(&c.knn_dist)?;
    let (n, k) = idx.dims2()?;
    if dist.dims2()? != (n, k) {
        return Err(format!(
            "knn-dist shape {:?} differs from knn-idx shape {:?}",
            dist.shape, idx.shape
        )
        .into());
    }
    let knn_idx = idx.to_u32()?;
    let knn_dist = dist.to_f32()?;
    // index range, NaN/inf, ordering etc. are checked (with the offending rows) by `fit_timed`
    let init = match &c.init {
        Some(p) => {
            let a = npy::read(p)?;
            if a.dims2()? != (n, c.n_components) {
                return Err(format!("init shape {:?}, expected [{n}, {}]", a.shape, c.n_components).into());
            }
            Init::Given(a.to_f32()?)
        }
        None => match c.init_kind {
            InitArg::Spectral => Init::Spectral,
            InitArg::Random => Init::Random,
        },
    };
    let mode = match c.mode {
        ModeArg::Parallel => Mode::Parallel,
        ModeArg::Deterministic => Mode::Deterministic,
    };
    let p = UmapParams {
        n_components: c.n_components,
        min_dist: c.min_dist,
        spread: c.spread,
        a: c.a,
        b: c.b,
        n_epochs: c.epochs,
        seed: c.seed,
        mode,
        init,
        ..UmapParams::default()
    };
    let load_s = t0.elapsed().as_secs_f64();
    let r = fit_timed(&knn_idx, &knn_dist, n, k, &p)?;
    if !r.isolated.is_empty() {
        let first: Vec<String> = r.isolated.iter().take(10).map(|i| i.to_string()).collect();
        eprintln!(
            "umapx: warning: {} cell(s) have no neighbours in the graph and get NaN rows (rows {}{})",
            r.isolated.len(),
            first.join(", "),
            if r.isolated.len() > 10 { ", ..." } else { "" }
        );
    }
    npy::write_f32(&c.output, &r.embedding, &[n, c.n_components])?;
    let mode_s = match c.mode {
        ModeArg::Parallel => "parallel",
        ModeArg::Deterministic => "deterministic",
    };
    Ok(format!(
        "{{\"graph_s\":{:.6},\"init_s\":{:.6},\"sgd_s\":{:.6},\"load_s\":{:.6},\"total\":{:.6},\"a\":{:e},\"b\":{:e},\"epochs\":{},\"n\":{},\"k\":{},\"n_components\":{},\"threads\":{},\"mode\":\"{}\"}}",
        r.graph_s,
        r.init_s,
        r.sgd_s,
        load_s,
        t0.elapsed().as_secs_f64(),
        r.a,
        r.b,
        r.n_epochs,
        n,
        k,
        c.n_components,
        rayon::current_num_threads(),
        mode_s
    ))
}

fn main() {
    let cli = Cli::parse();
    match run(&cli) {
        Ok(line) => println!("{line}"),
        Err(e) => {
            eprintln!("umapx: {e}");
            std::process::exit(1);
        }
    }
}
