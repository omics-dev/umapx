#![allow(clippy::chunks_exact_to_as_chunks)]
//! Layout with the graph options of `GraphParams` (docs/graph_options.md), for quality comparisons.
//! Reads `<dir>/k16_knn_{idx,dist}.bin` (what `tools/gen_graph_reference.py brain` writes: u32 / f32 little
//! endian, `n x 16`) and writes `<out>` (raw f32 `n x 2`).
//!
//! usage: graph_layout DIR OUT [--no-symmetrize] [--mix R] [--seed S] [--init spectral|random]
use umapx::graph::GraphParams;
use umapx::umap::{fit, Init, UmapParams};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |name: &str, default: &str| a.iter().position(|x| x == name).map_or(default.to_string(), |i| a[i + 1].clone());
    let raw = |f: &str| std::fs::read(format!("{}/k16_knn_{f}.bin", a[1])).unwrap();
    let idx: Vec<u32> = raw("idx").chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let dist: Vec<f32> = raw("dist").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = idx.len() / 16;
    let p = UmapParams {
        seed: opt("--seed", "0").parse().unwrap(),
        init: if opt("--init", "spectral") == "random" { Init::Random } else { Init::Spectral },
        graph: GraphParams {
            set_op_mix_ratio: opt("--mix", "1.0").parse().unwrap(),
            symmetrize: !a.iter().any(|x| x == "--no-symmetrize"),
            ..GraphParams::default()
        },
        ..UmapParams::default()
    };
    let y = fit(&idx, &dist, n, 16, &p).unwrap();
    let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[2], bytes).unwrap();
}
