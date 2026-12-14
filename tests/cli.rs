//! End-to-end test of the `umapx` binary on a small synthetic kNN graph.

use std::process::Command;
use umapx::npy;

fn header(descr: &str, n: usize, k: usize) -> Vec<u8> {
    let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({n}, {k}), }}");
    while (10 + h.len() + 1) % 64 != 0 {
        h.push(' ');
    }
    h.push('\n');
    let mut v = b"\x93NUMPY\x01\x00".to_vec();
    v.extend_from_slice(&(h.len() as u16).to_le_bytes());
    v.extend_from_slice(h.as_bytes());
    v
}

/// Points on a noisy circle-ish line, exact kNN by brute force.
fn make(dir: &std::path::Path) -> (usize, usize) {
    let (n, k) = (120usize, 8usize);
    let pts: Vec<[f32; 2]> = (0..n)
        .map(|i| {
            [
                (i as f32 * 0.37).sin() * 5.0 + i as f32 * 0.05,
                (i as f32 * 0.91).cos() * 3.0,
            ]
        })
        .collect();
    let mut idx = header("<i4", n, k);
    let mut dist = header("<f8", n, k);
    for i in 0..n {
        let mut d: Vec<(f64, usize)> = (0..n)
            .map(|j| {
                (
                    ((pts[i][0] - pts[j][0]).powi(2) + (pts[i][1] - pts[j][1]).powi(2)) as f64,
                    j,
                )
            })
            .collect();
        d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        d[0].1 = i; // self first
        for &(dd, j) in &d[..k] {
            idx.extend_from_slice(&(j as i32).to_le_bytes());
            dist.extend_from_slice(&dd.sqrt().to_le_bytes());
        }
    }
    std::fs::write(dir.join("idx.npy"), idx).unwrap();
    std::fs::write(dir.join("dist.npy"), dist).unwrap();
    (n, k)
}

fn run(dir: &std::path::Path, out: &str, extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_umapx"))
        .args([
            "--knn-idx",
            dir.join("idx.npy").to_str().unwrap(),
            "--knn-dist",
            dir.join("dist.npy").to_str().unwrap(),
        ])
        .args([
            "-o",
            dir.join(out).to_str().unwrap(),
            "--epochs",
            "30",
            "--init-kind",
            "random",
        ])
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn cli_end_to_end() {
    let dir = std::env::temp_dir().join(format!("umapx_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (n, k) = make(&dir);

    let o = run(
        &dir,
        "a.npy",
        &["--mode", "deterministic", "--seed", "3", "--threads", "2"],
    );
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let line = String::from_utf8(o.stdout).unwrap();
    for key in [
        "graph_s",
        "init_s",
        "sgd_s",
        "total",
        "\"a\":",
        "\"b\":",
        "\"epochs\":30",
        "\"threads\":2",
        "\"mode\":\"deterministic\"",
    ] {
        assert!(line.contains(key), "missing {key} in {line}");
    }
    assert!(line.contains(&format!("\"n\":{n},\"k\":{k}")), "{line}");
    let a = npy::read(&dir.join("a.npy")).unwrap();
    assert_eq!(a.dims2().unwrap(), (n, 2));
    let av = a.to_f32().unwrap();
    assert!(av.iter().all(|v| v.is_finite()));

    // same seed, other thread count: identical bytes
    let o = run(
        &dir,
        "b.npy",
        &["--mode", "deterministic", "--seed", "3", "--threads", "1"],
    );
    assert!(o.status.success());
    assert_eq!(npy::read(&dir.join("b.npy")).unwrap().to_f32().unwrap(), av);

    // given init (f32 file) and parallel mode run
    npy::write_f32(&dir.join("init.npy"), &av, &[n, 2]).unwrap();
    let o = run(
        &dir,
        "c.npy",
        &[
            "--mode",
            "parallel",
            "--threads",
            "2",
            "--init",
            dir.join("init.npy").to_str().unwrap(),
            "--a",
            "1.5",
            "--b",
            "0.9",
        ],
    );
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8(o.stdout)
        .unwrap()
        .contains("\"mode\":\"parallel\""));

    // errors: wrong init shape, missing file
    npy::write_f32(&dir.join("bad.npy"), &av[..10], &[5, 2]).unwrap();
    let o = run(
        &dir,
        "d.npy",
        &["--init", dir.join("bad.npy").to_str().unwrap()],
    );
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("init shape"));
    let o = Command::new(env!("CARGO_BIN_EXE_umapx"))
        .args([
            "--knn-idx",
            "/nonexistent.npy",
            "--knn-dist",
            "x",
            "-o",
            "y",
        ])
        .output()
        .unwrap();
    assert!(!o.status.success());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_n_components() {
    let dir = std::env::temp_dir().join(format!("umapx_cli_nc_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (n, _) = make(&dir);
    for d in [1usize, 3, 4] {
        let ds = d.to_string();
        let o = run(&dir, "o.npy", &["--n-components", &ds, "--threads", "2"]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let line = String::from_utf8(o.stdout).unwrap();
        assert!(line.contains(&format!("\"n_components\":{d}")), "{line}");
        let a = npy::read(&dir.join("o.npy")).unwrap();
        assert_eq!(a.dims2().unwrap(), (n, d));
        let av = a.to_f32().unwrap();
        assert!(av.iter().all(|v| v.is_finite()));
        // an n x d init is accepted, an n x 2 one is not (unless d == 2)
        npy::write_f32(&dir.join("init.npy"), &av, &[n, d]).unwrap();
        let o = run(&dir, "p.npy", &["--n-components", &ds, "--init", dir.join("init.npy").to_str().unwrap()]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(npy::read(&dir.join("p.npy")).unwrap().dims2().unwrap(), (n, d));
        let o = run(&dir, "q.npy", &["--init", dir.join("init.npy").to_str().unwrap()]);
        assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("init shape"));
    }
    for bad in ["0", "17"] {
        let o = run(&dir, "r.npy", &["--n-components", bad]);
        assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("n_components"), "{bad}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
