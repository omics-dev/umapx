//! Fit of the UMAP low-dimensional similarity curve.

/// Fit `y = 1 / (1 + a * x^(2b))` to umap-learn's target curve and return `(a, b)`.
///
/// Equivalent to umap-learn's `find_ab_params` (scipy `curve_fit`, Levenberg-Marquardt
/// from `p0 = (1, 1)`): `x = linspace(0, 3 * spread, 300)`, `y = 1` where `x < min_dist`,
/// else `exp(-(x - min_dist) / spread)`.
///
/// # Panics
/// Panics if `spread` is not finite and positive, if `min_dist` is not finite or is
/// negative, or if `min_dist > spread`.
pub fn find_ab_params(spread: f64, min_dist: f64) -> (f64, f64) {
    assert!(
        spread.is_finite() && spread > 0.0,
        "spread must be finite and > 0, got {spread}"
    );
    assert!(
        min_dist.is_finite() && min_dist >= 0.0,
        "min_dist must be finite and >= 0, got {min_dist}"
    );
    assert!(
        min_dist <= spread,
        "min_dist ({min_dist}) must be <= spread ({spread})"
    );

    const N: usize = 300;
    let xs: Vec<f64> = (0..N)
        .map(|i| 3.0 * spread * i as f64 / (N - 1) as f64)
        .collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|&x| {
            if x < min_dist {
                1.0
            } else {
                (-(x - min_dist) / spread).exp()
            }
        })
        .collect();

    let cost = |a: f64, b: f64| -> f64 {
        xs.iter()
            .zip(&ys)
            .map(|(&x, &y)| {
                let r = 1.0 / (1.0 + a * x.powf(2.0 * b)) - y;
                r * r
            })
            .sum()
    };

    let (mut a, mut b) = (1.0_f64, 1.0_f64);
    let mut c = cost(a, b);
    let mut lambda = 1e-3;
    for _ in 0..500 {
        // Normal equations J^T J and J^T r.
        let (mut h11, mut h12, mut h22, mut g1, mut g2) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (&x, &y) in xs.iter().zip(&ys) {
            let p = if x > 0.0 { x.powf(2.0 * b) } else { 0.0 };
            let d = 1.0 + a * p;
            let r = 1.0 / d - y;
            let ja = -p / (d * d);
            let jb = if x > 0.0 {
                -2.0 * a * p * x.ln() / (d * d)
            } else {
                0.0
            };
            h11 += ja * ja;
            h12 += ja * jb;
            h22 += jb * jb;
            g1 += ja * r;
            g2 += jb * r;
        }
        let mut improved = false;
        for _ in 0..40 {
            let m11 = h11 + lambda * h11.max(1e-12);
            let m22 = h22 + lambda * h22.max(1e-12);
            let det = m11 * m22 - h12 * h12;
            if det.is_finite() && det != 0.0 {
                let da = -(m22 * g1 - h12 * g2) / det;
                let db = -(m11 * g2 - h12 * g1) / det;
                let (na, nb) = (a + da, b + db);
                let nc = cost(na, nb);
                if nc.is_finite() && nc < c {
                    let rel = (c - nc) / c.max(1e-300);
                    a = na;
                    b = nb;
                    c = nc;
                    lambda = (lambda * 0.3).max(1e-15);
                    improved = true;
                    if rel < 1e-15 && da.abs() < 1e-13 * a.abs() && db.abs() < 1e-13 * b.abs() {
                        return (a, b);
                    }
                    break;
                }
            }
            lambda *= 4.0;
        }
        if !improved {
            break;
        }
    }
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::find_ab_params;

    #[test]
    fn matches_umap_learn_on_grid() {
        let text = include_str!("../tests/fixtures/ab_reference.tsv");
        let (mut n, mut max_abs, mut max_rel) = (0, 0.0_f64, 0.0_f64);
        for line in text.lines().skip(1) {
            let v: Vec<f64> = line.split('\t').map(|s| s.parse().unwrap()).collect();
            let (a, b) = find_ab_params(v[0], v[1]);
            for (got, want) in [(a, v[2]), (b, v[3])] {
                let abs = (got - want).abs();
                let rel = abs / want.abs();
                max_abs = max_abs.max(abs);
                max_rel = max_rel.max(rel);
                assert!(
                    rel < 1e-4,
                    "spread {} min_dist {}: got {got} want {want}",
                    v[0],
                    v[1]
                );
            }
            n += 1;
        }
        assert_eq!(n, 30);
        eprintln!("max abs {max_abs:e} max rel {max_rel:e}");
    }

    #[test]
    #[should_panic(expected = "must be <= spread")]
    fn min_dist_above_spread_panics() {
        find_ab_params(1.0, 1.5);
    }

    #[test]
    #[should_panic(expected = "spread must be")]
    fn zero_spread_panics() {
        find_ab_params(0.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "spread must be")]
    fn negative_spread_panics() {
        find_ab_params(-1.0, 0.1);
    }

    #[test]
    #[should_panic(expected = "min_dist must be")]
    fn negative_min_dist_panics() {
        find_ab_params(1.0, -0.1);
    }
}
