use super::*;
use statrs::distribution::{ChiSquared as Chi, ContinuousCDF, StudentsT};

#[derive(Debug, Clone, Copy, Default)]
pub struct Moments {
    pub mean: f64,
    pub within: f64,
    pub between: f64,
    pub total: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct Pooled {
    pub moments: Moments,
    pub df: f64,
    pub lambda: f64,
    pub fmi: f64,
    pub p_value: f64,
}
// Independent lanes let LLVM vectorize without relaxed floating-point semantics.
fn reduce(values: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    let (blocks, rest) = values.as_chunks::<4>();
    let mut sums = [0.; 4];
    for block in blocks {
        for j in 0..4 {
            sums[j] += f(block[j]);
        }
    }
    sums.into_iter().sum::<f64>() + rest.iter().copied().map(f).sum::<f64>()
}
/// Each contiguous block of m pairs represents one estimand.
pub fn pool_batch(q: &[f64], u: &[f64], m: usize, out: &mut [Moments]) -> Result<()> {
    check(
        m >= 2
            && q.len() == u.len()
            && m.checked_mul(out.len()) == Some(q.len())
            && !out.is_empty(),
        "invalid batch shape",
    )?;
    let n = m as f64;
    for ((q, u), o) in q.chunks_exact(m).zip(u.chunks_exact(m)).zip(out) {
        let mean = reduce(q, |x| x) / n;
        let within = reduce(u, |v| if v >= 0. { v } else { f64::NAN }) / n;
        let between = reduce(q, |x| (x - mean) * (x - mean)) / (n - 1.);
        let total = within + (1. + 1. / n) * between;
        check(
            total.is_finite() && within > 0.,
            "invalid estimate or variance",
        )?;
        *o = Moments {
            mean,
            within,
            between,
            total,
        };
    }
    Ok(())
}
/// Two-sided test against zero. Supply residual degrees of freedom for Barnard-Rubin.
pub fn pool(q: &[f64], u: &[f64], complete: Option<f64>) -> Result<Pooled> {
    let mut a = [Moments::default()];
    pool_batch(q, u, q.len(), &mut a)?;
    let moments = a[0];
    let m = q.len() as f64;
    let lambda = (1. + 1. / m) * moments.between / moments.total;
    let retained = moments.within / moments.total;
    let mut inverse = lambda * lambda / (m - 1.);
    if let Some(n) = complete {
        check(n.is_finite() && n > 0., "invalid residual df")?;
        inverse += 1. / (n * ((n + 1.) / (n + 3.)) * retained);
    }
    let df = 1. / inverse;
    let fmi = lambda + retained * 2. / (df + 3.);
    let t = moments.mean.abs() / moments.total.sqrt();
    // At large df, df/(df+t²) in the beta CDF rounds to one.
    // Invert the Student quantile expansion through order df^-2.
    let p_value = if df >= 1e6 {
        let z = if t > 40. {
            f64::INFINITY
        } else {
            let s = t * t;
            t * (1. - (s + 1.) / (4. * df) + (13. * s * s + 8. * s + 3.) / (96. * df * df))
        };
        statrs::function::erf::erfc(z / std::f64::consts::SQRT_2)
    } else {
        2. * StudentsT::new(0., 1., df)
            .map_err(|_| "invalid pooled df")?
            .sf(t)
    };
    check(
        p_value.is_finite() && (0.0..=1.0).contains(&p_value),
        "invalid pooled probability",
    )?;
    Ok(Pooled {
        moments,
        df,
        lambda,
        fmi,
        p_value,
    })
}
#[derive(Debug)]
pub struct Wald {
    pub mean: Vector,
    pub within: Matrix,
    pub between: Matrix,
    pub total: Matrix,
    pub statistic: f64,
    pub df: usize,
    pub p_value: f64,
}
/// Large-sample joint Wald test of H beta = null.
pub fn wald(q: &[Vector], u: &[Matrix], h: &Matrix, null: &Vector) -> Result<Wald> {
    let k = h.ncols();
    let df = h.nrows();
    let m = q.len() as f64;
    check(
        m >= 2.
            && q.len() == u.len()
            && k > 0
            && df > 0
            && df == null.len()
            && null.iter().all(|v| v.is_finite())
            && q.iter()
                .all(|x| x.len() == k && x.iter().all(|v| v.is_finite())),
        "invalid contrast or estimate dimensions",
    )?;
    let mut mean = Vector::zeros(k);
    let mut within = Matrix::zeros(k, k);
    let mut between = within.clone();
    for (i, (x, s)) in q.iter().zip(u).enumerate() {
        check(s.shape() == (k, k), "invalid covariance shape")?;
        factor(s)?;
        within += s;
        let d = x - &mean;
        mean += &d / (i + 1) as f64;
        between += (&d * d.transpose()) * (i as f64 / (i + 1) as f64);
    }
    within /= m;
    between /= m - 1.;
    let total = &within + &between * (1. + 1. / m);
    let l = factor(&(h * &total * h.transpose()))?;
    let statistic = l
        .solve_lower_triangular(&(h * &mean - null))
        .ok_or("singular contrast")?
        .norm_squared();
    check(statistic.is_finite(), "Wald overflow")?;
    let p_value = Chi::new(df as f64).unwrap().sf(statistic);
    Ok(Wald {
        mean,
        within,
        between,
        total,
        statistic,
        df,
        p_value,
    })
}

/// Add arm-specific shifts to originally missing endpoints, then analyze and pool each grid cell.
pub fn tipping_grid(
    data: &[Matrix],
    original: &Matrix,
    arm: &[bool],
    col: usize,
    shifts: &[[f64; 2]],
    complete: Option<f64>,
    analyze: impl Fn(&Matrix) -> Result<(f64, f64)>,
) -> Result<Vec<Pooled>> {
    valid(original)?;
    check(
        col < original.ncols()
            && arm.len() == original.nrows()
            && !shifts.is_empty()
            && data.len() >= 2
            && data.iter().all(|x| {
                x.shape() == original.shape()
                    && x.iter()
                        .zip(original)
                        .all(|(v, b)| v.is_finite() && (b.is_nan() || v == b))
            }),
        "invalid completed data or grid",
    )?;
    let mut x = original.clone();
    let mut q = Vec::with_capacity(data.len());
    let mut u = Vec::with_capacity(data.len());
    shifts
        .iter()
        .map(|delta| {
            check(delta.iter().all(|d| d.is_finite()), "invalid shift")?;
            q.clear();
            u.clear();
            for d in data {
                x.copy_from(d);
                for (i, &a) in arm.iter().enumerate() {
                    if original[(i, col)].is_nan() {
                        x[(i, col)] += delta[a as usize];
                        check(x[(i, col)].is_finite(), "shift overflow")?;
                    }
                }
                let (b, v) = analyze(&x)?;
                q.push(b);
                u.push(v);
            }
            pool(&q, &u, complete)
        })
        .collect()
}
