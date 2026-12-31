//! Multiple imputation for dense numeric matrices. NaN denotes missingness.
use nalgebra::{DMatrix, DVector};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{ChiSquared, StandardNormal};
pub type Matrix = DMatrix<f64>;
pub type Vector = DVector<f64>;
pub type Result<T> = std::result::Result<T, &'static str>;
mod chained;
mod normal;
mod pool;
pub use chained::*;
pub use normal::*;
pub use pool::*;

fn check(ok: bool, msg: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(msg) }
}
fn valid(x: &Matrix) -> Result<()> {
    check(
        !x.is_empty() && x.iter().all(|v| !v.is_infinite()),
        "empty matrix or infinite entry",
    )
}
fn factor(s: &Matrix) -> Result<Matrix> {
    check(
        s.is_square()
            && !s.is_empty()
            && s.iter().all(|v| v.is_finite())
            && (s - s.transpose()).amax() <= 1e-10 * s.amax(),
        "expected symmetric finite covariance",
    )?;
    s.clone()
        .cholesky()
        .map(|c| c.l())
        .ok_or("matrix is not positive definite")
}
fn chi(n: usize, r: &mut StdRng) -> f64 {
    r.sample(ChiSquared::new(n as f64).unwrap())
}
fn noise(n: usize, r: &mut StdRng) -> Vector {
    Vector::from_fn(n, |_, _| r.sample(StandardNormal))
}

mod input;
pub use input::*;
mod regression;
pub use regression::*;

/// Classical split R-hat for equal-length scalar traces, one column per chain.
/// Drops the middle draw for odd lengths. Constant traces have undefined R-hat.
pub fn split_rhat(traces: &Matrix) -> Result<f64> {
    let n = traces.nrows() / 2;
    check(
        n >= 2 && traces.ncols() >= 2 && traces.iter().all(|x| x.is_finite()),
        "need two finite chains with four draws each",
    )?;
    let mut centers = Vec::new();
    let mut rss = 0.;
    for col in traces.column_iter() {
        for start in [0, traces.nrows() - n] {
            let v = col.rows(start, n);
            let mean = v.mean();
            centers.push(mean);
            rss += v.iter().map(|a| (a - mean).powi(2)).sum::<f64>();
        }
    }
    let k = centers.len() as f64;
    let within = rss / k / (n - 1) as f64;
    let grand = centers.iter().sum::<f64>() / k;
    let between = centers.iter().map(|a| (a - grand).powi(2)).sum::<f64>() / (k - 1.);
    let value = (1. - 1. / n as f64 + between / within).sqrt();
    check(
        within.is_finite() && value.is_finite(),
        "degenerate chain variance",
    )?;
    Ok(value)
}
