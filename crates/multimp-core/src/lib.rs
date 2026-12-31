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
