//! Least squares in the estimable subspace. All score corrections use the
//! orthonormal design, then transform back to the original column units.
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub enum Errors<'a> {
    Classical,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1(&'a [u64]),
    Crv2(&'a [u64]),
    Crv3(&'a [u64]),
    /// Bartlett weights, row order defines time, no small-sample multiplier.
    Hac(usize),
    /// IID pairs bootstrap. Reject resamples losing rank.
    Bootstrap {
        draws: usize,
        seed: u64,
    },
}
#[derive(Debug)]
pub struct Fit {
    pub coefficients: Vector,
    pub covariance: Matrix,
    pub rank: usize,
    pub residual_df: usize,
    pub rss: f64,
    pub max_leverage: f64,
}
pub(super) struct Basis {
    pub q: Matrix,
    pub map: Matrix,
}
impl Basis {
    pub fn new(x: &Matrix) -> Result<Self> {
        check(
            !x.is_empty() && x.iter().all(|v| v.is_finite()),
            "invalid design",
        )?;
        let (n, p) = x.shape();
        let mut a = x.clone();
        let mut scales = Vec::with_capacity(p);
        for mut col in a.column_iter_mut() {
            let scale = col.amax();
            scales.push(if scale > 0. { scale } else { 1. });
            if scale > 0. {
                col /= scale;
            }
        }
        let svd = a
            .try_svd(true, true, f64::EPSILON * 5., 1000)
            .ok_or("SVD did not converge")?;
        let s = svd.singular_values;
        let tol = f64::EPSILON * n.max(p) as f64 * s[0];
        let rank = s.iter().take_while(|&&v| v > tol).count();
        check(rank > 0 && rank < n, "need positive rank and residual df")?;
        let v = svd.v_t.unwrap();
        let map = Matrix::from_fn(p, rank, |i, j| v[(j, i)] / s[j] / scales[i]);
        check(map.iter().all(|v| v.is_finite()), "unstable design scale")?;
        Ok(Self {
            q: svd.u.unwrap().columns(0, rank).into_owned(),
            map,
        })
    }
}

fn cluster(q: &Matrix, e: &Vector, ids: &[u64], power: f64) -> Result<Matrix> {
    let (n, k) = q.shape();
    check(ids.len() == n, "cluster length mismatch")?;
    let mut groups = BTreeMap::<_, Vec<usize>>::new();
    for (i, g) in ids.iter().enumerate() {
        groups.entry(g).or_default().push(i)
    }
    let g = groups.len() as f64;
    check(g >= 2., "need at least two clusters")?;
    let mut meat = Matrix::zeros(k, k);
    let mut score = Vector::zeros(k);
    let mut row = Vector::zeros(k);
    let mut gram = Matrix::zeros(k, k);
    for rows in groups.values() {
        score.fill(0.);
        gram.fill(0.);
        for &i in rows {
            for j in 0..k {
                row[j] = q[(i, j)];
            }
            score.axpy(e[i], &row, 1.);
            if power != 0. {
                gram.ger(1., &row, &row, 1.);
            }
        }
        // Qg' f(I - Qg Qg') = f(I - Qg' Qg) Qg'. Avoid a cluster-sized inverse.
        if power != 0. {
            let eig = gram.clone().symmetric_eigen();
            let mut v = eig.eigenvectors.tr_mul(&score);
            for (a, &h) in v.iter_mut().zip(&eig.eigenvalues) {
                check(1. - h > 1e-12, "singular cluster leverage")?;
                *a /= (1. - h).powf(power);
            }
            score = eig.eigenvectors * v;
        }
        meat.ger(1., &score, &score, 1.);
    }
    Ok(meat
        * if power == 0. {
            g / (g - 1.) * (n - 1) as f64 / (n - k) as f64
        } else if power == 1. {
            (g - 1.) / g
        } else {
            1.
        })
}

fn bootstrap(q: &Matrix, y: &Vector, draws: usize, seed: u64) -> Result<Matrix> {
    check(draws >= 2, "need two bootstrap draws")?;
    let (n, k) = q.shape();
    let mut r = StdRng::seed_from_u64(seed);
    let mut mean = Vector::zeros(k);
    let mut cov = Matrix::zeros(k, k);
    let mut x = q.clone();
    let mut z = y.clone();
    for b in 1..=draws {
        for i in 0..n {
            let j = r.random_range(0..n);
            x.row_mut(i).copy_from(&q.row(j));
            z[i] = y[j];
        }
        let basis = Basis::new(&x)?;
        check(basis.q.ncols() == k, "bootstrap sample lost rank")?;
        let d = basis.map * basis.q.tr_mul(&z) - &mean;
        mean += &d / (b as f64);
        cov.ger((b - 1) as f64 / b as f64, &d, &d, 1.);
    }
    Ok(cov / (draws - 1) as f64)
}

/// Include any desired intercept in X. Aliases use the minimum norm in scaled coordinates.
pub fn ols(x: &Matrix, y: &Vector, errors: Errors<'_>) -> Result<Fit> {
    check(
        x.nrows() == y.len() && y.iter().all(|v| v.is_finite()),
        "invalid response",
    )?;
    let Basis { q, map } = Basis::new(x)?;
    let (n, k) = q.shape();
    let theta = q.tr_mul(y);
    let e = y - &q * &theta;
    let rss = e.norm_squared();
    let leverage = Vector::from_fn(n, |i, _| q.row(i).norm_squared());
    let meat = match errors {
        Errors::Classical => Matrix::identity(k, k) * (rss / (n - k) as f64),
        Errors::Crv1(ids) => cluster(&q, &e, ids, 0.)?,
        Errors::Crv2(ids) => cluster(&q, &e, ids, 0.5)?,
        Errors::Crv3(ids) => cluster(&q, &e, ids, 1.)?,
        Errors::Bootstrap { draws, seed } => bootstrap(&q, y, draws, seed)?,
        other => {
            let mut scores = q;
            for i in 0..n {
                let mut weight = e[i];
                if matches!(other, Errors::Hc2 | Errors::Hc3) {
                    let d = 1. - leverage[i];
                    check(d > 1e-12, "unit leverage")?;
                    weight /= if matches!(other, Errors::Hc2) {
                        d.sqrt()
                    } else {
                        d
                    };
                }
                scores.row_mut(i).scale_mut(weight);
            }
            let mut s = scores.tr_mul(&scores);
            if matches!(other, Errors::Hc1) {
                s *= n as f64 / (n - k) as f64;
            }
            if let Errors::Hac(lags) = other {
                check(lags < n, "invalid HAC bandwidth")?;
                for lag in 1..=lags {
                    let cross = scores.rows(lag, n - lag).tr_mul(&scores.rows(0, n - lag));
                    s += (&cross + cross.transpose()) * (1. - lag as f64 / (lags as f64 + 1.));
                }
            }
            s
        }
    };
    let coefficients = &map * theta;
    let covariance = &map * meat * map.transpose();
    check(
        rss.is_finite()
            && coefficients
                .iter()
                .chain(covariance.iter())
                .all(|v| v.is_finite()),
        "OLS overflow",
    )?;
    Ok(Fit {
        coefficients,
        covariance,
        rank: k,
        residual_df: n - k,
        rss,
        max_leverage: leverage.max(),
    })
}
