use super::*;
use rand::seq::SliceRandom;
use rand_distr::Gamma;
#[derive(Clone, Copy, Debug)]
pub enum Method {
    Regression,
    Pmm(usize),
    Logistic,
    Discriminant,
}
#[derive(Clone, Copy, Debug)]
pub enum Schedule {
    Monotone,
    Fcs { burn: usize, thin: usize },
}

fn linear(
    x: &Matrix,
    y: &Vector,
    z: &Matrix,
    donors: Option<usize>,
    r: &mut StdRng,
) -> Result<Vector> {
    let (n, p) = x.shape();
    check(n > p, "insufficient regression observations")?;
    let qr = x.clone().qr();
    let upper = qr.r();
    let tolerance = f64::EPSILON * n as f64 * upper.amax();
    check(
        upper.diagonal().iter().all(|v| v.abs() > tolerance),
        "rank deficient regression",
    )?;
    let mut qty = y.clone();
    qr.q_tr_mul(&mut qty);
    let beta = upper
        .solve_upper_triangular(&qty.rows(0, p))
        .ok_or("singular regression")?;
    let sigma = (qty.rows(p, n - p).norm_squared() / chi(n - p, r)).sqrt();
    let b = &beta + upper.solve_upper_triangular(&noise(p, r)).unwrap() * sigma;
    let mut prediction = z * b;
    check(
        prediction.iter().all(|v| v.is_finite()),
        "regression overflow",
    )?;
    if let Some(k) = donors {
        check(k > 0 && k <= n, "invalid donor count")?;
        let fitted = x * beta;
        let mut order: Vec<_> = (0..n).collect();
        order.shuffle(r);
        order.sort_by(|&a, &b| fitted[a].total_cmp(&fitted[b]));
        for t in prediction.iter_mut() {
            let mut hi = order.partition_point(|&i| fitted[i] < *t);
            let mut lo = hi;
            // A uniform rank among k nearest type-1 matches.
            for _ in 0..k {
                let left = if lo == 0 {
                    false
                } else if hi == n {
                    true
                } else {
                    let a = (*t - fitted[order[lo - 1]]).abs();
                    let b = (fitted[order[hi]] - *t).abs();
                    a < b || (a == b && r.random())
                };
                if left {
                    lo -= 1;
                } else {
                    hi += 1;
                }
            }
            let i = r.random_range(lo..hi);
            *t = y[order[i]];
        }
    } else {
        for t in prediction.iter_mut() {
            *t += sigma * r.sample::<f64, _>(StandardNormal);
        }
    }
    Ok(prediction)
}
fn logistic(x: &Matrix, y: &Vector, z: &Matrix, r: &mut StdRng) -> Result<Vector> {
    check(
        y.iter().all(|&v| v == 0. || v == 1.),
        "logistic requires 0/1",
    )?;
    let p = x.ncols();
    let mut b = Vector::zeros(p);
    let objective = |b: &Vector| {
        let eta = x * b;
        eta.iter()
            .zip(y)
            .map(|(&t, &v)| t.max(0.) - v * t + (-t.abs()).exp().ln_1p())
            .sum::<f64>()
            + 0.005 * b.norm_squared()
    };
    for _ in 0..100 {
        let mut prob = x * &b;
        let mut weighted = x.clone();
        for (i, t) in prob.iter_mut().enumerate() {
            *t = 1. / (1. + (-*t).exp());
            weighted.row_mut(i).scale_mut(*t * (1. - *t));
        }
        let h = x.transpose() * weighted + Matrix::identity(p, p) * 0.01;
        let c = h.cholesky().ok_or("invalid logistic information")?;
        let step = c.solve(&(x.transpose() * (y - prob) - 0.01 * &b));
        if step.amax() < 1e-8 * (1. + b.amax()) {
            b += c
                .l()
                .transpose()
                .solve_upper_triangular(&noise(p, r))
                .ok_or("singular logistic information")?;
            let mut eta = z * b;
            for t in eta.iter_mut() {
                *t = f64::from(r.random::<f64>() < 1. / (1. + (-*t).exp()));
            }
            return Ok(eta);
        }
        let start = objective(&b);
        let mut f = 1.;
        while objective(&(&b + f * &step)) > start && f > 1e-10 {
            f *= 0.5;
        }
        b += step * f;
    }
    Err("logistic fit did not converge")
}
fn discriminant(x: &Matrix, y: &Vector, z: &Matrix, r: &mut StdRng) -> Result<Vector> {
    let p = x.ncols() - 1;
    let mut labels: Vec<_> = y.iter().map(|v| v + 0.).collect();
    labels.sort_by(f64::total_cmp);
    labels.dedup();
    let k = labels.len();
    check(k >= 2, "need multiple discriminant classes")?;
    let mut counts = vec![0usize; k];
    let mut centers = Matrix::zeros(p, k);
    let class: Vec<_> = y
        .iter()
        .map(|v| labels.binary_search_by(|a| a.total_cmp(&(v + 0.))).unwrap())
        .collect();
    for (i, &a) in class.iter().enumerate() {
        counts[a] += 1;
        for j in 0..p {
            centers[(j, a)] += x[(i, j + 1)];
        }
    }
    for (a, &n) in counts.iter().enumerate() {
        centers.column_mut(a).scale_mut(1. / n as f64);
    }
    let mut offset = Vector::zeros(k);
    if p > 0 {
        let residual = Matrix::from_fn(x.nrows(), p, |i, j| x[(i, j + 1)] - centers[(j, class[i])]);
        let cov = normal::inverse_wishart(&(residual.transpose() * residual), x.nrows() - k, r)?;
        let decomposition = cov.cholesky().ok_or("singular discriminant covariance")?;
        let l = decomposition.l();
        for (a, &n) in counts.iter().enumerate() {
            let mu = centers.column(a) + &l * noise(p, r) / (n as f64).sqrt();
            let w = decomposition.solve(&mu);
            offset[a] = -0.5 * mu.dot(&w);
            centers.set_column(a, &w);
        }
    }
    for (a, &n) in counts.iter().enumerate() {
        offset[a] += r
            .sample::<f64, _>(Gamma::new(n as f64 + 1., 1.).unwrap())
            .ln();
    }
    let mut scores = offset.clone();
    let mut result = Vector::zeros(z.nrows());
    for i in 0..z.nrows() {
        scores.copy_from(&offset);
        for a in 0..k {
            for j in 0..p {
                scores[a] += centers[(j, a)] * z[(i, j + 1)];
            }
        }
        check(
            scores.iter().all(|v| v.is_finite()),
            "discriminant overflow",
        )?;
        let top = scores.max();
        scores.apply(|v| *v = (*v - top).exp());
        let mut u = r.random::<f64>() * scores.sum();
        let mut a = 0;
        while a + 1 < k && u >= scores[a] {
            u -= scores[a];
            a += 1;
        }
        result[i] = labels[a];
    }
    Ok(result)
}
/// Columns are visited left to right. FCS uses all other columns, monotone uses earlier ones.
pub fn chained(
    data: &Matrix,
    methods: &[Method],
    schedule: Schedule,
    m: usize,
    seed: u64,
) -> Result<Vec<Matrix>> {
    valid(data)?;
    let (n, p) = data.shape();
    check(
        methods.len() == p && m > 0,
        "invalid method count or imputations",
    )?;
    let (burn, thin) = match schedule {
        Schedule::Monotone => {
            for i in 0..n {
                for j in 1..p {
                    check(
                        !data[(i, j - 1)].is_nan() || data[(i, j)].is_nan(),
                        "nonmonotone missingness",
                    )?;
                }
            }
            (0, 1)
        }
        Schedule::Fcs { burn, thin } => {
            check(thin > 0, "zero thinning")?;
            (burn, thin)
        }
    };
    let mut r = StdRng::seed_from_u64(seed);
    let mut d = data.clone();
    let mut plans = Vec::new();
    for j in 0..p {
        let (obs, mis): (Vec<_>, Vec<_>) = (0..n).partition(|&i| data[(i, j)].is_finite());
        check(!obs.is_empty(), "entire column missing")?;
        if mis.is_empty() {
            continue;
        }
        for &i in &mis {
            d[(i, j)] = data[(obs[r.random_range(0..obs.len())], j)];
        }
        let cols: Vec<_> = (0..p)
            .filter(|&a| a < j || (a > j && matches!(schedule, Schedule::Fcs { .. })))
            .collect();
        let y = Vector::from_iterator(obs.len(), obs.iter().map(|&i| data[(i, j)]));
        plans.push((j, obs, mis, cols, y));
    }
    let mut out = Vec::new();
    for iter in 0..=m {
        for _ in 0..if iter == 0 { burn } else { thin } {
            for (j, obs, mis, cols, y) in &plans {
                let design = |rows: &[usize]| {
                    Matrix::from_fn(rows.len(), cols.len() + 1, |i, a| {
                        if a == 0 {
                            1.
                        } else {
                            d[(rows[i], cols[a - 1])]
                        }
                    })
                };
                let x = design(obs);
                let z = design(mis);
                let pred = match methods[*j] {
                    Method::Regression => linear(&x, y, &z, None, &mut r)?,
                    Method::Pmm(k) => linear(&x, y, &z, Some(k), &mut r)?,
                    Method::Logistic => logistic(&x, y, &z, &mut r)?,
                    Method::Discriminant => discriminant(&x, y, &z, &mut r)?,
                };
                for (&i, &v) in mis.iter().zip(&pred) {
                    check(v.is_finite(), "nonfinite prediction")?;
                    d[(i, *j)] = v;
                }
            }
        }
        if iter > 0 {
            out.push(d.clone());
        }
    }
    Ok(out)
}
