use super::*;
use std::collections::BTreeMap;
#[derive(Clone, Debug)]
pub struct Gaussian {
    pub mean: Vector,
    pub covariance: Matrix,
}
impl Gaussian {
    fn validate(&self, p: usize) -> Result<()> {
        check(
            self.mean.len() == p
                && self.mean.iter().all(|v| v.is_finite())
                && self.covariance.shape() == (p, p),
            "invalid Gaussian dimensions or mean",
        )?;
        factor(&self.covariance)?;
        Ok(())
    }
}
pub(super) fn inverse_wishart(scale: &Matrix, df: usize, r: &mut StdRng) -> Result<Matrix> {
    let p = scale.nrows();
    check(df >= p, "insufficient covariance degrees of freedom")?;
    let l = factor(scale)?;
    let a = Matrix::from_fn(p, p, |i, j| {
        if i == j {
            chi(df - i, r).sqrt()
        } else if i > j {
            r.sample(StandardNormal)
        } else {
            0.
        }
    });
    let b = a
        .solve_lower_triangular(&l.transpose())
        .ok_or("singular Bartlett factor")?;
    Ok(b.transpose() * b)
}
fn patterns(x: &Matrix) -> BTreeMap<Vec<bool>, Vec<usize>> {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    let mut mask = vec![false; x.ncols()];
    for i in 0..x.nrows() {
        for (j, m) in mask.iter_mut().enumerate() {
            *m = x[(i, j)].is_nan();
        }
        if mask.contains(&true) {
            groups.entry(mask.clone()).or_default().push(i);
        }
    }
    groups
}
// Permuting observed visits first permits conditioning and simulation with one factor.
fn draw(x: &mut Matrix, rows: &[usize], mask: &[bool], g: &Gaussian, r: &mut StdRng) -> Result<()> {
    let mut idx: Vec<_> = (0..mask.len()).collect();
    idx.sort_unstable_by_key(|&j| mask[j]);
    let k = idx.partition_point(|&j| !mask[j]);
    let l = factor(&g.covariance.select_rows(&idx).select_columns(&idx))?;
    let mut z = Vector::zeros(mask.len());
    for &i in rows {
        for (a, &j) in idx.iter().enumerate() {
            let mut y = g.mean[j];
            for b in 0..a {
                y += l[(a, b)] * z[b];
            }
            if a < k {
                z[a] = (x[(i, j)] - y) / l[(a, a)];
            } else {
                z[a] = r.sample(StandardNormal);
                x[(i, j)] = y + l[(a, a)] * z[a];
                check(x[(i, j)].is_finite(), "nonfinite normal draw")?;
            }
        }
    }
    Ok(())
}
/// Joint normal data augmentation with prior proportional to |Sigma|^(-(p+1)/2).
pub fn mcmc(data: &Matrix, m: usize, burn: usize, thin: usize, seed: u64) -> Result<Vec<Matrix>> {
    augment(data, m, burn, thin, seed, |x, _| x.clone())
}
/// Retain parameter draws from the same chain for use in reference_based.
pub fn posterior(
    data: &Matrix,
    m: usize,
    burn: usize,
    thin: usize,
    seed: u64,
) -> Result<Vec<Gaussian>> {
    augment(data, m, burn, thin, seed, |_, g| g)
}
fn augment<T>(
    data: &Matrix,
    m: usize,
    burn: usize,
    thin: usize,
    seed: u64,
    retain: impl Fn(&Matrix, Gaussian) -> T,
) -> Result<Vec<T>> {
    valid(data)?;
    let (n, p) = data.shape();
    check(
        n > p && m > 0 && thin > 0,
        "need n>p, positive imputations and thinning",
    )?;
    let mut r = StdRng::seed_from_u64(seed);
    let mut x = data.clone();
    let groups = patterns(data);
    for j in 0..p {
        let mut v = Vec::new();
        for &y in data.column(j).iter() {
            if y.is_finite() {
                v.push(y);
            }
        }
        check(v.len() > 1, "too few observed values")?;
        check(v.iter().any(|&a| a != v[0]), "constant observed column")?;
        for k in 0..j {
            check(
                (0..n)
                    .filter(|&i| data[(i, j)].is_finite() && data[(i, k)].is_finite())
                    .take(2)
                    .count()
                    == 2,
                "insufficient jointly observed values",
            )?;
        }
        for a in x.column_mut(j).iter_mut() {
            if a.is_nan() {
                *a = v[r.random_range(0..v.len())];
            }
        }
    }
    let mut centered = x.clone();
    let mut out = Vec::new();
    for iter in 0..=m {
        for step in 0..if iter == 0 { burn } else { thin } {
            let mu = x.row_mean().transpose();
            for j in 0..p {
                for i in 0..n {
                    centered[(i, j)] = x[(i, j)] - mu[j];
                }
            }
            let covariance = inverse_wishart(&(centered.transpose() * &centered), n - 1, &mut r)?;
            let mean = mu + factor(&covariance)? * noise(p, &mut r) / (n as f64).sqrt();
            let g = Gaussian { mean, covariance };
            for (mask, rows) in &groups {
                draw(&mut x, rows, mask, &g, &mut r)?;
            }
            if iter > 0 && step + 1 == thin {
                out.push(retain(&x, g));
            }
        }
    }
    Ok(out)
}
#[derive(Clone, Copy, Debug)]
pub enum Strategy {
    JumpToReference,
    CopyReference,
    CopyIncrements,
}
/// Hybrid distribution for k pre-event visits. Copy the reference conditional
/// regression and innovation covariance, retaining the assigned history for J2R/CIR.
pub fn hybrid(
    active: &Gaussian,
    reference: &Gaussian,
    k: usize,
    method: Strategy,
) -> Result<Gaussian> {
    let p = active.mean.len();
    active.validate(p)?;
    reference.validate(p)?;
    check(k <= p, "invalid switch visit")?;
    if k == p {
        return Ok(active.clone());
    }
    if k == 0 || matches!(method, Strategy::CopyReference) {
        return Ok(reference.clone());
    }
    let mut mean = active.mean.clone();
    let shift = if matches!(method, Strategy::CopyIncrements) {
        active.mean[k - 1] - reference.mean[k - 1]
    } else {
        0.
    };
    for j in k..p {
        mean[j] = reference.mean[j] + shift;
    }
    let mut l = factor(&reference.covariance)?;
    let a = factor(&active.covariance)?;
    // L21_ref L11_ref^-1 L11_active
    let transform = l
        .view((0, 0), (k, k))
        .solve_lower_triangular(&a.view((0, 0), (k, k)))
        .ok_or("singular history")?;
    let cross = l.view((k, 0), (p - k, k)) * transform;
    l.view_mut((k, 0), (p - k, k)).copy_from(&cross);
    l.view_mut((0, 0), (k, k))
        .copy_from(&a.view((0, 0), (k, k)));
    let g = Gaussian {
        mean,
        covariance: &l * l.transpose(),
    };
    g.validate(p)?;
    Ok(g)
}
/// One pair of (active, reference) parameter draws per imputation. None denotes control.
pub fn reference_based(
    data: &Matrix,
    switch: &[Option<usize>],
    models: &[(Gaussian, Gaussian)],
    method: Strategy,
    seed: u64,
) -> Result<Vec<Matrix>> {
    valid(data)?;
    let p = data.ncols();
    check(
        switch.len() == data.nrows()
            && !models.is_empty()
            && switch.iter().flatten().all(|&k| k <= p),
        "invalid switches or missing models",
    )?;
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for (mask, rows) in patterns(data) {
        for i in rows {
            groups.entry((switch[i], mask.clone())).or_default().push(i);
        }
    }
    let mut r = StdRng::seed_from_u64(seed);
    models
        .iter()
        .map(|(a, b)| {
            a.validate(p)?;
            b.validate(p)?;
            let mut x = data.clone();
            let mut hybrids = BTreeMap::new();
            for ((k, mask), rows) in &groups {
                let mut post = mask.clone();
                if let Some(k) = *k {
                    // Impute intermittent history under active MAR before switching.
                    let mut pre = mask.clone();
                    pre[k..].fill(false);
                    if pre.contains(&true) {
                        let g = Gaussian {
                            mean: a.mean.rows(0, k).into_owned(),
                            covariance: a.covariance.view((0, 0), (k, k)).into_owned(),
                        };
                        draw(&mut x, rows, &pre[..k], &g, &mut r)?;
                    }
                    post[..k].fill(false);
                    if post.contains(&true) {
                        if let std::collections::btree_map::Entry::Vacant(slot) = hybrids.entry(k) {
                            slot.insert(hybrid(a, b, k, method)?);
                        }
                        draw(&mut x, rows, &post, &hybrids[&k], &mut r)?;
                    }
                } else {
                    draw(&mut x, rows, &post, b, &mut r)?;
                }
            }
            Ok(x)
        })
        .collect()
}
