use multimp_core::*;

#[test]
fn csv_json_projection() {
    let a = read_csv(
        &b"label,b,a\n\"quoted, value\",.Z,2\nx,3,NaN\ny,N/A,4\n"[..],
        &["a", "b"],
    )
    .unwrap();
    let b = read_json(
        &br#"[{"a":2,"b":null},{"b":"3","a":" NA "},{"a":4}]"#[..],
        &["a", "b"],
    )
    .unwrap();
    assert_eq!(a.shape(), (3, 2));
    for (&x, &y) in a.iter().zip(&b) {
        assert!(x == y || x.is_nan() && y.is_nan())
    }
    assert!(read_csv(&b"x,x\n3,2"[..], &["x"]).is_err());
    assert!(read_csv(&b"1,2\n3"[..], &[]).is_err());
    assert!(read_csv(&b"1,inf"[..], &[]).is_err());
    assert!(read_json(&br#"[{"v":1}]"#[..], &["x"]).is_err());
    assert!(read_json(&br#"[{"v":false}]"#[..], &["v"]).is_err());
}
#[test]
fn scaled_aliases_and_pmm_ties() {
    let mut d = Matrix::from_fn(30, 3, |i, j| [i as f64, 1e8 * i as f64, (i % 7) as f64][j]);
    let x = Matrix::from_fn(30, 3, |i, j| if j == 0 { 1. } else { d[(i, j - 1)] });
    let y = d.column(2).into_owned();
    let f = ols(&x, &y, Errors::Hc3).unwrap();
    let small = x.columns(0, 2).into_owned();
    let g = ols(&small, &y, Errors::Hc3).unwrap();
    assert_eq!((f.rank, f.residual_df), (2, 28));
    assert!((&x * f.coefficients - &small * g.coefficients).amax() < 1e-11);
    d[(20, 2)] = f64::NAN;
    let draws = chained(&d, &[Method::Regression; 3], Schedule::Monotone, 10, 8).unwrap();
    assert!(draws.iter().all(|a| a[(20, 2)].is_finite()));
    let tied = Matrix::from_column_slice(6, 1, &[1., 2., 3., 4., 5., f64::NAN]);
    let samples = chained(&tied, &[Method::Pmm(1)], Schedule::Monotone, 5000, 87).unwrap();
    let mut counts = [0; 5];
    for a in samples {
        counts[a[(5, 0)] as usize - 1] += 1
    }
    assert!(counts.iter().all(|&n| (850..1150).contains(&n)));
}
#[test]
fn leverage_and_bootstrap() {
    let x = Matrix::from_fn(30, 2, |i, j| if j == 0 { 1. } else { i as f64 });
    let y = Vector::from_fn(30, |i, _| (i as f64).sin());
    let boot = Errors::Bootstrap { draws: 80, seed: 9 };
    let cov = ols(&x, &y, boot).unwrap().covariance;
    assert_eq!(cov, ols(&x, &y, boot).unwrap().covariance);
    assert!(cov.determinant() > 0.);
    assert!(ols(&x, &y, Errors::Hac(30)).is_err());
    assert!(ols(&x, &y, Errors::Crv1(&[1; 30])).is_err());
    let mut z = x.clone();
    z.column_mut(1).fill(0.);
    z[(0, 1)] = 1.;
    let mut ids = [0; 30];
    ids[0] = 1;
    for kind in [
        Errors::Hc2,
        Errors::Hc3,
        Errors::Crv2(&ids),
        Errors::Crv3(&ids),
    ] {
        assert!(ols(&z, &y, kind).is_err());
    }
}
#[test]
fn repeated_estimates_and_chains() {
    let b = pool(&[0.1; 40], &[1.; 40], None).unwrap();
    assert_eq!(b.moments.between, 0.);
    assert_eq!(b.fmi, 0.);
    let mut traces = Matrix::from_fn(200, 3, |i, _| (i % 2) as f64);
    assert!((split_rhat(&traces).unwrap() - 0.99f64.sqrt()).abs() < 1e-12);
    traces.column_mut(2).add_scalar_mut(10.);
    assert!(split_rhat(&traces).unwrap() > 5.);
    assert!(split_rhat(&Matrix::zeros(10, 2)).is_err());
}
#[test]
fn rolling_matches_direct_and_parallel() {
    let n = 537;
    let x: Vec<[f64; 5]> = (0..n * 7)
        .map(|i| std::array::from_fn(|j| ((i + j * 3) as f64).sin()))
        .collect();
    let mut a = vec![Moments::default(); 7 * (n - 20)];
    let mut b = a.clone();
    rolling_pool(&x, n, 21, 1, &mut a).unwrap();
    rolling_pool(&x, n, 21, 4, &mut b).unwrap();
    for (i, rows) in x.chunks(n).flat_map(|s| s.windows(21)).enumerate() {
        let mut q = [0.; 5];
        let mut u = q;
        for j in 0..5 {
            q[j] = rows.iter().map(|r| r[j]).sum::<f64>() / 21.;
            u[j] = rows.iter().map(|r| (r[j] - q[j]).powi(2)).sum::<f64>() / 420.;
        }
        let expected = pool(&q, &u, None).unwrap().moments;
        assert_eq!(a[i].total, b[i].total);
        assert!((a[i].total - expected.total).abs() < 1e-13);
        assert!((a[i].mean - expected.mean).abs() < 1e-13);
    }
    assert!(rolling_pool(&x, n, 0, 1, &mut b).is_err());
}
#[test]
fn end_to_end_fed() {
    let data = read_csv(
        &include_bytes!("../../../data/fed_chgdel_quarterly.csv")[..],
        &["chg_total", "del_total", "del_cre"],
    )
    .unwrap();
    let draws = mcmc(&data, 10, 20, 2, 17).unwrap();
    let stats = pool_ols(&draws, Errors::Hac(4), Some(165.), |d| {
        let x = Matrix::from_fn(167, 2, |i, j| if j == 0 { 1. } else { d[(i, 1)] });
        Ok((x, d.column(2).into_owned()))
    })
    .unwrap();
    assert!(stats[1].moments.mean > 0. && stats[1].fmi > 0.);
    assert!(
        pool_ols(&draws, Errors::Hc0, None, |d| Ok((
            Matrix::from_element(167, 2, 1.),
            d.column(2).into_owned()
        )))
        .is_err()
    );
}
