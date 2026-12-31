use multimp_core::*;

fn preserved(x: &Matrix, d: &Matrix) {
    assert_eq!(x.shape(), d.shape());
    for (a, b) in x.iter().zip(d) {
        assert!(b.is_finite() && (a.is_nan() || a == b));
    }
}

#[test]
fn pooled_limits_and_rejections() {
    let a = pool(&[1., 1.], &[1., 1.], None).unwrap();
    assert_eq!(a.fmi, 0.);
    assert!(a.df.is_infinite());
    let b = pool(&[1., 3.], &[1., 1.], Some(5.)).unwrap();
    assert_eq!(b.moments.total, 4.);
    assert_eq!(b.lambda, 0.75);
    assert!((b.df - 1. / (9. / 16. + 16. / 15.)).abs() < 1e-14);
    assert!(pool(&[1.], &[1.], None).is_err());
    assert!(pool(&[1., 2.], &[-1., 2.], None).is_err());
    assert!(pool(&[1., 2.], &[f64::NAN, 2.], None).is_err());
    let q = [Vector::zeros(2), Vector::zeros(2)];
    let u = vec![Matrix::identity(2, 2); 2];
    assert!(wald(&q, &u, &Matrix::zeros(1, 2), &Vector::zeros(1)).is_err());
}

#[test]
fn delta_is_arm_specific_and_non_cumulative() {
    let original = Matrix::from_column_slice(3, 1, &[1., f64::NAN, f64::NAN]);
    let data = vec![Matrix::from_column_slice(3, 1, &[1., 2., 3.]); 2];
    let grid = tipping_grid(
        &data,
        &original,
        &[false, false, true],
        0,
        &[[1., 2.], [0., 0.], [-1., 0.]],
        None,
        |x| Ok((x[(2, 0)] - x[(1, 0)], 1.)),
    )
    .unwrap();
    assert_eq!(
        grid.iter().map(|a| a.moments.mean).collect::<Vec<_>>(),
        [2., 1., 2.]
    );
}

#[test]
fn monotone_models_and_support() {
    for method in [
        Method::Regression,
        Method::Pmm(3),
        Method::Logistic,
        Method::Discriminant,
    ] {
        let x = Matrix::from_fn(60, 2, |i, j| {
            if j == 0 {
                i as f64 / 60.
            } else if i >= 45 {
                f64::NAN
            } else if matches!(method, Method::Discriminant) {
                (i % 3) as f64
            } else {
                (i % 2) as f64
            }
        });
        let draws = chained(&x, &[Method::Regression, method], Schedule::Monotone, 8, 13).unwrap();
        assert_eq!(draws.len(), 8);
        for d in draws {
            preserved(&x, &d);
            if !matches!(method, Method::Regression) {
                assert!(
                    d.column(1)
                        .iter()
                        .all(|v| x.column(1).iter().any(|b| b == v))
                );
            }
        }
    }
}

#[test]
fn arbitrary_patterns_and_reproducibility() {
    let x = Matrix::from_fn(80, 3, |i, j| {
        if i % 7 == j {
            f64::NAN
        } else {
            ((i + 1) as f64 * (j + 1) as f64).sin()
        }
    });
    let methods = [Method::Pmm(5); 3];
    assert!(chained(&x, &methods, Schedule::Monotone, 1, 13).is_err());
    let fcs = || chained(&x, &methods, Schedule::Fcs { burn: 3, thin: 2 }, 4, 13).unwrap();
    let draws = fcs();
    assert_eq!(draws, fcs());
    assert_ne!(draws[0], draws[1]);
    for d in draws.iter().chain(&mcmc(&x, 4, 3, 2, 42).unwrap()) {
        preserved(&x, d);
    }
}

#[test]
fn reference_conditional_moments() {
    let a = Gaussian {
        mean: Vector::from_vec(vec![4., 8.]),
        covariance: Matrix::identity(2, 2) * 4.,
    };
    let b = Gaussian {
        mean: Vector::from_vec(vec![2., 3.]),
        covariance: Matrix::from_row_slice(2, 2, &[1., 0.5, 0.5, 1.]),
    };
    let n = 30000;
    let x = Matrix::from_fn(n, 2, |_, j| if j == 0 { 6. } else { f64::NAN });
    for (method, expected) in [
        (Strategy::JumpToReference, 4.),
        (Strategy::CopyReference, 5.),
        (Strategy::CopyIncrements, 6.),
    ] {
        let draws =
            reference_based(&x, &vec![Some(1); n], &[(a.clone(), b.clone())], method, 42).unwrap();
        preserved(&x, &draws[0]);
        let y = draws[0].column(1);
        assert!((y.mean() - expected).abs() < 0.03);
        assert!((y.variance() - 0.75).abs() < 0.03);
    }
}
#[test]
fn posterior_inverse_wishart_mean() {
    let x = Matrix::from_fn(30, 2, |i, j| {
        if j == 0 {
            (i % 5) as f64
        } else {
            (i % 5 + i % 6) as f64
        }
    });
    let centered = Matrix::from_fn(30, 2, |i, j| x[(i, j)] - x.column(j).mean());
    let expected = centered.transpose() * centered / 26.;
    let samples = posterior(&x, 10000, 0, 1, 51).unwrap();
    let actual = samples
        .iter()
        .fold(Matrix::zeros(2, 2), |s, g| s + &g.covariance)
        / samples.len() as f64;
    assert!((expected - actual).amax() < 0.1);
}

#[test]
fn intermittent_history_controls_and_no_switch() {
    let a = Gaussian {
        mean: Vector::from_vec(vec![2., 5., 7.]),
        covariance: Matrix::identity(3, 3),
    };
    let b = Gaussian {
        mean: Vector::zeros(3),
        covariance: Matrix::identity(3, 3),
    };
    let x = Matrix::from_row_slice(
        4,
        3,
        &[
            1.,
            f64::NAN,
            f64::NAN,
            2.,
            f64::NAN,
            5.,
            f64::NAN,
            3.,
            4.,
            1.,
            2.,
            f64::NAN,
        ],
    );
    let models = vec![(a, b); 2000];
    let draws = reference_based(
        &x,
        &[Some(2), None, Some(3), Some(0)],
        &models,
        Strategy::CopyReference,
        42,
    )
    .unwrap();
    let mut avg = Matrix::zeros(4, 3);
    for d in &draws {
        preserved(&x, d);
        avg += d;
    }
    avg /= draws.len() as f64;
    for (i, j, v) in [(0, 1, 5.), (0, 2, 0.), (1, 1, 0.), (2, 0, 2.), (3, 2, 0.)] {
        assert!((avg[(i, j)] - v).abs() < 0.1);
    }
}

#[test]
fn univariate_predictive_distribution() {
    // For observed integers 0..=9 the posterior predictive is t_9
    // with mean 4.5 and variance (82.5/9) * (11/10) * (9/7).
    let x = Matrix::from_fn(11, 1, |i, _| if i == 10 { f64::NAN } else { i as f64 });
    for samples in [
        mcmc(&x, 20000, 100, 2, 19).unwrap(),
        chained(&x, &[Method::Regression], Schedule::Monotone, 20000, 12).unwrap(),
    ] {
        let y = Vector::from_iterator(samples.len(), samples.iter().map(|d| d[(10, 0)]));
        assert!((y.mean() - 4.5).abs() < 0.12);
        assert!((y.variance() - 82.5 * 1.1 / 7.).abs() < 0.8);
    }
}
