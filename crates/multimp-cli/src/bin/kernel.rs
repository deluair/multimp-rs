use multimp_core::*;
use std::{hint::black_box, time::Instant};
fn main() {
    let n = 32768;
    let m = 64;
    let q: Vec<_> = (0..m * n)
        .map(|i| ((i * 17 + i / 73) % 1024) as f64 / 256.)
        .collect();
    let u: Vec<_> = (0..m * n)
        .map(|i| ((i * 31 + i / 113) % 512 + 1) as f64 / 512.)
        .collect();
    let mut out = vec![Moments::default(); n];
    for i in 0..12 {
        let start = Instant::now();
        pool_batch(black_box(&q), black_box(&u), m, black_box(&mut out)).unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        if i >= 3 {
            println!("{elapsed}");
        }
    }
    for f in [
        |v: &Moments| v.mean,
        |v: &Moments| v.within,
        |v: &Moments| v.between,
        |v: &Moments| v.total,
    ] {
        println!("{}", out.iter().map(f).sum::<f64>());
    }
    let b = pool(&q[..m], &u[..m], Some(37.)).unwrap();
    println!("{} {} {}", b.df, b.fmi, b.p_value);
    let estimates: Vec<_> = q[..2 * m]
        .chunks(2)
        .map(Vector::from_column_slice)
        .collect();
    let cov: Vec<_> = u[..2 * m]
        .chunks(2)
        .map(|v| Matrix::from_diagonal(&Vector::from_column_slice(v)))
        .collect();
    let w = wald(&estimates, &cov, &Matrix::identity(2, 2), &Vector::zeros(2)).unwrap();
    println!("{} {}", w.statistic, w.p_value);
}
