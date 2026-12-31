//! In-process panel benchmark and shared input preparation.
use multimp_core::*;
use std::{
    env,
    fs::File,
    hint::black_box,
    io::{BufReader, BufWriter, Read, Write},
    time::Instant,
};

const M: usize = 16;
fn main() {
    let args: Vec<_> = env::args().collect();
    if args[1] == "prepare" {
        let x = read_csv(BufReader::new(File::open(&args[2]).unwrap()), &[]).unwrap();
        let draws = chained(
            &x,
            &[Method::Regression, Method::Pmm(5)],
            Schedule::Monotone,
            M,
            314159,
        )
        .unwrap();
        let mut out = BufWriter::new(File::create(&args[3]).unwrap());
        for i in 0..x.nrows() {
            for d in &draws {
                out.write_all(&d[(i, 1)].to_le_bytes()).unwrap();
            }
        }
        out.flush().unwrap();
        return;
    }
    let n = args[1].parse().unwrap();
    let series: usize = args[2].parse().unwrap();
    let mut input = BufReader::new(File::open(&args[3]).unwrap());
    let mut x = vec![[0.; M]; n * series];
    for row in &mut x {
        for v in row {
            let mut bytes = [0; 8];
            input.read_exact(&mut bytes).unwrap();
            *v = f64::from_le_bytes(bytes);
        }
    }
    let workers = args[5].parse().unwrap();
    let mut out = vec![Moments::default(); (n - 20) * series];
    for i in 0..12 {
        let start = Instant::now();
        rolling_pool(black_box(&x), n, 21, workers, black_box(&mut out)).unwrap();
        black_box(&out);
        let ms = start.elapsed().as_secs_f64() * 1000.;
        if i >= 3 {
            println!("{ms}");
        }
    }
    let mut file = BufWriter::new(File::create(&args[4]).unwrap());
    for v in out {
        for a in [v.mean, v.within, v.between, v.total] {
            file.write_all(&a.to_le_bytes()).unwrap();
        }
    }
    file.flush().unwrap();
}
