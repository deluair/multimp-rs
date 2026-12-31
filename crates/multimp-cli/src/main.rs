use multimp_core::*;
use std::{
    env,
    io::{self, BufRead},
};
fn run() -> std::result::Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let usage = "usage: multimp-cli pool [df] | mcmc M seed burn thin | monotone M seed methods | fcs M seed burn thin methods; numeric CSV on stdin";
    let arg = |i: usize| args.get(i).map(String::as_str).ok_or(usage);
    let number = |i| arg(i)?.parse::<usize>().map_err(|_| "invalid integer");
    let op = arg(0)?;
    if op == "--help" {
        println!("{usage}");
        return Ok(());
    }
    let mut values = Vec::new();
    let mut cols = None;
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let start = values.len();
        for field in line.split(',') {
            values.push(match field.trim() {
                "" | "NA" => f64::NAN,
                s => s.parse().map_err(|_| "invalid number")?,
            });
        }
        let n = values.len() - start;
        if cols.replace(n).is_some_and(|c| c != n) {
            return Err("ragged input".into());
        }
    }
    let p = cols.ok_or("empty input")?;
    let data = Matrix::from_row_slice(values.len() / p, p, &values);
    if op == "pool" && p == 2 && args.len() <= 2 {
        let df = args
            .get(1)
            .map(|s| s.parse())
            .transpose()
            .map_err(|_| "invalid df")?;
        let b = pool(data.column(0).as_slice(), data.column(1).as_slice(), df)?;
        let v = b.moments;
        println!("estimate,within,between,total,df,lambda,fmi,p_value");
        println!(
            "{},{},{},{},{},{},{},{}",
            v.mean, v.within, v.between, v.total, b.df, b.lambda, b.fmi, b.p_value
        );
        return Ok(());
    }
    let m = number(1)?;
    let seed = arg(2)?.parse().map_err(|_| "invalid seed")?;
    let output = match (op, args.len()) {
        ("mcmc", 5) => mcmc(&data, m, number(3)?, number(4)?, seed)?,
        ("monotone", 4) | ("fcs", 6) => {
            let schedule = if op == "fcs" {
                Schedule::Fcs {
                    burn: number(3)?,
                    thin: number(4)?,
                }
            } else {
                Schedule::Monotone
            };
            let methods = args
                .last()
                .unwrap()
                .split(',')
                .map(|s| match s {
                    "reg" => Ok(Method::Regression),
                    "logit" => Ok(Method::Logistic),
                    "lda" => Ok(Method::Discriminant),
                    _ => s
                        .strip_prefix("pmm:")
                        .and_then(|k| k.parse().ok())
                        .map(Method::Pmm)
                        .ok_or("expected reg, logit, lda or pmm:k"),
                })
                .collect::<Result<Vec<_>>>()?;
            chained(&data, &methods, schedule, m, seed)?
        }
        _ => return Err(usage.into()),
    };
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    use io::Write;
    for (a, x) in output.iter().enumerate() {
        for row in x.row_iter() {
            write!(stdout, "{}", a + 1).map_err(|e| e.to_string())?;
            for v in row.iter() {
                write!(stdout, ",{v}").map_err(|e| e.to_string())?;
            }
            writeln!(stdout).map_err(|e| e.to_string())?;
        }
    }
    stdout.flush().map_err(|e| e.to_string())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
