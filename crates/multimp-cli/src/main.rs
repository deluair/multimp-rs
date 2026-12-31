mod sensitivity;
use multimp_core::*;
use std::{
    env,
    fs::File,
    io::{self, BufReader},
};
fn run() -> std::result::Result<(), String> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    let usage = "usage: multimp-cli pool [df] | mnar M seed burn thin j2r|cr|cir control:active,... | wald K | mcmc M seed burn thin | monotone M seed methods | fcs M seed burn thin methods | ols classical|hc0..hc3|crv1..crv3|hac:L|boot:B:seed ; append --csv FILE columns or --json FILE columns, default headerless CSV stdin";
    let source = if let Some(i) = args.iter().position(|s| s == "--csv" || s == "--json") {
        let tail = args.split_off(i);
        if tail.len() != 3 {
            return Err(usage.into());
        }
        Some(tail)
    } else {
        None
    };
    let arg = |i: usize| args.get(i).map(String::as_str).ok_or(usage);
    let number = |i| arg(i)?.parse::<usize>().map_err(|_| "invalid integer");
    let op = arg(0)?;
    if op == "--help" {
        println!("{usage}");
        return Ok(());
    }
    let data = if let Some(source) = source {
        let file = BufReader::new(File::open(&source[1]).map_err(|e| e.to_string())?);
        let cols = source[2].split(',').collect::<Vec<_>>();
        if source[0] == "--csv" {
            read_csv(file, &cols)?
        } else {
            read_json(file, &cols)?
        }
    } else {
        read_csv(io::stdin().lock(), &[])?
    };
    if op == "mnar" {
        return sensitivity::run(&data, &args);
    }
    let p = data.ncols();
    if op == "ols" && args.len() == 2 {
        let kind = arg(1)?;
        let clustered = kind.starts_with("crv");
        if clustered && p < 2 {
            return Err("cluster id required last".into());
        }
        let mut ids = Vec::new();
        if clustered {
            for &v in data.column(p - 1).iter() {
                if !v.is_finite() {
                    return Err("invalid cluster".into());
                }
                ids.push((v + 0.).to_bits());
            }
        }
        let params: Vec<_> = kind.split(':').collect();
        let errors = match params.as_slice() {
            ["classical"] => Errors::Classical,
            ["hc0"] => Errors::Hc0,
            ["hc1"] => Errors::Hc1,
            ["hc2"] => Errors::Hc2,
            ["hc3"] => Errors::Hc3,
            ["crv1"] => Errors::Crv1(&ids),
            ["crv2"] => Errors::Crv2(&ids),
            ["crv3"] => Errors::Crv3(&ids),
            ["hac", l] => Errors::Hac(l.parse().map_err(|_| "invalid lag")?),
            ["boot", b, r] => Errors::Bootstrap {
                draws: b.parse().map_err(|_| "invalid draws")?,
                seed: r.parse().map_err(|_| "invalid seed")?,
            },
            _ => return Err(usage.into()),
        };
        let x = Matrix::from_fn(data.nrows(), p - usize::from(clustered), |i, j| {
            if j == 0 { 1. } else { data[(i, j)] }
        });
        let fit = ols(&x, &data.column(0).into_owned(), errors)?;
        println!("term,estimate,variance,rank,residual_df,rss,max_leverage");
        for (i, b) in fit.coefficients.iter().enumerate() {
            println!(
                "{i},{b},{},{},{},{},{}",
                fit.covariance[(i, i)],
                fit.rank,
                fit.residual_df,
                fit.rss,
                fit.max_leverage
            );
        }
        return Ok(());
    }
    if op == "wald" && args.len() == 2 {
        let k = number(1)?;
        if k == 0 || k > p || k + k * (k + 1) / 2 != p {
            return Err("expected K estimates followed by lower triangle in row order".into());
        }
        let mut q = Vec::new();
        let mut u = Vec::new();
        for row in data.row_iter() {
            q.push(Vector::from_fn(k, |i, _| row[i]));
            u.push(Matrix::from_fn(k, k, |i, j| {
                let a = i.max(j);
                row[k + a * (a + 1) / 2 + i.min(j)]
            }));
        }
        let w = wald(&q, &u, &Matrix::identity(k, k), &Vector::zeros(k))?;
        println!("statistic,df,p_value");
        println!("{},{},{}", w.statistic, w.df, w.p_value);
        return Ok(());
    }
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
