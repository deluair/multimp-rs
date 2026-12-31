//! Two-arm reference-based sensitivity analysis for chronological continuous visits.
use multimp_core::*;

pub fn run(data: &Matrix, args: &[String]) -> std::result::Result<(), String> {
    if args.len() != 7 || data.ncols() < 3 {
        return Err(
            "mnar M seed burn thin j2r|cr|cir control:active,... requires arm,k,visits".into(),
        );
    }
    let method = match args[5].as_str() {
        "j2r" => Strategy::JumpToReference,
        "cr" => Strategy::CopyReference,
        "cir" => Strategy::CopyIncrements,
        _ => return Err("invalid reference strategy".into()),
    };
    let grid = args[6]
        .split(',')
        .map(|cell| {
            let (a, b) = cell.split_once(':').ok_or("invalid delta pair")?;
            let parse = |s: &str| {
                s.parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or("invalid delta")
            };
            Ok([parse(a)?, parse(b)?])
        })
        .collect::<Result<Vec<_>>>()?;
    let integer = |i: usize| args[i].parse::<usize>().map_err(|_| "invalid count");
    let (m, burn, thin) = (integer(1)?, integer(3)?, integer(4)?);
    if m < 2 {
        return Err("need multiple imputations".into());
    }
    let seed = args[2].parse::<u64>().map_err(|_| "invalid seed")?;
    let p = data.ncols() - 2;
    let visits = data.columns(2, p).into_owned();
    let mut switches = Vec::new();
    let mut groups = [Vec::new(), Vec::new()];
    for i in 0..data.nrows() {
        let k = data[(i, 1)];
        let switch = match data[(i, 0)] {
            0. if k.is_nan() => None,
            1. if k.fract() == 0. && k >= 0. && k <= p as f64 => Some(k as usize),
            _ => {
                return Err(
                    "require arm 0 with missing k or arm 1 with integer k in 0..=visits".into(),
                );
            }
        };
        groups[usize::from(switch.is_some())].push(i);
        switches.push(switch);
    }
    let arm: Vec<_> = switches.iter().map(Option::is_some).collect();
    let active = posterior(&visits.select_rows(&groups[1]), m, burn, thin, seed)?;
    let control = posterior(
        &visits.select_rows(&groups[0]),
        m,
        burn,
        thin,
        seed.wrapping_add(1),
    )?;
    let pairs: Vec<_> = active.into_iter().zip(control).collect();
    let draws = reference_based(&visits, &switches, &pairs, method, seed.wrapping_add(2))?;
    // Unadjusted active minus control, equal-variance two-sample analysis.
    let df = (data.nrows() - 2) as f64;
    let pooled = tipping_grid(&draws, &visits, &arm, p - 1, &grid, Some(df), |d| {
        let endpoint = d.column(p - 1);
        let mut means = [0.; 2];
        let mut rss = 0.;
        let mut scale = 0.;
        for (g, ids) in groups.iter().enumerate() {
            let n = ids.len() as f64;
            means[g] = ids.iter().map(|&i| endpoint[i]).sum::<f64>() / n;
            rss += ids
                .iter()
                .map(|&i| (endpoint[i] - means[g]).powi(2))
                .sum::<f64>();
            scale += 1. / n;
        }
        Ok((means[1] - means[0], rss / df * scale))
    })?;
    println!("control_delta,active_delta,estimate,se,df,fmi,p_value");
    for ([c, a], v) in grid.into_iter().zip(pooled) {
        println!(
            "{c},{a},{},{},{},{},{}",
            v.moments.mean,
            v.moments.total.sqrt(),
            v.df,
            v.fmi,
            v.p_value
        );
    }
    Ok(())
}
