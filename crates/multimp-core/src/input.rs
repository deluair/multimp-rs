//! Numeric projections. Parse failures carry row/column context.
use super::Matrix;
use serde_json::Value;
use std::io::Read;

type Parsed<T> = std::result::Result<T, String>;
fn numeric(s: &str, row: usize, name: &str) -> Parsed<f64> {
    let s = s.trim();
    if ["", "NA", "N/A", "null", "NaN", ".", "#N/A"]
        .iter()
        .any(|a| s.eq_ignore_ascii_case(a))
        || (s.len() == 2
            && s.starts_with('.')
            && (s.as_bytes()[1].is_ascii_alphabetic() || s == "._"))
    {
        return Ok(f64::NAN);
    }
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| {
            format!("record {row}, column {name}: expected finite number or missing value")
        })
}
fn finish(values: Vec<f64>, p: usize) -> Parsed<Matrix> {
    if values.is_empty() || p == 0 {
        return Err("empty input".into());
    }
    Ok(Matrix::from_row_slice(values.len() / p, p, &values))
}
fn names(cols: &[&str]) -> Parsed<()> {
    if cols
        .iter()
        .enumerate()
        .any(|(i, c)| c.is_empty() || cols[..i].contains(c))
    {
        return Err("empty or repeated column name".into());
    }
    Ok(())
}
/// Empty selection reads every field as headerless numeric CSV.
pub fn read_csv(reader: impl Read, cols: &[&str]) -> Parsed<Matrix> {
    names(cols)?;
    let mut csv = csv::ReaderBuilder::new()
        .has_headers(!cols.is_empty())
        .trim(csv::Trim::All)
        .from_reader(reader);
    let header = csv.headers().map_err(|e| e.to_string())?;
    let indices = if cols.is_empty() {
        (0..header.len()).collect::<Vec<_>>()
    } else {
        cols.iter()
            .map(|&name| {
                let mut matches = header.iter().enumerate().filter(|(_, s)| *s == name);
                let (index, _) = matches
                    .next()
                    .ok_or_else(|| format!("unknown column {name}"))?;
                if matches.next().is_some() {
                    return Err(format!("ambiguous column {name}"));
                }
                Ok(index)
            })
            .collect::<Parsed<Vec<_>>>()?
    };
    let labels: Vec<_> = indices
        .iter()
        .enumerate()
        .map(|(j, i)| {
            if cols.is_empty() {
                (i + 1).to_string()
            } else {
                cols[j].to_string()
            }
        })
        .collect();
    let mut values = Vec::new();
    let mut row = csv::StringRecord::new();
    let mut i = 0;
    while csv.read_record(&mut row).map_err(|e| e.to_string())? {
        i += 1;
        for (&j, name) in indices.iter().zip(&labels) {
            values.push(numeric(&row[j], i, name)?)
        }
    }
    finish(values, indices.len())
}
/// Project an array of JSON records. Absent keys are missing if present in other rows.
pub fn read_json(reader: impl Read, cols: &[&str]) -> Parsed<Matrix> {
    names(cols)?;
    if cols.is_empty() {
        return Err("JSON requires named columns".into());
    }
    let rows: Vec<Value> = serde_json::from_reader(reader).map_err(|e| e.to_string())?;
    let mut values = Vec::new();
    let mut seen = vec![false; cols.len()];
    for (i, row) in rows.iter().enumerate() {
        let obj = row.as_object().ok_or("expected array of objects")?;
        for (j, &name) in cols.iter().enumerate() {
            let value = obj.get(name);
            seen[j] |= value.is_some();
            values.push(match value {
                None | Some(Value::Null) => f64::NAN,
                Some(Value::String(s)) => numeric(s, i + 1, name)?,
                Some(Value::Number(n)) => n.as_f64().ok_or("number out of range")?,
                _ => return Err(format!("record {}, column {name}: invalid type", i + 1)),
            });
        }
    }
    if let Some(i) = seen.iter().position(|&s| !s) {
        return Err(format!("unknown column {}", cols[i]));
    }
    finish(values, cols.len())
}
