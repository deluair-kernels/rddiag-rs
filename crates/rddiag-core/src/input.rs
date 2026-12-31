//! Numeric column selection and joint complete-case filtering.
use crate::{JsonValue as J, RddiagError as Error};
use std::collections::BTreeMap;

const FIELDS: [&str; 8] = [
    "x",
    "y",
    "s1",
    "s2",
    "treated",
    "cluster",
    "cutoff_id",
    "t_fuzzy",
];

fn missing(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "" | "na" | "n/a" | "nan" | "." | "null"
    )
}

/// Parse a header CSV using a JSON object mapping request keys to column names.
/// Covariates use an array of names. Quoted fields may contain commas and escaped quotes.
pub fn csv_request(text: &str, mut options: J) -> Result<J, Error> {
    let J::Object(ref mut obj) = options else {
        return Err(Error::ParseError("expected options object".into()));
    };
    let mut lines = text
        .trim_start_matches('\u{feff}')
        .lines()
        .filter(|l| !l.trim().is_empty());
    let fields = |line: &str| -> Result<Vec<String>, Error> {
        let mut fields = Vec::new();
        let mut value = String::new();
        let mut quoting = false;
        let mut chars = line.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '"' if quoting && chars.peek() == Some(&'"') => {
                    chars.next();
                    value.push('"');
                }
                '"' => quoting = !quoting,
                ',' if !quoting => fields.push(std::mem::take(&mut value)),
                _ => value.push(c),
            }
        }
        if quoting {
            return Err(Error::ParseError("unclosed CSV quote".into()));
        }
        fields.push(value);
        Ok(fields)
    };
    let names = fields(
        lines
            .next()
            .ok_or_else(|| Error::ParseError("empty CSV".into()))?,
    )?;
    let mut columns = BTreeMap::new();
    for key in FIELDS.into_iter().chain(["covs"]) {
        let Some(value) = obj.get(key) else { continue };
        let selected = if key == "covs" {
            value.as_array()?
        } else {
            std::slice::from_ref(value)
        };
        for name in selected {
            let name = name.as_str()?;
            let mut matches = names.iter().enumerate().filter(|(_, n)| n.trim() == name);
            let Some((index, _)) = matches.next() else {
                return Err(Error::ParseError(format!("missing CSV column {name}")));
            };
            if matches.next().is_some() {
                return Err(Error::ParseError(format!("ambiguous CSV column {name}")));
            }
            columns.insert(name.to_owned(), (index, Vec::new()));
        }
    }
    if columns.is_empty() {
        return Err(Error::InvalidInput(
            "select CSV columns with --options".into(),
        ));
    }
    for (i, line) in lines.enumerate() {
        let cells = fields(line)?;
        if cells.len() != names.len() {
            return Err(Error::ParseError(format!(
                "CSV width mismatch at record {}",
                i + 2
            )));
        }
        for (name, (idx, col)) in &mut columns {
            let s = cells[*idx].trim();
            col.push(if missing(s) {
                J::Null
            } else {
                J::Number(
                    s.parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| {
                            Error::ParseError(format!("invalid {name} at record {}", i + 2))
                        })?,
                )
            });
        }
    }
    let fill = |v: &mut J| -> Result<(), Error> {
        let col = columns
            .get(v.as_str()?)
            .ok_or_else(|| Error::ParseError("unknown CSV column".into()))?;
        *v = J::Array(col.1.clone());
        Ok(())
    };
    for key in FIELDS {
        if let Some(v) = obj.get_mut(key) {
            fill(v)?;
        }
    }
    if let Some(J::Array(covs)) = obj.get_mut("covs") {
        for v in covs {
            fill(v)?;
        }
    }
    complete_cases(&mut options)?;
    Ok(options)
}

/// Drop rows missing any requested observation field, preserving vector alignment.
pub fn complete_cases(request: &mut J) -> Result<usize, Error> {
    let J::Object(obj) = request else {
        return Err(Error::ParseError("expected JSON object".into()));
    };
    obj.remove("dropped");
    let mut columns = Vec::new();
    for (key, value) in obj.iter_mut() {
        if key == "covs" {
            if let J::Array(covs) = value {
                columns.extend(covs.iter_mut());
            }
        } else if FIELDS.contains(&key.as_str()) && !matches!(value, J::Null) {
            columns.push(value);
        }
    }
    let Some(first) = columns.first() else {
        return Ok(0);
    };
    let n = first.as_array()?.len();
    let mut keep = vec![true; n];
    for col in &columns {
        let vals = col.as_array()?;
        if vals.len() != n {
            return Err(Error::InvalidInput(
                "observation columns have unequal lengths".into(),
            ));
        }
        for (flag, v) in keep.iter_mut().zip(vals) {
            if matches!(v, J::Null) || matches!(v,J::String(s) if missing(s)) {
                *flag = false;
            }
        }
    }
    let dropped = keep.iter().filter(|v| !**v).count();
    if dropped > 0 {
        for col in columns {
            if let J::Array(values) = col {
                let mut i = 0;
                values.retain(|_| {
                    i += 1;
                    keep[i - 1]
                });
            }
        }
        obj.insert("dropped".into(), J::Number(dropped as f64));
    }
    Ok(dropped)
}
