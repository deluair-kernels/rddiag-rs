#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Command-line interface for `rddiag-rs`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;

use rddiag_core::linalg::Kernel;
use rddiag_core::rddensity::{
    mccrary_test, rddensity, BwSelect, FitSelect, McCraryConfig, McCraryResult, RdDensityConfig,
    RdDensityResult, VceMethod,
};
use rddiag_core::rdlocrand::{
    rdrandinf, rdsensitivity, rdwinselect, RandStat, RdRandInfConfig, RdRandInfResult,
    RdSensitivityConfig, RdSensitivityResult, RdWinSelectConfig, RdWinSelectResult,
};
use rddiag_core::rdmulti::{
    rdmc, rdms, DistanceMetric, RdMcConfig, RdMcResult, RdMsConfig, RdMsResult,
};
use rddiag_core::rdpower::{
    rdpower, rdsampsi, BwScaling, RdPowerConfig, RdPowerResult, RdSampsiConfig, RdSampsiResult,
};
use rddiag_core::{JsonValue, LocalPolyRdResult, RddiagError};

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<(), RddiagError> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }
    let cmd = args[1].as_str();
    let mut input_path: Option<String> = None;
    let mut options = None;
    let mut pretty = false;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                if i >= args.len() {
                    return Err(RddiagError::InvalidInput(
                        "missing path after --input".into(),
                    ));
                }
                input_path = Some(args[i].clone());
            }
            "--options" => {
                i += 1;
                options = Some(JsonValue::parse(args.get(i).ok_or_else(|| {
                    RddiagError::InvalidInput("missing --options object".into())
                })?)?);
            }
            "--pretty" => {
                pretty = true;
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => {
                return Err(RddiagError::InvalidInput(format!("unknown flag '{other}'")));
            }
        }
        i += 1;
    }

    let raw = match input_path.as_deref() {
        Some("-") | None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        }
        Some(path) => fs::read_to_string(path)?,
    };

    let mut req = if let Some(opts) = options {
        if cmd == "suite" {
            return Err(RddiagError::InvalidInput(
                "suite needs a JSON object per command".into(),
            ));
        }
        rddiag_core::input::csv_request(&raw, opts)?
    } else {
        let mut parsed = JsonValue::parse(&raw)?;
        if cmd == "suite" {
            if let JsonValue::Object(ref mut entries) = parsed {
                for value in entries.values_mut() {
                    if matches!(value, JsonValue::Object(_)) {
                        rddiag_core::input::complete_cases(value)?;
                    }
                }
            }
        } else {
            rddiag_core::input::complete_cases(&mut parsed)?;
        }
        parsed
    };
    let mut out = match cmd {
        "linear" => run_linear(&req)?,
        "sensitivity-grid" => sensitivity_grid(&req)?,

        "rddensity" => rddensity_to_json(&run_rddensity(&req)?),
        "mccrary" => mccrary_to_json(&run_mccrary(&req)?),
        "rdpower" => rdpower_to_json(&run_rdpower(&req)?),
        "rdsampsi" => rdsampsi_to_json(&run_rdsampsi(&req)?),
        "rdrandinf" => rdrandinf_to_json(&run_rdrandinf(&req)?),
        "rdwinselect" => rdwinselect_to_json(&run_rdwinselect(&req)?),
        "rdsensitivity" => rdsensitivity_to_json(&run_rdsensitivity(&req)?),
        "rdmc" => rdmc_to_json(&run_rdmc(&req)?),
        "rdms" => rdms_to_json(&run_rdms(&req)?),
        "suite" => run_suite(&req)?,
        other => {
            return Err(RddiagError::InvalidInput(format!(
                "unknown subcommand '{other}'"
            )))
        }
    };

    if let (JsonValue::Object(input), JsonValue::Object(output)) = (&mut req, &mut out) {
        if let Some(n) = input.remove("dropped") {
            output.insert("dropped".into(), n);
        }
    }
    if pretty {
        print!("{}", out.to_json_pretty());
    } else {
        println!("{}", out.to_json_string());
    }
    Ok(())
}

fn print_usage() {
    println!(
        "rddiag, Regression Discontinuity diagnostics, power, local randomization, and multi-cutoff suite\n\
         Usage: rddiag <subcommand> --input <path|-> [--options <CSV mapping JSON>] [--pretty]\n\
         Subcommands: linear | sensitivity-grid | rddensity | mccrary | rdpower | rdsampsi | rdrandinf | rdwinselect | rdsensitivity | rdmc | rdms | suite"
    );
}

fn opt_covs(v: &JsonValue, key: &str) -> Result<Option<Vec<Vec<f64>>>, RddiagError> {
    match v.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(arr) => {
            let items = arr.as_array()?;
            let mut cols = Vec::with_capacity(items.len());
            for item in items {
                cols.push(item.as_f64_vec()?);
            }
            Ok(Some(cols))
        }
    }
}

fn opt_f64_vec(v: &JsonValue, key: &str) -> Result<Option<Vec<f64>>, RddiagError> {
    match v.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(arr) => Ok(Some(arr.as_f64_vec()?)),
    }
}

fn opt_i64_vec(v: &JsonValue, key: &str) -> Result<Option<Vec<i64>>, RddiagError> {
    match v.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(arr) => Ok(Some(arr.as_i64_vec()?)),
    }
}

fn opt_usize_vec(v: &JsonValue, key: &str) -> Result<Option<Vec<usize>>, RddiagError> {
    match v.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(arr) => {
            let items = arr.as_array()?;
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(it.as_usize()?);
            }
            Ok(Some(out))
        }
    }
}

fn parse_points(v: &JsonValue, key: &str) -> Result<Vec<(f64, f64)>, RddiagError> {
    let arr = v
        .get(key)
        .ok_or_else(|| RddiagError::InvalidInput(format!("missing required field '{key}'")))?
        .as_array()?;
    let mut pts = Vec::with_capacity(arr.len());
    for pt in arr {
        let pair = pt.as_array()?;
        if pair.len() != 2 {
            return Err(RddiagError::InvalidInput(format!(
                "each point in '{key}' must have length 2"
            )));
        }
        pts.push((pair[0].as_f64()?, pair[1].as_f64()?));
    }
    Ok(pts)
}

fn run_rddensity(v: &JsonValue) -> Result<RdDensityResult, RddiagError> {
    let x = v.field_f64_vec("x")?;
    let mut cfg = RdDensityConfig::default();
    if let Some(c) = v.opt_f64("cutoff")? {
        cfg.cutoff = c;
    }
    if let Some(p) = v.opt_usize("p")? {
        cfg.p = p;
    }
    if let Some(q) = v.opt_usize("q")? {
        cfg.q = q;
    } else {
        cfg.q = cfg.p + 1;
    }
    if let Some(k) = v.opt_str("kernel")? {
        cfg.kernel = Kernel::parse(k)?;
    }
    if let Some(f) = v.opt_str("fit_select")? {
        cfg.fit_select = FitSelect::parse(f)?;
    }
    if let Some(vc) = v.opt_str("vce")? {
        cfg.vce = VceMethod::parse(vc)?;
    }
    if let Some(bw) = v.opt_str("bw_select")? {
        cfg.bw_select = BwSelect::parse(bw)?;
    }
    cfg.h_left = v.opt_f64("h_left")?;
    cfg.h_right = v.opt_f64("h_right")?;
    if let Some(reg) = v.opt_bool("regularize")? {
        cfg.regularize = reg;
    }
    if let Some(mp) = v.opt_bool("mass_points")? {
        cfg.mass_points = mp;
    }
    if let Some(wins) = opt_f64_vec(v, "binomial_windows")? {
        cfg.binomial_windows = wins;
    }
    if let Some(bp) = v.opt_f64("binomial_prob")? {
        cfg.binomial_prob = bp;
    }
    rddensity(&x, &cfg)
}

fn run_mccrary(v: &JsonValue) -> Result<McCraryResult, RddiagError> {
    let x = v.field_f64_vec("x")?;
    let mut cfg = McCraryConfig::default();
    if let Some(c) = v.opt_f64("cutoff")? {
        cfg.cutoff = c;
    }
    cfg.binwidth = v.opt_f64("binwidth")?;
    cfg.bandwidth = v.opt_f64("bandwidth")?;
    mccrary_test(&x, &cfg)
}

fn run_rdpower(v: &JsonValue) -> Result<RdPowerResult, RddiagError> {
    let x = opt_f64_vec(v, "x")?;
    let y = opt_f64_vec(v, "y")?;
    let t_fuzzy = opt_f64_vec(v, "t_fuzzy")?;
    let cluster = opt_i64_vec(v, "cluster")?;
    let mut cfg = RdPowerConfig::default();
    if let Some(tau) = v.opt_f64("tau")? {
        cfg.tau = tau;
    }
    if let Some(tn) = v.opt_f64("tau_null")? {
        cfg.tau_null = tn;
    }
    if let Some(a) = v.opt_f64("alpha")? {
        cfg.alpha = a;
    }
    if let Some(tp) = v.opt_f64("target_power")? {
        cfg.target_power = tp;
    }
    if let Some(c) = v.opt_f64("cutoff")? {
        cfg.cutoff = c;
    }
    if let Some(p) = v.opt_usize("p")? {
        cfg.p = p;
    }
    if let Some(k) = v.opt_str("kernel")? {
        cfg.kernel = Kernel::parse(k)?;
    }
    cfg.h = v.opt_f64("h")?;
    cfg.b = v.opt_f64("b")?;
    cfg.se_rbc = v.opt_f64("se_rbc")?;
    cfg.se_conv = v.opt_f64("se_conv")?;
    cfg.bias = v.opt_f64("bias")?;
    if let Some(tg) = opt_f64_vec(v, "tau_grid")? {
        cfg.tau_grid = tg;
    }
    rdpower(
        x.as_deref(),
        y.as_deref(),
        t_fuzzy.as_deref(),
        cluster.as_deref(),
        &cfg,
    )
}

fn run_rdsampsi(v: &JsonValue) -> Result<RdSampsiResult, RddiagError> {
    let x = opt_f64_vec(v, "x")?;
    let y = opt_f64_vec(v, "y")?;
    let t_fuzzy = opt_f64_vec(v, "t_fuzzy")?;
    let cluster = opt_i64_vec(v, "cluster")?;
    let mut cfg = RdSampsiConfig::default();
    if let Some(tau) = v.opt_f64("tau")? {
        cfg.tau = tau;
    }
    if let Some(tn) = v.opt_f64("tau_null")? {
        cfg.tau_null = tn;
    }
    if let Some(a) = v.opt_f64("alpha")? {
        cfg.alpha = a;
    }
    if let Some(tp) = v.opt_f64("target_power")? {
        cfg.target_power = tp;
    }
    if let Some(sh) = v.opt_f64("treated_share")? {
        cfg.treated_share = sh;
    }
    if let Some(sc) = v.opt_str("bw_scaling")? {
        cfg.bw_scaling = BwScaling::parse(sc)?;
    }
    if let Some(p) = v.opt_usize("p")? {
        cfg.p = p;
    }
    cfg.n_ref = v.opt_usize("n_ref")?;
    cfg.se_ref = v.opt_f64("se_ref")?;
    if let Some(icc) = v.opt_f64("icc")? {
        cfg.icc = icc;
    }
    if let Some(cs) = v.opt_f64("cluster_size")? {
        cfg.cluster_size = cs;
    }
    if let Some(c) = v.opt_f64("cutoff")? {
        cfg.cutoff = c;
    }
    if let Some(k) = v.opt_str("kernel")? {
        cfg.kernel = Kernel::parse(k)?;
    }
    cfg.h = v.opt_f64("h")?;
    cfg.b = v.opt_f64("b")?;
    rdsampsi(
        x.as_deref(),
        y.as_deref(),
        t_fuzzy.as_deref(),
        cluster.as_deref(),
        &cfg,
    )
}

fn run_rdrandinf(v: &JsonValue) -> Result<RdRandInfResult, RddiagError> {
    let x = v.field_f64_vec("x")?;
    let y = v.field_f64_vec("y")?;
    let covs = opt_covs(v, "covs")?;
    let t_fuzzy = opt_f64_vec(v, "t_fuzzy")?;
    let mut cfg = RdRandInfConfig::default();
    if let Some(c) = v.opt_f64("cutoff")? {
        cfg.cutoff = c;
    }
    if let Some(wl) = v.opt_f64("w_left")? {
        cfg.w_left = wl;
    }
    if let Some(wr) = v.opt_f64("w_right")? {
        cfg.w_right = wr;
    }
    if let Some(st) = v.opt_str("stat")? {
        cfg.stat = RandStat::parse(st)?;
    }
    if let Some(p) = v.opt_usize("p")? {
        cfg.p = p;
    }
    if let Some(reps) = v.opt_usize("reps")? {
        cfg.reps = reps;
    }
    if let Some(seed) = v.opt_usize("seed")? {
        cfg.seed = seed as u64;
    }
    if let Some(et) = v.opt_usize("exact_threshold")? {
        cfg.exact_threshold = et;
    }
    if let Some(a) = v.opt_f64("alpha")? {
        cfg.alpha = a;
    }
    if let Some(ci) = v.opt_bool("compute_ci")? {
        cfg.compute_ci = ci;
    }
    if let Some(tn) = v.opt_f64("tau_null")? {
        cfg.tau_null = tn;
    }
    rdrandinf(&x, &y, covs.as_deref(), t_fuzzy.as_deref(), &cfg)
}

fn run_rdwinselect(v: &JsonValue) -> Result<RdWinSelectResult, RddiagError> {
    let x = v.field_f64_vec("x")?;
    let covs = opt_covs(v, "covs")?.ok_or_else(|| {
        RddiagError::InvalidInput("rdwinselect requires 'covs' array of covariate vectors".into())
    })?;
    let mut cfg = RdWinSelectConfig::default();
    if let Some(c) = v.opt_f64("cutoff")? {
        cfg.cutoff = c;
    }
    if let Some(om) = v.opt_usize("obs_min")? {
        cfg.obs_min = om;
    }
    if let Some(os) = v.opt_usize("obs_step")? {
        cfg.obs_step = os;
    }
    if let Some(nw) = v.opt_usize("n_windows")? {
        cfg.n_windows = nw;
    }
    if let Some(ws) = opt_f64_vec(v, "windows")? {
        cfg.windows = ws;
    }
    if let Some(lv) = v.opt_f64("level")? {
        cfg.level = lv;
    }
    if let Some(reps) = v.opt_usize("reps")? {
        cfg.reps = reps;
    }
    if let Some(seed) = v.opt_usize("seed")? {
        cfg.seed = seed as u64;
    }
    rdwinselect(&x, &covs, &cfg)
}

fn run_rdsensitivity(v: &JsonValue) -> Result<RdSensitivityResult, RddiagError> {
    let x = v.field_f64_vec("x")?;
    let y = v.field_f64_vec("y")?;
    let mut cfg = RdSensitivityConfig::default();
    if let Some(c) = v.opt_f64("cutoff")? {
        cfg.cutoff = c;
    }
    if let Some(ws) = opt_f64_vec(v, "windows")? {
        cfg.windows = ws;
    }
    if let Some(gs) = opt_f64_vec(v, "gammas")? {
        cfg.gammas = gs;
    }
    if let Some(st) = v.opt_str("stat")? {
        cfg.stat = RandStat::parse(st)?;
    }
    rdsensitivity(&x, &y, &cfg)
}

fn run_rdmc(v: &JsonValue) -> Result<RdMcResult, RddiagError> {
    let x = v.field_f64_vec("x")?;
    let y = v.field_f64_vec("y")?;
    let t_fuzzy = opt_f64_vec(v, "t_fuzzy")?;
    let cutoff_id = opt_usize_vec(v, "cutoff_id")?;
    let cluster = opt_i64_vec(v, "cluster")?;
    let mut cfg = RdMcConfig {
        cutoffs: v.field_f64_vec("cutoffs")?,
        ..Default::default()
    };
    if let Some(p) = v.opt_usize("p")? {
        cfg.p = p;
    }
    if let Some(k) = v.opt_str("kernel")? {
        cfg.kernel = Kernel::parse(k)?;
    }
    cfg.h_list = opt_f64_vec(v, "h_list")?;
    cfg.b_list = opt_f64_vec(v, "b_list")?;
    if let Some(a) = v.opt_f64("alpha")? {
        cfg.alpha = a;
    }
    rdmc(
        &x,
        &y,
        t_fuzzy.as_deref(),
        cutoff_id.as_deref(),
        cluster.as_deref(),
        &cfg,
    )
}

fn run_rdms(v: &JsonValue) -> Result<RdMsResult, RddiagError> {
    let s1 = v.field_f64_vec("s1")?;
    let s2 = v.field_f64_vec("s2")?;
    let y = v.field_f64_vec("y")?;
    let tr_arr = v
        .get("treated")
        .ok_or_else(|| RddiagError::InvalidInput("missing required field 'treated'".into()))?
        .as_array()?;
    let mut treated = Vec::with_capacity(tr_arr.len());
    for item in tr_arr {
        match item {
            JsonValue::Bool(b) => treated.push(*b),
            JsonValue::Number(n) if *n == 0.0 || *n == 1.0 => treated.push(*n != 0.0),
            other => {
                return Err(RddiagError::ParseError(format!(
                    "expected bool or 0/1 in treated, got {other:?}"
                )))
            }
        }
    }
    let t_fuzzy = opt_f64_vec(v, "t_fuzzy")?;
    let cluster = opt_i64_vec(v, "cluster")?;
    let boundary = parse_points(v, "boundary")?;
    let eval_points = if v.get("eval_points").is_some() {
        parse_points(v, "eval_points")?
    } else {
        Vec::new()
    };
    let metric = if let Some(m) = v.opt_str("metric")? {
        DistanceMetric::parse(m)?
    } else {
        DistanceMetric::Euclidean
    };
    let p = v.opt_usize("p")?.unwrap_or(1);
    let kernel = if let Some(k) = v.opt_str("kernel")? {
        Kernel::parse(k)?
    } else {
        Kernel::Triangular
    };
    let h = v.opt_f64("h")?;
    let b = v.opt_f64("b")?;
    let alpha = v.opt_f64("alpha")?.unwrap_or(0.05);

    let cfg = RdMsConfig {
        boundary,
        metric,
        eval_points,
        p,
        kernel,
        h,
        b,
        alpha,
    };
    rdms(
        &s1,
        &s2,
        &y,
        &treated,
        t_fuzzy.as_deref(),
        cluster.as_deref(),
        &cfg,
    )
}

fn run_suite(v: &JsonValue) -> Result<JsonValue, RddiagError> {
    let mut map = BTreeMap::<String, JsonValue>::new();
    if let Some(sub) = v.get("rddensity") {
        map.insert("rddensity".into(), rddensity_to_json(&run_rddensity(sub)?));
    }
    if let Some(sub) = v.get("mccrary") {
        map.insert("mccrary".into(), mccrary_to_json(&run_mccrary(sub)?));
    }
    if let Some(sub) = v.get("rdpower") {
        map.insert("rdpower".into(), rdpower_to_json(&run_rdpower(sub)?));
    }
    if let Some(sub) = v.get("rdsampsi") {
        map.insert("rdsampsi".into(), rdsampsi_to_json(&run_rdsampsi(sub)?));
    }
    if let Some(sub) = v.get("rdrandinf") {
        map.insert("rdrandinf".into(), rdrandinf_to_json(&run_rdrandinf(sub)?));
    }
    if let Some(sub) = v.get("rdwinselect") {
        map.insert(
            "rdwinselect".into(),
            rdwinselect_to_json(&run_rdwinselect(sub)?),
        );
    }
    if let Some(sub) = v.get("rdsensitivity") {
        map.insert(
            "rdsensitivity".into(),
            rdsensitivity_to_json(&run_rdsensitivity(sub)?),
        );
    }
    if let Some(sub) = v.get("rdmc") {
        map.insert("rdmc".into(), rdmc_to_json(&run_rdmc(sub)?));
    }
    if let Some(sub) = v.get("rdms") {
        map.insert("rdms".into(), rdms_to_json(&run_rdms(sub)?));
    }
    for (name, value) in &mut map {
        if let (Some(n), JsonValue::Object(output)) =
            (v.get(name).and_then(|sub| sub.get("dropped")), value)
        {
            output.insert("dropped".into(), n.clone());
        }
    }
    Ok(JsonValue::Object(map))
}

fn local_poly_to_json(r: &LocalPolyRdResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("cutoff".into(), JsonValue::Number(r.cutoff));
    m.insert("h".into(), JsonValue::Number(r.h));
    m.insert("b".into(), JsonValue::Number(r.b));
    m.insert("tau_conv".into(), JsonValue::Number(r.tau_conv));
    m.insert("se_conv".into(), JsonValue::Number(r.se_conv));
    m.insert("tau_rbc".into(), JsonValue::Number(r.tau_rbc));
    m.insert("se_rbc".into(), JsonValue::Number(r.se_rbc));
    m.insert("p_value_rbc".into(), JsonValue::Number(r.p_value_rbc));
    m.insert("ci_low_rbc".into(), JsonValue::Number(r.ci_low_rbc));
    m.insert("ci_high_rbc".into(), JsonValue::Number(r.ci_high_rbc));
    m.insert("n_eff_left".into(), JsonValue::Number(r.n_eff_left as f64));
    m.insert(
        "n_eff_right".into(),
        JsonValue::Number(r.n_eff_right as f64),
    );
    JsonValue::Object(m)
}

fn rddensity_to_json(r: &RdDensityResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("cutoff".into(), JsonValue::Number(r.cutoff));
    m.insert("n_total".into(), JsonValue::Number(r.n_total as f64));
    m.insert("n_left".into(), JsonValue::Number(r.n_left as f64));
    m.insert("n_right".into(), JsonValue::Number(r.n_right as f64));
    m.insert("n_eff_left".into(), JsonValue::Number(r.n_eff_left as f64));
    m.insert(
        "n_eff_right".into(),
        JsonValue::Number(r.n_eff_right as f64),
    );
    m.insert("h_left".into(), JsonValue::Number(r.h_left));
    m.insert("h_right".into(), JsonValue::Number(r.h_right));
    m.insert("f_left".into(), JsonValue::Number(r.f_left));
    m.insert("f_right".into(), JsonValue::Number(r.f_right));
    m.insert("se_left".into(), JsonValue::Number(r.se_left));
    m.insert("se_right".into(), JsonValue::Number(r.se_right));
    m.insert("diff_q".into(), JsonValue::Number(r.diff_q));
    m.insert("se_diff_q".into(), JsonValue::Number(r.se_diff_q));
    m.insert("t_stat".into(), JsonValue::Number(r.t_stat));
    m.insert("p_value".into(), JsonValue::Number(r.p_value));
    let bin_arr = r
        .binomial_checks
        .iter()
        .map(|b| {
            let mut bm = BTreeMap::new();
            bm.insert("window".into(), JsonValue::Number(b.window));
            bm.insert("n_left".into(), JsonValue::Number(b.n_left as f64));
            bm.insert("n_right".into(), JsonValue::Number(b.n_right as f64));
            bm.insert("p_value".into(), JsonValue::Number(b.p_value));
            JsonValue::Object(bm)
        })
        .collect();
    m.insert("binomial_checks".into(), JsonValue::Array(bin_arr));
    JsonValue::Object(m)
}

fn mccrary_to_json(r: &McCraryResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("cutoff".into(), JsonValue::Number(r.cutoff));
    m.insert("n_total".into(), JsonValue::Number(r.n_total as f64));
    m.insert("binwidth".into(), JsonValue::Number(r.binwidth));
    m.insert("bandwidth".into(), JsonValue::Number(r.bandwidth));
    m.insert("f_left".into(), JsonValue::Number(r.f_left));
    m.insert("f_right".into(), JsonValue::Number(r.f_right));
    m.insert("theta".into(), JsonValue::Number(r.theta));
    m.insert("se".into(), JsonValue::Number(r.se));
    m.insert("z_stat".into(), JsonValue::Number(r.z_stat));
    m.insert("p_value".into(), JsonValue::Number(r.p_value));
    m.insert(
        "n_bins_left".into(),
        JsonValue::Number(r.n_bins_left as f64),
    );
    m.insert(
        "n_bins_right".into(),
        JsonValue::Number(r.n_bins_right as f64),
    );
    JsonValue::Object(m)
}

fn rdpower_to_json(r: &RdPowerResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("tau".into(), JsonValue::Number(r.tau));
    m.insert("tau_null".into(), JsonValue::Number(r.tau_null));
    m.insert("alpha".into(), JsonValue::Number(r.alpha));
    m.insert("se_rbc".into(), JsonValue::Number(r.se_rbc));
    m.insert("se_conv".into(), JsonValue::Number(r.se_conv));
    m.insert("bias".into(), JsonValue::Number(r.bias));
    m.insert("power_rbc".into(), JsonValue::Number(r.power_rbc));
    m.insert("power_conv".into(), JsonValue::Number(r.power_conv));
    m.insert("mde_rbc".into(), JsonValue::Number(r.mde_rbc));
    m.insert("type_s_error".into(), JsonValue::Number(r.type_s_error));
    m.insert("type_m_ratio".into(), JsonValue::Number(r.type_m_ratio));
    let curve = r
        .power_curve
        .iter()
        .map(|pt| {
            let mut pm = BTreeMap::new();
            pm.insert("tau".into(), JsonValue::Number(pt.tau));
            pm.insert("power_rbc".into(), JsonValue::Number(pt.power_rbc));
            pm.insert("power_conv".into(), JsonValue::Number(pt.power_conv));
            JsonValue::Object(pm)
        })
        .collect();
    m.insert("power_curve".into(), JsonValue::Array(curve));
    if let Some(fit) = &r.rd_fit {
        m.insert("rd_fit".into(), local_poly_to_json(fit));
    }
    JsonValue::Object(m)
}

fn rdsampsi_to_json(r: &RdSampsiResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("n_total".into(), JsonValue::Number(r.n_total as f64));
    m.insert("n_left".into(), JsonValue::Number(r.n_left as f64));
    m.insert("n_right".into(), JsonValue::Number(r.n_right as f64));
    m.insert("achieved_power".into(), JsonValue::Number(r.achieved_power));
    m.insert("se_at_n".into(), JsonValue::Number(r.se_at_n));
    m.insert("design_effect".into(), JsonValue::Number(r.design_effect));
    m.insert("n_ref".into(), JsonValue::Number(r.n_ref as f64));
    m.insert("se_ref".into(), JsonValue::Number(r.se_ref));
    let curve = r
        .curve
        .iter()
        .map(|pt| {
            let mut pm = BTreeMap::new();
            pm.insert("n_total".into(), JsonValue::Number(pt.n_total as f64));
            pm.insert("se".into(), JsonValue::Number(pt.se));
            pm.insert("power".into(), JsonValue::Number(pt.power));
            JsonValue::Object(pm)
        })
        .collect();
    m.insert("curve".into(), JsonValue::Array(curve));
    JsonValue::Object(m)
}

fn rdrandinf_to_json(r: &RdRandInfResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("cutoff".into(), JsonValue::Number(r.cutoff));
    m.insert("w_left".into(), JsonValue::Number(r.w_left));
    m.insert("w_right".into(), JsonValue::Number(r.w_right));
    m.insert("n_left".into(), JsonValue::Number(r.n_left as f64));
    m.insert("n_right".into(), JsonValue::Number(r.n_right as f64));
    m.insert("obs_stat".into(), JsonValue::Number(r.obs_stat));
    m.insert(
        "p_value_two_sided".into(),
        JsonValue::Number(r.p_value_two_sided),
    );
    m.insert(
        "p_value_greater".into(),
        JsonValue::Number(r.p_value_greater),
    );
    m.insert("p_value_less".into(), JsonValue::Number(r.p_value_less));
    m.insert("p_value_asymp".into(), JsonValue::Number(r.p_value_asymp));
    m.insert(
        "permutations_used".into(),
        JsonValue::Number(r.permutations_used as f64),
    );
    m.insert("used_exact".into(), JsonValue::Bool(r.used_exact));
    m.insert(
        "hl_estimate".into(),
        r.hl_estimate.map_or(JsonValue::Null, JsonValue::Number),
    );
    m.insert(
        "ci_low".into(),
        r.ci_low.map_or(JsonValue::Null, JsonValue::Number),
    );
    m.insert(
        "ci_high".into(),
        r.ci_high.map_or(JsonValue::Null, JsonValue::Number),
    );
    JsonValue::Object(m)
}

fn rdwinselect_to_json(r: &RdWinSelectResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("cutoff".into(), JsonValue::Number(r.cutoff));
    m.insert("selected_w".into(), JsonValue::Number(r.selected_w));
    m.insert(
        "selected_w_left".into(),
        JsonValue::Number(r.selected_w_left),
    );
    m.insert(
        "selected_w_right".into(),
        JsonValue::Number(r.selected_w_right),
    );
    m.insert(
        "selected_index".into(),
        JsonValue::Number(r.selected_index as f64),
    );
    let rows = r
        .rows
        .iter()
        .map(|row| {
            let mut rm = BTreeMap::new();
            rm.insert("w".into(), JsonValue::Number(row.w));
            rm.insert("n_left".into(), JsonValue::Number(row.n_left as f64));
            rm.insert("n_right".into(), JsonValue::Number(row.n_right as f64));
            rm.insert("min_p_value".into(), JsonValue::Number(row.min_p_value));
            rm.insert(
                "min_p_covariate".into(),
                JsonValue::Number(row.min_p_covariate as f64),
            );
            rm.insert("hotelling_t2".into(), JsonValue::Number(row.hotelling_t2));
            rm.insert("hotelling_p".into(), JsonValue::Number(row.hotelling_p));
            JsonValue::Object(rm)
        })
        .collect();
    m.insert("rows".into(), JsonValue::Array(rows));
    JsonValue::Object(m)
}

fn rdsensitivity_to_json(r: &RdSensitivityResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("cutoff".into(), JsonValue::Number(r.cutoff));
    let rows = r
        .rows
        .iter()
        .map(|row| {
            let mut rm = BTreeMap::new();
            rm.insert("w".into(), JsonValue::Number(row.w));
            rm.insert("gamma".into(), JsonValue::Number(row.gamma));
            rm.insert("n_left".into(), JsonValue::Number(row.n_left as f64));
            rm.insert("n_right".into(), JsonValue::Number(row.n_right as f64));
            rm.insert("p_lower".into(), JsonValue::Number(row.p_lower));
            rm.insert("p_upper".into(), JsonValue::Number(row.p_upper));
            JsonValue::Object(rm)
        })
        .collect();
    m.insert("rows".into(), JsonValue::Array(rows));
    JsonValue::Object(m)
}

fn rdmc_to_json(r: &RdMcResult) -> JsonValue {
    let mut m = BTreeMap::new();
    let by_c = r
        .by_cutoff
        .iter()
        .map(|ce| {
            let mut cm = BTreeMap::new();
            cm.insert(
                "cutoff_index".into(),
                JsonValue::Number(ce.cutoff_index as f64),
            );
            cm.insert("cutoff".into(), JsonValue::Number(ce.cutoff));
            cm.insert("ivw_weight".into(), JsonValue::Number(ce.ivw_weight));
            cm.insert("sample_weight".into(), JsonValue::Number(ce.sample_weight));
            cm.insert("rd".into(), local_poly_to_json(&ce.rd));
            JsonValue::Object(cm)
        })
        .collect();
    m.insert("by_cutoff".into(), JsonValue::Array(by_c));
    m.insert(
        "pooled_centered".into(),
        local_poly_to_json(&r.pooled_centered),
    );
    m.insert("tau_ivw".into(), JsonValue::Number(r.tau_ivw));
    m.insert("se_ivw".into(), JsonValue::Number(r.se_ivw));
    m.insert(
        "tau_sample_weighted".into(),
        JsonValue::Number(r.tau_sample_weighted),
    );
    m.insert(
        "se_sample_weighted".into(),
        JsonValue::Number(r.se_sample_weighted),
    );
    m.insert(
        "heterogeneity_q".into(),
        JsonValue::Number(r.heterogeneity_q),
    );
    m.insert(
        "heterogeneity_df".into(),
        JsonValue::Number(r.heterogeneity_df as f64),
    );
    m.insert(
        "heterogeneity_p_value".into(),
        JsonValue::Number(r.heterogeneity_p_value),
    );
    m.insert("i_squared".into(), JsonValue::Number(r.i_squared));
    JsonValue::Object(m)
}

fn rdms_to_json(r: &RdMsResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "pooled_boundary".into(),
        local_poly_to_json(&r.pooled_boundary),
    );
    m.insert(
        "excluded_points".into(),
        JsonValue::Array(
            r.excluded_points
                .iter()
                .map(|(i, reason)| {
                    JsonValue::Object(BTreeMap::from([
                        ("point_index".into(), JsonValue::Number(*i as f64)),
                        ("reason".into(), JsonValue::String(reason.clone())),
                    ]))
                })
                .collect(),
        ),
    );
    let pts = r
        .by_point
        .iter()
        .map(|bp| {
            let mut bm = BTreeMap::new();
            bm.insert(
                "point_index".into(),
                JsonValue::Number(bp.point_index as f64),
            );
            bm.insert("s1".into(), JsonValue::Number(bp.s1));
            bm.insert("s2".into(), JsonValue::Number(bp.s2));
            bm.insert("rd".into(), local_poly_to_json(&bp.rd));
            JsonValue::Object(bm)
        })
        .collect();
    m.insert("by_point".into(), JsonValue::Array(pts));
    m.insert(
        "heterogeneity_q".into(),
        JsonValue::Number(r.heterogeneity_q),
    );
    m.insert(
        "heterogeneity_df".into(),
        JsonValue::Number(r.heterogeneity_df as f64),
    );
    m.insert(
        "heterogeneity_p_value".into(),
        JsonValue::Number(r.heterogeneity_p_value),
    );
    m.insert(
        "signed_distances".into(),
        JsonValue::Array(
            r.signed_distances
                .iter()
                .map(|&d| JsonValue::Number(d))
                .collect(),
        ),
    );
    m.insert(
        "nearest_segment".into(),
        JsonValue::Array(
            r.nearest_segment
                .iter()
                .map(|&s| JsonValue::Number(s as f64))
                .collect(),
        ),
    );
    JsonValue::Object(m)
}

fn run_linear(v: &JsonValue) -> Result<JsonValue, RddiagError> {
    use rddiag_core::linear::{linear_inference, Variance};
    let h = v
        .opt_f64("h")?
        .ok_or_else(|| RddiagError::InvalidInput("linear requires h".into()))?;
    let cutoff = v.opt_f64("cutoff")?.unwrap_or(0.0);
    let cluster = opt_i64_vec(v, "cluster")?;
    let method = v
        .opt_str("vce")?
        .unwrap_or(if cluster.is_some() { "crv1" } else { "hc0" });
    let vce = match method {
        "hc0" => Variance::Hc0,
        "hc1" => Variance::Hc1,
        "hc2" => Variance::Hc2,
        "hc3" => Variance::Hc3,
        "crv1" => Variance::Crv1,
        "crv2" => Variance::Crv2,
        "crv3" => Variance::Crv3,
        "hac" => Variance::Hac(
            v.opt_usize("lags")?
                .ok_or_else(|| RddiagError::InvalidInput("hac requires lags".into()))?,
        ),
        "bootstrap" => Variance::Bootstrap {
            reps: v.opt_usize("reps")?.unwrap_or(999),
            seed: v.opt_usize("seed")?.unwrap_or(1) as u64,
        },
        _ => return Err(RddiagError::InvalidInput(format!("unknown vce {method}"))),
    };
    let fit = linear_inference(
        &v.field_f64_vec("x")?,
        &v.field_f64_vec("y")?,
        cutoff,
        h,
        vce,
        cluster.as_deref(),
    )?;
    Ok(JsonValue::Object(BTreeMap::from([
        ("jump".into(), JsonValue::Number(fit.jump)),
        ("se".into(), JsonValue::Number(fit.se)),
        ("n_left".into(), JsonValue::Number(fit.counts[0] as f64)),
        ("n_right".into(), JsonValue::Number(fit.counts[1] as f64)),
        ("vce".into(), JsonValue::String(method.into())),
    ])))
}

fn sensitivity_grid(v: &JsonValue) -> Result<JsonValue, RddiagError> {
    let windows = v.field_f64_vec("windows")?;
    let effects = v.field_f64_vec("tau_grid")?;
    let cutoff = v.opt_f64("cutoff")?.unwrap_or(0.0);
    if windows.is_empty() || effects.is_empty() {
        return Err(RddiagError::InvalidInput("empty sensitivity grid".into()));
    }
    let JsonValue::Object(mut config) = v.clone() else {
        return Err(RddiagError::InvalidInput("expected object".into()));
    };
    config.insert("compute_ci".into(), JsonValue::Bool(false));
    let mut rows = Vec::new();
    for w in windows {
        config.insert("w_left".into(), JsonValue::Number(cutoff - w));
        config.insert("w_right".into(), JsonValue::Number(cutoff + w));
        for &tau in &effects {
            config.insert("tau_null".into(), JsonValue::Number(tau));
            let result = run_rdrandinf(&JsonValue::Object(config.clone()))?;
            rows.push(JsonValue::Object(BTreeMap::from([
                ("window".into(), JsonValue::Number(w)),
                ("tau".into(), JsonValue::Number(tau)),
                ("p".into(), JsonValue::Number(result.p_value_two_sided)),
                ("exact".into(), JsonValue::Bool(result.used_exact)),
            ])));
        }
    }
    Ok(JsonValue::Object(BTreeMap::from([(
        "rows".into(),
        JsonValue::Array(rows),
    )])))
}
