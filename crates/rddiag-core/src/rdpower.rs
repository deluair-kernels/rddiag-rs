//! Asymptotic power (`rdpower`) and minimum sample-size solver (`rdsampsi`)
//! for sharp and fuzzy local-polynomial RD designs (Cattaneo, Titiunik & Vazquez-Bare 2019).

use crate::error::RddiagError;
use crate::linalg::{estimate_local_poly_rd, Kernel, LocalPolyRdResult};
use crate::stats::{norm_cdf, norm_pdf, norm_ppf, validate_finite};

/// Sample-size bandwidth scaling regime for `rdsampsi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BwScaling {
    /// Fixed bandwidth `h`: variance scales as `1 / N`.
    FixedBandwidth,
    /// MSE-optimal bandwidth `h ~ N^{-1/(2p+3)}`: variance scales as `N^{-(2p+2)/(2p+3)}`.
    MseOptimal,
}

impl BwScaling {
    /// Parses `fixed` or `mse`.
    pub fn parse(s: &str) -> Result<Self, RddiagError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fixed" | "fixed_bandwidth" => Ok(Self::FixedBandwidth),
            "mse" | "mse_optimal" => Ok(Self::MseOptimal),
            other => Err(RddiagError::InvalidInput(format!(
                "unknown bw_scaling '{other}', expected fixed or mse"
            ))),
        }
    }
}

/// Configuration for `rdpower`.
#[derive(Debug, Clone)]
pub struct RdPowerConfig {
    /// Alternative treatment effect `tau` under `H_1`.
    pub tau: f64,
    /// Null hypothesis value `tau_0` (default `0.0`).
    pub tau_null: f64,
    /// Significance level `alpha` (default `0.05`).
    pub alpha: f64,
    /// Target power for MDE reporting (default `0.80`).
    pub target_power: f64,
    /// RD cutoff `c` (used when raw data are provided).
    pub cutoff: f64,
    /// Polynomial order `p` (default `1`).
    pub p: usize,
    /// Kernel function (default `Triangular`).
    pub kernel: Kernel,
    /// Optional point-estimation bandwidth `h`.
    pub h: Option<f64>,
    /// Optional bias-correction bandwidth `b`.
    pub b: Option<f64>,
    /// Direct parametric RBC standard error (skips raw-data estimation when provided).
    pub se_rbc: Option<f64>,
    /// Direct parametric conventional standard error.
    pub se_conv: Option<f64>,
    /// Direct conventional asymptotic bias `B`.
    pub bias: Option<f64>,
    /// Optional custom grid of `tau` values for the power curve.
    pub tau_grid: Vec<f64>,
}

impl Default for RdPowerConfig {
    fn default() -> Self {
        Self {
            tau: 0.5,
            tau_null: 0.0,
            alpha: 0.05,
            target_power: 0.80,
            cutoff: 0.0,
            p: 1,
            kernel: Kernel::Triangular,
            h: None,
            b: None,
            se_rbc: None,
            se_conv: None,
            bias: None,
            tau_grid: Vec::new(),
        }
    }
}

/// Single point on a power curve across alternative effect sizes `tau`.
#[derive(Debug, Clone)]
pub struct PowerCurvePoint {
    /// Effect size `tau`.
    pub tau: f64,
    /// Robust bias-corrected asymptotic power.
    pub power_rbc: f64,
    /// Conventional asymptotic power.
    pub power_conv: f64,
}

/// Result of `rdpower`.
#[derive(Debug, Clone)]
pub struct RdPowerResult {
    /// Effect size `tau` evaluated.
    pub tau: f64,
    /// Null hypothesis `tau_null`.
    pub tau_null: f64,
    /// Significance level `alpha`.
    pub alpha: f64,
    /// Robust bias-corrected standard error used.
    pub se_rbc: f64,
    /// Conventional standard error used.
    pub se_conv: f64,
    /// Asymptotic bias `(tau_conv - tau_rbc)` when estimated from data or supplied.
    pub bias: f64,
    /// Two-sided robust bias-corrected power `P(reject H_0 | tau)`.
    pub power_rbc: f64,
    /// Two-sided conventional power.
    pub power_conv: f64,
    /// Minimum detectable effect for `target_power` (RBC).
    pub mde_rbc: f64,
    /// Gelman-Carlin Type-S error probability (wrong-sign probability conditional on rejection).
    pub type_s_error: f64,
    /// Gelman-Carlin Type-M exaggeration ratio `E[|tau_hat| | reject] / |tau|`.
    pub type_m_ratio: f64,
    /// Power curve across `tau_grid`.
    pub power_curve: Vec<PowerCurvePoint>,
    /// Underlying local-polynomial RD fit when raw data were provided.
    pub rd_fit: Option<LocalPolyRdResult>,
}

/// Exact two-sided Gaussian asymptotic power for effect `delta = tau - tau_null + bias` and `se`.
#[must_use]
pub fn gaussian_two_sided_power(delta: f64, se: f64, z_crit: f64) -> f64 {
    if se <= 0.0 || !se.is_finite() {
        return if delta.abs() > 0.0 { 1.0 } else { 0.0 };
    }
    let mu = delta / se;
    let p_upper = norm_cdf(mu - z_crit);
    let p_lower = norm_cdf(-z_crit - mu);
    (p_upper + p_lower).clamp(0.0, 1.0)
}

/// Computes Gelman-Carlin Type-S and Type-M errors for a Gaussian estimator `N(tau, se^2)`.
fn type_s_and_m(tau: f64, se: f64, z_crit: f64) -> (f64, f64) {
    if tau.abs() < 1e-12 || se <= 0.0 {
        return (0.5, f64::INFINITY);
    }
    let mu = tau.abs() / se;
    let p_right = norm_cdf(mu - z_crit);
    let p_wrong = norm_cdf(-z_crit - mu);
    let total_rej = p_right + p_wrong;
    if total_rej < 1e-15 {
        return (0.0, 1.0);
    }
    let type_s = p_wrong / total_rej;
    // E[|X| * 1(|X| > z*se)] / |tau| for X ~ N(mu*se, se^2):
    // E[X * 1(X > c)] = mu*se*(1-Phi((c-mu*se)/se)) + se*phi((c-mu*se)/se)
    let e_pos = mu * p_right + norm_pdf(z_crit - mu);
    let e_neg = -mu * p_wrong + norm_pdf(-z_crit - mu);
    let type_m = (se * (e_pos + e_neg) / total_rej) / tau.abs();
    (type_s, type_m)
}

/// Solves for Minimum Detectable Effect `|tau - tau_null|` given `se` and `target_power` via bisection.
pub fn solve_mde(se: f64, alpha: f64, target_power: f64) -> Result<f64, RddiagError> {
    if se <= 0.0 || !se.is_finite() {
        return Err(RddiagError::InvalidInput("se must be positive".into()));
    }
    if alpha == 0.0
        || target_power == 0.0
        || !(0.0..1.0).contains(&alpha)
        || !(0.0..1.0).contains(&target_power)
    {
        return Err(RddiagError::InvalidInput(
            "alpha and target_power must lie in (0, 1)".into(),
        ));
    }
    if target_power <= alpha {
        return Ok(0.0);
    }
    let z_crit = norm_ppf(1.0 - 0.5 * alpha)?;
    let mut lo = 0.0;
    let mut hi = se * (z_crit + norm_ppf(target_power)?.max(0.0) + 2.0);
    while gaussian_two_sided_power(hi, se, z_crit) < target_power {
        hi *= 2.0;
        if hi > 1e12 * se {
            return Err(RddiagError::ConvergenceFailure(
                "MDE bisection failed to bracket target power".into(),
            ));
        }
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if gaussian_two_sided_power(mid, se, z_crit) < target_power {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Runs `rdpower` from either raw RD data or direct parametric variance/bias specifications.
pub fn rdpower(
    x: Option<&[f64]>,
    y: Option<&[f64]>,
    t_fuzzy: Option<&[f64]>,
    cluster: Option<&[i64]>,
    cfg: &RdPowerConfig,
) -> Result<RdPowerResult, RddiagError> {
    if cfg.alpha == 0.0
        || cfg.target_power == 0.0
        || cfg.p > 10
        || !cfg.tau.is_finite()
        || !cfg.tau_null.is_finite()
        || !(0.0..1.0).contains(&cfg.alpha)
        || !(0.0..1.0).contains(&cfg.target_power)
    {
        return Err(RddiagError::InvalidInput(
            "alpha and target_power must be in (0, 1)".into(),
        ));
    }
    let (se_rbc, se_conv, bias, rd_fit) = if let Some(sr) = cfg.se_rbc {
        if sr <= 0.0 || !sr.is_finite() {
            return Err(RddiagError::InvalidInput("se_rbc must be positive".into()));
        }
        let sc = cfg.se_conv.unwrap_or(sr);
        let b = cfg.bias.unwrap_or(0.0);
        (sr, sc, b, None)
    } else {
        let xv = x.ok_or_else(|| {
            RddiagError::InvalidInput("must provide either se_rbc or raw (x, y) data".into())
        })?;
        let yv = y.ok_or_else(|| {
            RddiagError::InvalidInput("must provide either se_rbc or raw (x, y) data".into())
        })?;
        validate_finite("x", xv)?;
        validate_finite("y", yv)?;
        let fit = estimate_local_poly_rd(
            xv, yv, t_fuzzy, cfg.cutoff, cfg.p, cfg.h, cfg.b, cfg.kernel, cluster, cfg.alpha,
        )?;
        let b = cfg.bias.unwrap_or(fit.tau_conv - fit.tau_rbc);
        (fit.se_rbc, fit.se_conv, b, Some(fit))
    };

    if !se_conv.is_finite()
        || se_conv <= 0.0
        || !bias.is_finite()
        || cfg.tau_grid.iter().any(|v| !v.is_finite())
    {
        return Err(RddiagError::InvalidInput(
            "invalid se_conv, bias or effect grid".into(),
        ));
    }
    let z_crit = norm_ppf(1.0 - 0.5 * cfg.alpha)?;
    let delta_rbc = cfg.tau - cfg.tau_null;
    let delta_conv = cfg.tau - cfg.tau_null + bias;
    let power_rbc = gaussian_two_sided_power(delta_rbc, se_rbc, z_crit);
    let power_conv = gaussian_two_sided_power(delta_conv, se_conv, z_crit);
    let mde_rbc = solve_mde(se_rbc, cfg.alpha, cfg.target_power)?;
    let (type_s_error, type_m_ratio) = type_s_and_m(delta_rbc, se_rbc, z_crit);

    let grid: Vec<f64> = if cfg.tau_grid.is_empty() {
        let scale = cfg.tau.abs().max(mde_rbc).max(1e-4);
        (0..=10).map(|i| 0.2 * (i as f64) * scale).collect()
    } else {
        cfg.tau_grid.clone()
    };

    let power_curve = grid
        .into_iter()
        .map(|tg| PowerCurvePoint {
            tau: tg,
            power_rbc: gaussian_two_sided_power(tg - cfg.tau_null, se_rbc, z_crit),
            power_conv: gaussian_two_sided_power(tg - cfg.tau_null + bias, se_conv, z_crit),
        })
        .collect();

    Ok(RdPowerResult {
        tau: cfg.tau,
        tau_null: cfg.tau_null,
        alpha: cfg.alpha,
        se_rbc,
        se_conv,
        bias,
        power_rbc,
        power_conv,
        mde_rbc,
        type_s_error,
        type_m_ratio,
        power_curve,
        rd_fit,
    })
}

/// Configuration for `rdsampsi`.
#[derive(Debug, Clone)]
pub struct RdSampsiConfig {
    /// Target treatment effect `tau`.
    pub tau: f64,
    /// Null treatment effect `tau_0` (default `0.0`).
    pub tau_null: f64,
    /// Significance level `alpha` (default `0.05`).
    pub alpha: f64,
    /// Target statistical power `1 - beta` (default `0.80`).
    pub target_power: f64,
    /// Treated-side sample share `n_right / N` in `(0, 1)` (default `0.5`).
    pub treated_share: f64,
    /// Bandwidth scaling regime (`FixedBandwidth` or `MseOptimal`).
    pub bw_scaling: BwScaling,
    /// Polynomial order `p` (used in `MseOptimal` scaling `N^{-(2p+2)/(2p+3)}`, default `1`).
    pub p: usize,
    /// Reference total effective sample size `N_ref` paired with `se_ref` (if data not provided).
    pub n_ref: Option<usize>,
    /// Reference RBC standard error `se_ref` at `N_ref`.
    pub se_ref: Option<f64>,
    /// Optional cluster design inflation: intraclass correlation `icc in [0, 1)`.
    pub icc: f64,
    /// Average cluster size `m_cluster >= 1` for cluster design inflation.
    pub cluster_size: f64,
    /// Cutoff `c` (used when raw data are provided).
    pub cutoff: f64,
    /// Kernel function (used when raw data are provided).
    pub kernel: Kernel,
    /// Optional bandwidth `h` (used when raw data are provided).
    pub h: Option<f64>,
    /// Optional bias bandwidth `b` (used when raw data are provided).
    pub b: Option<f64>,
}

impl Default for RdSampsiConfig {
    fn default() -> Self {
        Self {
            tau: 0.5,
            tau_null: 0.0,
            alpha: 0.05,
            target_power: 0.80,
            treated_share: 0.5,
            bw_scaling: BwScaling::FixedBandwidth,
            p: 1,
            n_ref: None,
            se_ref: None,
            icc: 0.0,
            cluster_size: 1.0,
            cutoff: 0.0,
            kernel: Kernel::Triangular,
            h: None,
            b: None,
        }
    }
}

/// Point on the sample-size power curve.
#[derive(Debug, Clone)]
pub struct SampleSizeCurvePoint {
    /// Total sample size `N`.
    pub n_total: usize,
    /// Projected standard error at `N`.
    pub se: f64,
    /// Projected asymptotic power at `N`.
    pub power: f64,
}

/// Result of `rdsampsi`.
#[derive(Debug, Clone)]
pub struct RdSampsiResult {
    /// Required minimum total sample size `N*`.
    pub n_total: usize,
    /// Required control-side sample size `N_-`.
    pub n_left: usize,
    /// Required treated-side sample size `N_+`.
    pub n_right: usize,
    /// Achieved power at `N*` (`>= target_power`).
    pub achieved_power: f64,
    /// Projected standard error at `N*`.
    pub se_at_n: f64,
    /// Cluster design effect multiplier applied (`>= 1.0`).
    pub design_effect: f64,
    /// Reference sample size `N_ref` used for scaling.
    pub n_ref: usize,
    /// Reference standard error `se_ref` used for scaling.
    pub se_ref: f64,
    /// Sample-size power curve around `N*`.
    pub curve: Vec<SampleSizeCurvePoint>,
}

/// Solves for the minimum RD sample size (`rdsampsi`) required to achieve `target_power`.
pub fn rdsampsi(
    x: Option<&[f64]>,
    y: Option<&[f64]>,
    t_fuzzy: Option<&[f64]>,
    cluster: Option<&[i64]>,
    cfg: &RdSampsiConfig,
) -> Result<RdSampsiResult, RddiagError> {
    if cfg.alpha == 0.0
        || cfg.target_power == 0.0
        || cfg.p > 10
        || !cfg.tau.is_finite()
        || !cfg.tau_null.is_finite()
        || !(0.0..1.0).contains(&cfg.alpha)
        || !(0.0..1.0).contains(&cfg.target_power)
        || cfg.treated_share == 0.0
        || !(0.0..1.0).contains(&cfg.treated_share)
    {
        return Err(RddiagError::InvalidInput(
            "alpha, target_power, and treated_share must lie in (0, 1)".into(),
        ));
    }
    let delta = (cfg.tau - cfg.tau_null).abs();
    if delta <= 1e-12 || !delta.is_finite() {
        return Err(RddiagError::InvalidInput(
            "target |tau - tau_null| must be strictly positive for sample-size calculation".into(),
        ));
    }
    if !(0.0..1.0).contains(&cfg.icc) || !cfg.cluster_size.is_finite() || cfg.cluster_size < 1.0 {
        return Err(RddiagError::InvalidInput(
            "icc must be in [0, 1) and cluster_size >= 1".into(),
        ));
    }

    if cfg.n_ref.is_some() != cfg.se_ref.is_some() {
        return Err(RddiagError::InvalidInput(
            "n_ref and se_ref must be supplied together".into(),
        ));
    }
    let (n_ref, se_ref, default_share) = match (cfg.n_ref, cfg.se_ref) {
        (Some(nr), Some(sr)) => {
            if nr < 2 || sr <= 0.0 || !sr.is_finite() {
                return Err(RddiagError::InvalidInput(
                    "n_ref >= 2 and se_ref > 0 required".into(),
                ));
            }
            (nr, sr, cfg.treated_share)
        }
        _ => {
            let xv = x.ok_or_else(|| {
                RddiagError::InvalidInput(
                    "must provide either (n_ref, se_ref) or raw (x, y) data".into(),
                )
            })?;
            let yv = y.ok_or_else(|| {
                RddiagError::InvalidInput(
                    "must provide either (n_ref, se_ref) or raw (x, y) data".into(),
                )
            })?;
            let fit = estimate_local_poly_rd(
                xv, yv, t_fuzzy, cfg.cutoff, cfg.p, cfg.h, cfg.b, cfg.kernel, cluster, cfg.alpha,
            )?;
            let nr = fit.n_eff_left + fit.n_eff_right;
            let share = (fit.n_eff_right as f64) / (nr as f64);
            (nr, fit.se_rbc, share)
        }
    };

    let deff = 1.0 + (cfg.cluster_size - 1.0) * cfg.icc;
    let z_crit = norm_ppf(1.0 - 0.5 * cfg.alpha)?;

    let exp_half = match cfg.bw_scaling {
        BwScaling::FixedBandwidth => 0.5,
        BwScaling::MseOptimal => ((cfg.p + 1) as f64) / ((2 * cfg.p + 3) as f64),
    };

    let se_for_n = |n_val: f64| -> f64 {
        let ratio = (n_ref as f64) / n_val.max(1.0);
        se_ref * deff.sqrt() * ratio.powf(exp_half)
    };

    let power_for_n = |n_val: f64| -> f64 {
        let se = se_for_n(n_val);
        gaussian_two_sided_power(delta, se, z_crit)
    };

    if se_ref <= 0.0 || !se_for_n(4.0).is_finite() {
        return Err(RddiagError::InvalidInput(
            "zero or non-finite reference uncertainty".into(),
        ));
    }
    // Search integers directly, including the lower endpoint.
    let mut lo = 4usize;
    let mut hi = 4usize;
    while power_for_n(hi as f64) < cfg.target_power {
        hi = hi
            .checked_mul(2)
            .filter(|&n| n as f64 <= 2.0_f64.powi(53))
            .ok_or_else(|| {
                RddiagError::ConvergenceFailure(
                    "sample size exceeds exactly representable range".into(),
                )
            })?;
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if power_for_n(mid as f64) < cfg.target_power {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let n_total = hi;
    let n_right = (((n_total as f64) * default_share).round() as usize).clamp(1, n_total - 1);
    let n_left = n_total - n_right;
    let se_at_n = se_for_n(n_total as f64);
    let achieved_power = power_for_n(n_total as f64);

    let curve: Vec<SampleSizeCurvePoint> = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
        .iter()
        .map(|&mult| {
            let n_pt = ((n_total as f64) * mult).round().max(4.0) as usize;
            let se_pt = se_for_n(n_pt as f64);
            SampleSizeCurvePoint {
                n_total: n_pt,
                se: se_pt,
                power: gaussian_two_sided_power(delta, se_pt, z_crit),
            }
        })
        .collect();

    Ok(RdSampsiResult {
        n_total,
        n_left,
        n_right,
        achieved_power,
        se_at_n,
        design_effect: deff,
        n_ref,
        se_ref,
        curve,
    })
}
