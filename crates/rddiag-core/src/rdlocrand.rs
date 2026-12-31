//! Local randomization RD inference (`rdrandinf`, `rdwinselect`, and Rosenbaum `rdsensitivity`).

use crate::error::RddiagError;
use crate::linalg::{invert_matrix, solve_wls};
use crate::stats::{
    f_sf, ln_gamma, mean, norm_cdf, norm_ppf, t_two_sided_pval, validate_finite, variance, Rng,
};

/// Test statistic choice for `rdrandinf` and `rdsensitivity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RandStat {
    /// Difference in means `mean(Y_treated) - mean(Y_control)`.
    DiffMeans,
    /// Wilcoxon rank-sum test (centered sum of treated ranks, average ranks on ties).
    Wilcoxon,
    /// Two-sample Kolmogorov-Smirnov supremum statistic.
    KolmogorovSmirnov,
    /// Local-linear + covariate-adjusted difference in means (Frisch-Waugh residualized).
    LocalLinearCovariateAdj,
}

impl RandStat {
    /// Parses `diffmeans`, `wilcoxon`, `ks`, or `loclin`.
    pub fn parse(s: &str) -> Result<Self, RddiagError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "diffmeans" | "diff" | "means" => Ok(Self::DiffMeans),
            "wilcoxon" | "ranksum" => Ok(Self::Wilcoxon),
            "ks" | "ksmirnov" | "kolmogorov_smirnov" => Ok(Self::KolmogorovSmirnov),
            "loclin" | "locallinear" | "covadj" | "local_linear_cov_adj" => {
                Ok(Self::LocalLinearCovariateAdj)
            }
            other => Err(RddiagError::InvalidInput(format!(
                "unknown statistic '{other}', expected diffmeans, wilcoxon, ks, or loclin"
            ))),
        }
    }

    /// String representation.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DiffMeans => "diffmeans",
            Self::Wilcoxon => "wilcoxon",
            Self::KolmogorovSmirnov => "kolmogorov_smirnov",
            Self::LocalLinearCovariateAdj => "local_linear_cov_adj",
        }
    }
}

/// Configuration for `rdrandinf`.
#[derive(Debug, Clone)]
pub struct RdRandInfConfig {
    /// Cutoff `c`.
    pub cutoff: f64,
    /// Left window bound `w_left` (active observations satisfy `w_left <= x < cutoff` for control).
    pub w_left: f64,
    /// Right window bound `w_right` (active observations satisfy `cutoff <= x <= w_right` for treated).
    pub w_right: f64,
    /// Test statistic to evaluate.
    pub stat: RandStat,
    /// Local polynomial order `p` for score-adjustment (`0` = no adjustment, `1` = local linear).
    pub p: usize,
    /// Number of Monte Carlo permutations (when combinations exceed `exact_threshold`).
    pub reps: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Maximum combinations `C(N_w, N_1)` before switching from exact enumeration to Monte Carlo.
    pub exact_threshold: usize,
    /// Significance level `alpha` for inverted Hodges-Lehmann confidence interval (default `0.05`).
    pub alpha: f64,
    /// Whether to invert Fisher tests to produce the Hodges-Lehmann CI.
    pub compute_ci: bool,
    /// Null hypothesis value `tau_0` (default `0.0`).
    pub tau_null: f64,
}

impl Default for RdRandInfConfig {
    fn default() -> Self {
        Self {
            cutoff: 0.0,
            w_left: -0.5,
            w_right: 0.5,
            stat: RandStat::DiffMeans,
            p: 0,
            reps: 1000,
            seed: 666,
            exact_threshold: 2000,
            alpha: 0.05,
            compute_ci: true,
            tau_null: 0.0,
        }
    }
}

/// Result of `rdrandinf`.
#[derive(Debug, Clone)]
pub struct RdRandInfResult {
    /// Cutoff `c`.
    pub cutoff: f64,
    /// Left window boundary `w_left`.
    pub w_left: f64,
    /// Right window boundary `w_right`.
    pub w_right: f64,
    /// Number of control observations inside window.
    pub n_left: usize,
    /// Number of treated observations inside window.
    pub n_right: usize,
    /// Observed point estimate / test statistic.
    pub obs_stat: f64,
    /// Two-sided Fisher randomization p-value.
    pub p_value_two_sided: f64,
    /// One-sided upper Fisher p-value `P(T >= T_obs)`.
    pub p_value_greater: f64,
    /// One-sided lower Fisher p-value `P(T <= T_obs)`.
    pub p_value_less: f64,
    /// Large-sample asymptotic p-value.
    pub p_value_asymp: f64,
    /// Number of permutations evaluated (exact or Monte Carlo).
    pub permutations_used: usize,
    /// Whether exact enumeration over all `C(N_w, N_1)` assignments was used.
    pub used_exact: bool,
    /// Hodges-Lehmann point estimate (median shift making treated/control test stat zero).
    pub hl_estimate: Option<f64>,
    /// Lower bound of inverted randomization CI.
    pub ci_low: Option<f64>,
    /// Upper bound of inverted randomization CI.
    pub ci_high: Option<f64>,
}

/// Adjusts outcomes inside window for local polynomial of order `p` and optional covariates `Z`.
fn adjust_outcomes_window(
    x_win: &[f64],
    y_win: &[f64],
    d_win: &[bool],
    covs_win: Option<&[Vec<f64>]>,
    cutoff: f64,
    p: usize,
) -> Result<Vec<f64>, RddiagError> {
    let n = x_win.len();
    let has_covs = covs_win.is_some_and(|c| !c.is_empty());
    if p == 0 && !has_covs {
        return Ok(y_win.to_vec());
    }

    // Separate polynomial adjustment on left and right if p > 0, then residualize covariates jointly
    let mut y_adj = y_win.to_vec();
    if p > 0 {
        let k = p + 1;
        for side in [false, true] {
            let idx: Vec<usize> = (0..n).filter(|&i| d_win[i] == side).collect();
            if idx.len() <= k {
                return Err(RddiagError::InsufficientData(format!(
                    "need > {k} observations on side={side} inside window for polynomial order {p}"
                )));
            }
            let mut des = vec![0.0; idx.len() * k];
            let mut ys = Vec::with_capacity(idx.len());
            let w = vec![1.0; idx.len()];
            for (r, &i) in idx.iter().enumerate() {
                ys.push(y_adj[i]);
                let dx = x_win[i] - cutoff;
                let mut xp = 1.0;
                for j in 0..k {
                    des[r * k + j] = xp;
                    xp *= dx;
                }
            }
            let (beta, _, resid) = solve_wls(&des, &ys, &w, idx.len(), k)?;
            for (r, &i) in idx.iter().enumerate() {
                y_adj[i] = beta[0] + resid[r];
            }
        }
    }

    if let Some(covs) = covs_win {
        if !covs.is_empty() {
            let m = covs.len();
            let k = m + 1;
            if n <= k + 1 {
                return Err(RddiagError::InsufficientData(
                    "insufficient window observations for covariate adjustment".into(),
                ));
            }
            let mut des = vec![0.0; n * k];
            let w = vec![1.0; n];
            for i in 0..n {
                des[i * k] = 1.0;
                for j in 0..m {
                    des[i * k + 1 + j] = covs[j][i];
                }
            }
            let (beta, _, resid) = solve_wls(&des, &y_adj, &w, n, k)?;
            let mean_y = beta[0] + (0..m).map(|j| beta[1 + j] * mean(&covs[j])).sum::<f64>();
            for i in 0..n {
                y_adj[i] = mean_y + resid[i];
            }
        }
    }

    Ok(y_adj)
}

/// Computes average ranks (1..=N) with mid-rank tie handling.
fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (vals[order[j]] - vals[order[i]]).abs() <= 1e-15 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        for k in i..j {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn eval_stat(y: &[f64], ranks: Option<&[f64]>, treated_mask: &[bool], stat: RandStat) -> f64 {
    let n = y.len();
    let mut n1 = 0usize;
    let mut n0 = 0usize;
    match stat {
        RandStat::DiffMeans | RandStat::LocalLinearCovariateAdj => {
            let mut s1 = 0.0;
            let mut s0 = 0.0;
            for i in 0..n {
                if treated_mask[i] {
                    s1 += y[i];
                    n1 += 1;
                } else {
                    s0 += y[i];
                    n0 += 1;
                }
            }
            (s1 / (n1.max(1) as f64)) - (s0 / (n0.max(1) as f64))
        }
        RandStat::Wilcoxon => {
            let r = ranks.unwrap_or(&[]);
            let mut w1 = 0.0;
            for i in 0..n {
                if treated_mask[i] {
                    w1 += r[i];
                    n1 += 1;
                }
            }
            let n1f = n1 as f64;
            w1 - 0.5 * n1f * ((n + 1) as f64)
        }
        RandStat::KolmogorovSmirnov => ks(
            y,
            treated_mask,
            &crate::stats::argsort(y),
            treated_mask.iter().filter(|&&v| v).count(),
        ),
    }
}

fn ks(y: &[f64], mask: &[bool], order: &[usize], n1: usize) -> f64 {
    let mut treated = 0;
    let mut distance = 0.0_f64;
    for (i, &j) in order.iter().enumerate() {
        treated += usize::from(mask[j]);
        if i + 1 == order.len() || y[j] != y[order[i + 1]] {
            let d = treated as f64 / n1 as f64 - (i + 1 - treated) as f64 / (y.len() - n1) as f64;
            distance = distance.max(d.abs());
        }
    }
    distance
}

/// Counts `C(n, k)` up to `cap`, returning `None` if it exceeds `cap`.
fn comb_capped(n: usize, k: usize, cap: usize) -> Option<usize> {
    let k_eff = k.min(n - k);
    let mut num: u128 = 1;
    for i in 0..k_eff {
        num = num.checked_mul((n - i) as u128)?;
        num /= (i + 1) as u128;
        if num > cap as u128 {
            return None;
        }
    }
    Some(num as usize)
}

// Reuse the assignment mask. Reset the seed at each null for common random numbers.
fn assignments(
    n: usize,
    n1: usize,
    reps: usize,
    seed: u64,
    exact: bool,
    mut visit: impl FnMut(&[bool]),
) {
    let mut mask: Vec<_> = (0..n).map(|i| i < n1).collect();
    if !exact {
        let mut rng = Rng::from_seed(seed);
        for _ in 0..reps {
            rng.shuffle(&mut mask);
            visit(&mask);
        }
        return;
    }
    let mut idx: Vec<_> = (0..n1).collect();
    loop {
        visit(&mask);
        let mut i = n1;
        while i > 0 && idx[i - 1] == i - 1 + n - n1 {
            i -= 1;
        }
        if i == 0 {
            break;
        }
        for &j in &idx[i - 1..] {
            mask[j] = false;
        }
        idx[i - 1] += 1;
        for j in i..n1 {
            idx[j] = idx[j - 1] + 1;
        }
        for &j in &idx[i - 1..] {
            mask[j] = true;
        }
    }
}

/// Runs `rdrandinf` Fisher randomization inference (and optional Hodges-Lehmann CI inversion).
pub fn rdrandinf(
    x: &[f64],
    y: &[f64],
    covs: Option<&[Vec<f64>]>,
    t_fuzzy: Option<&[f64]>,
    cfg: &RdRandInfConfig,
) -> Result<RdRandInfResult, RddiagError> {
    validate_finite("x", x)?;
    validate_finite("y", y)?;
    let n_all = x.len();
    if y.len() != n_all {
        return Err(RddiagError::InvalidInput("x and y lengths differ".into()));
    }
    if cfg.p > 10
        || !(cfg.alpha > 0.0 && cfg.alpha < 1.0)
        || ![cfg.cutoff, cfg.w_left, cfg.w_right, cfg.tau_null]
            .iter()
            .all(|v| v.is_finite())
    {
        return Err(RddiagError::InvalidInput(
            "invalid inference configuration".into(),
        ));
    }
    if cfg.w_left >= cfg.cutoff || cfg.w_right < cfg.cutoff {
        return Err(RddiagError::InvalidInput(format!(
            "window [{}, {}] must bracket cutoff {}",
            cfg.w_left, cfg.w_right, cfg.cutoff
        )));
    }
    if let Some(cs) = covs {
        for (idx, c) in cs.iter().enumerate() {
            if c.len() != n_all {
                return Err(RddiagError::InvalidInput(format!(
                    "covariate {idx} length differs from x"
                )));
            }
            validate_finite("cov", c)?;
        }
    }
    if let Some(tf) = t_fuzzy {
        if tf.len() != n_all {
            return Err(RddiagError::InvalidInput(
                "t_fuzzy length differs from x".into(),
            ));
        }
        validate_finite("t_fuzzy", tf)?;
    }

    let mut x_win = Vec::new();
    let mut y_win = Vec::new();
    let mut d_win = Vec::new();
    let mut t_win = Vec::new();
    let mut win_idx = Vec::new();
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    for i in 0..n_all {
        let xi = x[i];
        if xi >= cfg.w_left && xi <= cfg.w_right {
            let treated = xi >= cfg.cutoff;
            x_win.push(xi);
            y_win.push(y[i]);
            d_win.push(treated);
            if let Some(tf) = t_fuzzy {
                t_win.push(tf[i]);
            }
            win_idx.push(i);
            if treated {
                n_right += 1;
            } else {
                n_left += 1;
            }
        }
    }

    if n_left < 2 || n_right < 2 {
        return Err(RddiagError::InsufficientData(format!(
            "need >= 2 control and treated observations in window, got ({n_left}, {n_right})"
        )));
    }

    let covs_win: Option<Vec<Vec<f64>>> = covs.map(|cs| {
        cs.iter()
            .map(|col| win_idx.iter().map(|&i| col[i]).collect())
            .collect()
    });

    let p_eff = if cfg.stat == RandStat::LocalLinearCovariateAdj && cfg.p == 0 {
        1
    } else {
        cfg.p
    };
    let y_adj = adjust_outcomes_window(
        &x_win,
        &y_win,
        &d_win,
        covs_win.as_deref(),
        cfg.cutoff,
        p_eff,
    )?;
    let n_w = y_adj.len();

    // Null-adjusted outcome Y_0 = Y_adj - tau_null * T (or D if sharp)
    let treat_vec: Vec<f64> = if !t_win.is_empty() {
        t_win.clone()
    } else {
        d_win.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()
    };

    let y_null: Vec<f64> = (0..n_w)
        .map(|i| y_adj[i] - cfg.tau_null * treat_vec[i])
        .collect();

    let obs_stat_raw = {
        let ranks = (cfg.stat == RandStat::Wilcoxon).then(|| average_ranks(&y_adj));
        eval_stat(&y_adj, ranks.as_deref(), &d_win, cfg.stat)
    };
    let obs_stat_null = {
        let ranks = (cfg.stat == RandStat::Wilcoxon).then(|| average_ranks(&y_null));
        eval_stat(&y_null, ranks.as_deref(), &d_win, cfg.stat)
    };

    // If fuzzy, point estimate is Wald ratio (DiffMeans_Y / DiffMeans_T)
    let point_est = if !t_win.is_empty() {
        let fs = eval_stat(&t_win, None, &d_win, RandStat::DiffMeans);
        if fs.abs() < 1e-12 {
            return Err(RddiagError::SingularMatrix(
                "fuzzy first-stage jump inside window is zero".into(),
            ));
        }
        eval_stat(&y_adj, None, &d_win, RandStat::DiffMeans) / fs
    } else {
        obs_stat_raw
    };

    let exact = comb_capped(n_w, n_right, cfg.exact_threshold);
    let used_exact = exact.is_some();
    let m_perms = exact.unwrap_or(cfg.reps);
    if m_perms == 0 {
        return Err(RddiagError::InvalidInput(
            "positive reps required outside exact enumeration".into(),
        ));
    }
    let p_value_for_tau0 = |tau0: f64| -> (f64, f64, f64) {
        let y_shift: Vec<f64> = (0..n_w).map(|i| y_adj[i] - tau0 * treat_vec[i]).collect();
        let ranks = (cfg.stat == RandStat::Wilcoxon).then(|| average_ranks(&y_shift));
        let t_obs = eval_stat(&y_shift, ranks.as_deref(), &d_win, cfg.stat);
        let mut ge = 0usize;
        let mut le = 0usize;
        let mut abs_ge = 0usize;
        let abs_obs = t_obs.abs();
        let mut order = Vec::new();
        if cfg.stat == RandStat::KolmogorovSmirnov {
            order = crate::stats::argsort(&y_shift);
        }
        assignments(n_w, n_right, m_perms, cfg.seed, used_exact, |mask| {
            let t_perm = if order.is_empty() {
                eval_stat(&y_shift, ranks.as_deref(), mask, cfg.stat)
            } else {
                ks(&y_shift, mask, &order, n_right)
            };
            if t_perm >= t_obs - 1e-13 {
                ge += 1;
            }
            if t_perm <= t_obs + 1e-13 {
                le += 1;
            }
            if t_perm.abs() >= abs_obs - 1e-13 {
                abs_ge += 1;
            }
        });
        let add = f64::from(!used_exact);
        let prob = |count: usize| (count as f64 + add) / (m_perms as f64 + add);
        (prob(abs_ge), prob(ge), prob(le))
    };

    let (p_two, p_greater, p_less) = p_value_for_tau0(cfg.tau_null);

    // Asymptotic Welch / Wilcoxon p-value
    let p_asymp = match cfg.stat {
        RandStat::DiffMeans | RandStat::LocalLinearCovariateAdj => {
            let y1: Vec<f64> = (0..n_w).filter(|&i| d_win[i]).map(|i| y_null[i]).collect();
            let y0: Vec<f64> = (0..n_w).filter(|&i| !d_win[i]).map(|i| y_null[i]).collect();
            let v1 = variance(&y1) / (y1.len() as f64);
            let v0 = variance(&y0) / (y0.len() as f64);
            let se = (v1 + v0).sqrt();
            if se > 1e-15 {
                let df = (v1 + v0).powi(2)
                    / (v1 * v1 / (n_right - 1) as f64 + v0 * v0 / (n_left - 1) as f64);
                t_two_sided_pval(obs_stat_null / se, df)
            } else {
                f64::from(obs_stat_null == 0.0)
            }
        }
        RandStat::Wilcoxon => {
            let n1f = n_right as f64;
            let n0f = n_left as f64;
            let nf = n_w as f64;
            let sd_w = (n1f * n0f * variance(&average_ranks(&y_null)) / nf).sqrt();
            if sd_w > 1e-15 {
                2.0 * norm_cdf(-(obs_stat_null / sd_w).abs())
            } else {
                1.0
            }
        }
        RandStat::KolmogorovSmirnov => {
            let n_eff = ((n_left * n_right) as f64) / (n_w as f64);
            let z = obs_stat_null * n_eff.sqrt();
            let mut sum = 0.0;
            for k in 1..=50 {
                let kf = k as f64;
                let term = (-2.0 * kf * kf * z * z).exp();
                if k % 2 == 1 {
                    sum += term;
                } else {
                    sum -= term;
                }
            }
            if z < 0.1 {
                1.0
            } else {
                (2.0 * sum).clamp(0.0, 1.0)
            }
        }
    };

    // Inverted Hodges-Lehmann CI & median estimate
    let (hl_est, ci_low, ci_high) = if cfg.compute_ci && cfg.stat != RandStat::KolmogorovSmirnov {
        let mut y1: Vec<f64> = (0..n_w).filter(|&i| d_win[i]).map(|i| y_adj[i]).collect();
        let mut y0: Vec<f64> = (0..n_w).filter(|&i| !d_win[i]).map(|i| y_adj[i]).collect();
        let sd_pool = (variance(&y1).max(1e-8) + variance(&y0).max(1e-8)).sqrt();
        let se_approx = sd_pool / ((n_left.min(n_right) as f64).sqrt()).max(1.0);
        let z_init = norm_ppf(1.0 - 0.5 * cfg.alpha)?;
        let step = (z_init * se_approx * 2.5).max(sd_pool * 0.25);

        let hl = if cfg.stat == RandStat::Wilcoxon && t_win.is_empty() {
            // Exact Hodges-Lehmann pairwise median
            y1.sort_by(f64::total_cmp);
            y0.sort_by(f64::total_cmp);
            let mut diffs = Vec::with_capacity(y1.len() * y0.len());
            for &a in &y1 {
                for &b in &y0 {
                    diffs.push(a - b);
                }
            }
            diffs.sort_by(f64::total_cmp);
            let m = diffs.len();
            if m % 2 == 1 {
                diffs[m / 2]
            } else {
                0.5 * (diffs[m / 2 - 1] + diffs[m / 2])
            }
        } else {
            point_est
        };

        // Check if Fisher test can ever reject at level `alpha`
        let min_achievable_p = 1.0 / (m_perms as f64 + f64::from(!used_exact));
        if min_achievable_p >= cfg.alpha {
            (Some(hl), None, None)
        } else {
            // Find CI bounds by bracketing + bisection on p_value(tau0) >= alpha;
            // return None if a bound remains unbounded after bracket expansion.
            let mut lo_out = hl - step;
            let mut lo_found = false;
            for _ in 0..24 {
                if p_value_for_tau0(lo_out).0 < cfg.alpha {
                    lo_found = true;
                    break;
                }
                lo_out -= step;
            }
            let ci_lo = if lo_found {
                let mut a_lo = lo_out;
                let mut b_lo = hl;
                for _ in 0..32 {
                    let mid = 0.5 * (a_lo + b_lo);
                    if p_value_for_tau0(mid).0 >= cfg.alpha {
                        b_lo = mid;
                    } else {
                        a_lo = mid;
                    }
                }
                Some(b_lo)
            } else {
                None
            };

            let mut hi_out = hl + step;
            let mut hi_found = false;
            for _ in 0..24 {
                if p_value_for_tau0(hi_out).0 < cfg.alpha {
                    hi_found = true;
                    break;
                }
                hi_out += step;
            }
            let ci_hi = if hi_found {
                let mut a_hi = hl;
                let mut b_hi = hi_out;
                for _ in 0..32 {
                    let mid = 0.5 * (a_hi + b_hi);
                    if p_value_for_tau0(mid).0 >= cfg.alpha {
                        a_hi = mid;
                    } else {
                        b_hi = mid;
                    }
                }
                Some(a_hi)
            } else {
                None
            };

            (Some(hl), ci_lo, ci_hi)
        }
    } else {
        (None, None, None)
    };

    Ok(RdRandInfResult {
        cutoff: cfg.cutoff,
        w_left: cfg.w_left,
        w_right: cfg.w_right,
        n_left,
        n_right,
        obs_stat: point_est,
        p_value_two_sided: p_two,
        p_value_greater: p_greater,
        p_value_less: p_less,
        p_value_asymp: p_asymp,
        permutations_used: m_perms,
        used_exact,
        hl_estimate: hl_est,
        ci_low,
        ci_high,
    })
}

/// Configuration for `rdwinselect`.
#[derive(Debug, Clone)]
pub struct RdWinSelectConfig {
    /// Cutoff `c`.
    pub cutoff: f64,
    /// Minimum observations per side for initial window (when `windows` empty).
    pub obs_min: usize,
    /// Observations added per side at each step (when `windows` empty).
    pub obs_step: usize,
    /// Maximum candidate windows to evaluate (when `windows` empty).
    pub n_windows: usize,
    /// Optional explicit symmetric half-window widths `w > 0`.
    pub windows: Vec<f64>,
    /// Minimum covariate p-value threshold for balance acceptance (default `0.15`).
    pub level: f64,
    /// Number of Fisher permutations per covariate test (`0` = asymptotic only, default `500`).
    pub reps: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for RdWinSelectConfig {
    fn default() -> Self {
        Self {
            cutoff: 0.0,
            obs_min: 10,
            obs_step: 5,
            n_windows: 20,
            windows: Vec::new(),
            level: 0.15,
            reps: 500,
            seed: 666,
        }
    }
}

/// Diagnostics for a single candidate window in `rdwinselect`.
#[derive(Debug, Clone)]
pub struct WinSelectRow {
    /// Window half-width `w` (`[cutoff - w, cutoff + w]`).
    pub w: f64,
    /// Control observation count inside window.
    pub n_left: usize,
    /// Treated observation count inside window.
    pub n_right: usize,
    /// Minimum balance p-value across all covariates (Fisher if `reps > 0`, else asymptotic).
    pub min_p_value: f64,
    /// Index of covariate with lowest p-value.
    pub min_p_covariate: usize,
    /// Hotelling `T^2` joint balance test statistic across all covariates.
    pub hotelling_t2: f64,
    /// Hotelling `T^2` F-test p-value.
    pub hotelling_p: f64,
}

/// Result of `rdwinselect`.
#[derive(Debug, Clone)]
pub struct RdWinSelectResult {
    /// Cutoff `c`.
    pub cutoff: f64,
    /// Selected recommended half-window `w*`.
    pub selected_w: f64,
    /// Left boundary `cutoff - w*`.
    pub selected_w_left: f64,
    /// Right boundary `cutoff + w*`.
    pub selected_w_right: f64,
    /// Index of selected window in `rows`.
    pub selected_index: usize,
    /// All evaluated nested windows in ascending order.
    pub rows: Vec<WinSelectRow>,
}

/// Computes Hotelling two-sample `T^2` and corresponding F-test p-value across covariate matrix.
fn hotelling_t2_test(covs_win: &[Vec<f64>], d_win: &[bool]) -> Result<(f64, f64), RddiagError> {
    let m = covs_win.len();
    let n = d_win.len();
    let n1 = d_win.iter().filter(|&&b| b).count();
    let n0 = n - n1;
    if m == 0 || n <= m + 2 || n0 < 2 || n1 < 2 {
        return Err(RddiagError::InsufficientData(
            "insufficient degrees of freedom for Hotelling test".into(),
        ));
    }

    let mut diff = vec![0.0; m];
    let mut m0 = vec![0.0; m];
    let mut m1 = vec![0.0; m];
    for j in 0..m {
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        for i in 0..n {
            if d_win[i] {
                s1 += covs_win[j][i];
            } else {
                s0 += covs_win[j][i];
            }
        }
        m0[j] = s0 / (n0 as f64);
        m1[j] = s1 / (n1 as f64);
        diff[j] = m1[j] - m0[j];
    }

    let mut s_pool = vec![0.0; m * m];
    for i in 0..n {
        let means = if d_win[i] { &m1 } else { &m0 };
        for a in 0..m {
            let da = covs_win[a][i] - means[a];
            for b in a..m {
                s_pool[a * m + b] += da * (covs_win[b][i] - means[b]);
            }
        }
    }
    let denom = (n - 2) as f64;
    for a in 0..m {
        for b in a..m {
            s_pool[a * m + b] /= denom;
            s_pool[b * m + a] = s_pool[a * m + b];
        }
    }
    let inv = invert_matrix(&s_pool, m)?;
    let mut quad = 0.0;
    for a in 0..m {
        for b in 0..m {
            quad += diff[a] * inv[a * m + b] * diff[b];
        }
    }
    let t2 = ((n0 * n1) as f64 / (n as f64)) * quad.max(0.0);
    let mf = m as f64;
    let nf = n as f64;
    let f_stat = ((nf - mf - 1.0) / (mf * (nf - 2.0))) * t2;
    let p_val = f_sf(f_stat, mf, nf - mf - 1.0);
    Ok((t2, p_val))
}

/// Runs `rdwinselect` nested covariate-balance window selection.
pub fn rdwinselect(
    x: &[f64],
    covs: &[Vec<f64>],
    cfg: &RdWinSelectConfig,
) -> Result<RdWinSelectResult, RddiagError> {
    validate_finite("x", x)?;
    if !cfg.cutoff.is_finite()
        || !(cfg.level > 0.0 && cfg.level < 1.0)
        || cfg.windows.iter().any(|w| !w.is_finite() || *w <= 0.0)
        || (cfg.windows.is_empty() && (cfg.obs_min < 2 || cfg.obs_step == 0))
    {
        return Err(RddiagError::InvalidInput(
            "invalid window parameters".into(),
        ));
    }
    if covs.is_empty() {
        return Err(RddiagError::InvalidInput(
            "rdwinselect requires at least one covariate column".into(),
        ));
    }
    let n = x.len();
    for (j, c) in covs.iter().enumerate() {
        if c.len() != n {
            return Err(RddiagError::InvalidInput(format!(
                "covariate {j} length differs from x"
            )));
        }
        validate_finite("cov", c)?;
    }

    let candidate_ws: Vec<f64> = if !cfg.windows.is_empty() {
        let mut ws = cfg.windows.clone();
        ws.sort_by(f64::total_cmp);
        ws.dedup();
        ws
    } else {
        let mut dl: Vec<f64> = x
            .iter()
            .filter(|&&v| v < cfg.cutoff)
            .map(|&v| (cfg.cutoff - v).abs())
            .collect();
        let mut dr: Vec<f64> = x
            .iter()
            .filter(|&&v| v >= cfg.cutoff)
            .map(|&v| (v - cfg.cutoff).abs())
            .collect();
        dl.sort_by(f64::total_cmp);
        dr.sort_by(f64::total_cmp);
        if dl.len() < cfg.obs_min || dr.len() < cfg.obs_min {
            return Err(RddiagError::InsufficientData(
                "fewer than obs_min observations on one side of cutoff".into(),
            ));
        }
        let mut ws = Vec::with_capacity(cfg.n_windows.min(n));
        for step in 0..cfg.n_windows {
            let k = cfg
                .obs_min
                .saturating_add(step.saturating_mul(cfg.obs_step));
            if k > dl.len() || k > dr.len() {
                break;
            }
            let w = dl[k - 1].max(dr[k - 1]) + 1e-12;
            if ws.last().is_none_or(|&prev| w > prev + 1e-12) {
                ws.push(w);
            }
        }
        ws
    };

    if candidate_ws.is_empty() {
        return Err(RddiagError::InsufficientData(
            "no valid candidate windows generated".into(),
        ));
    }

    let mut rows = Vec::with_capacity(candidate_ws.len());
    let mut rng = Rng::from_seed(cfg.seed);

    for &w in &candidate_ws {
        let mut win_idx = Vec::new();
        let mut d_win = Vec::new();
        let mut nl = 0usize;
        let mut nr = 0usize;
        for (i, &xi) in x.iter().enumerate() {
            if xi >= cfg.cutoff - w && xi <= cfg.cutoff + w {
                let tr = xi >= cfg.cutoff;
                win_idx.push(i);
                d_win.push(tr);
                if tr {
                    nr += 1;
                } else {
                    nl += 1;
                }
            }
        }
        if nl < 2 || nr < 2 {
            continue;
        }
        let covs_win: Vec<Vec<f64>> = covs
            .iter()
            .map(|c| win_idx.iter().map(|&i| c[i]).collect())
            .collect();

        let (t2, t2_p) = hotelling_t2_test(&covs_win, &d_win)?;
        let n_w = d_win.len();

        let mut min_p = 1.0_f64;
        let mut min_cov = 0usize;

        if cfg.reps > 0 {
            let mut base: Vec<_> = (0..n_w).map(|i| i < nr).collect();
            let obs: Vec<_> = covs_win
                .iter()
                .map(|col| eval_stat(col, None, &d_win, RandStat::DiffMeans).abs())
                .collect();
            let mut cnt = vec![1usize; obs.len()];
            for _ in 0..cfg.reps {
                rng.shuffle(&mut base);
                for (j, col) in covs_win.iter().enumerate() {
                    cnt[j] += usize::from(
                        eval_stat(col, None, &base, RandStat::DiffMeans).abs() >= obs[j] - 1e-13,
                    );
                }
            }
            for (j, &hits) in cnt.iter().enumerate() {
                let pj = hits as f64 / (cfg.reps as f64 + 1.0);
                if pj < min_p {
                    min_p = pj;
                    min_cov = j;
                }
            }
        } else {
            for (j, col) in covs_win.iter().enumerate() {
                let c1: Vec<f64> = (0..n_w).filter(|&i| d_win[i]).map(|i| col[i]).collect();
                let c0: Vec<f64> = (0..n_w).filter(|&i| !d_win[i]).map(|i| col[i]).collect();
                let diff = mean(&c1) - mean(&c0);
                let se =
                    (variance(&c1) / (c1.len() as f64) + variance(&c0) / (c0.len() as f64)).sqrt();
                let pj = if se > 1e-15 {
                    let v1 = variance(&c1) / nr as f64;
                    let v0 = variance(&c0) / nl as f64;
                    let df =
                        (v1 + v0).powi(2) / (v1 * v1 / (nr - 1) as f64 + v0 * v0 / (nl - 1) as f64);
                    t_two_sided_pval(diff / se, df)
                } else {
                    f64::from(diff == 0.0)
                };
                if pj < min_p {
                    min_p = pj;
                    min_cov = j;
                }
            }
        }

        rows.push(WinSelectRow {
            w,
            n_left: nl,
            n_right: nr,
            min_p_value: min_p,
            min_p_covariate: min_cov,
            hotelling_t2: t2,
            hotelling_p: t2_p,
        });
    }

    if rows.is_empty() {
        return Err(RddiagError::InsufficientData(
            "no candidate window contained >= 2 observations on both sides".into(),
        ));
    }

    // Select largest contiguous nested window starting from index 0 where min_p_value >= level
    if rows[0].min_p_value < cfg.level {
        return Err(RddiagError::InsufficientData(
            "first eligible window fails balance, no window selected".into(),
        ));
    }
    let mut sel_idx = 0usize;
    for (idx, row) in rows.iter().enumerate() {
        if row.min_p_value >= cfg.level {
            sel_idx = idx;
        } else {
            break;
        }
    }
    let selected_w = rows[sel_idx].w;

    Ok(RdWinSelectResult {
        cutoff: cfg.cutoff,
        selected_w,
        selected_w_left: cfg.cutoff - selected_w,
        selected_w_right: cfg.cutoff + selected_w,
        selected_index: sel_idx,
        rows,
    })
}

/// Configuration for Rosenbaum sensitivity bounds (`rdsensitivity`).
#[derive(Debug, Clone)]
pub struct RdSensitivityConfig {
    /// Cutoff `c`.
    pub cutoff: f64,
    /// Candidate half-windows `w > 0` (`[c - w, c + w]`).
    pub windows: Vec<f64>,
    /// Grid of Rosenbaum odds sensitivity parameters `Gamma >= 1.0`.
    pub gammas: Vec<f64>,
    /// Score statistic (`Wilcoxon` or `DiffMeans`).
    pub stat: RandStat,
}

impl Default for RdSensitivityConfig {
    fn default() -> Self {
        Self {
            cutoff: 0.0,
            windows: vec![0.5],
            gammas: vec![1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
            stat: RandStat::Wilcoxon,
        }
    }
}

/// Single `(window, gamma)` sensitivity bound entry.
#[derive(Debug, Clone)]
pub struct SensitivityRow {
    /// Window half-width `w`.
    pub w: f64,
    /// Rosenbaum `Gamma >= 1.0`.
    pub gamma: f64,
    /// Control count inside window.
    pub n_left: usize,
    /// Treated count inside window.
    pub n_right: usize,
    /// Lower bound p-value `p^-(Gamma)` (for two-sided/directional robustness).
    pub p_lower: f64,
    /// Upper bound p-value `p^+(Gamma)` (worst-case p-value under hidden bias `Gamma`).
    pub p_upper: f64,
}

/// Result of `rdsensitivity`.
#[derive(Debug, Clone)]
pub struct RdSensitivityResult {
    /// Cutoff `c`.
    pub cutoff: f64,
    /// All `(window, gamma)` Rosenbaum bound entries.
    pub rows: Vec<SensitivityRow>,
}

/// Log binomial coefficient `ln C(n, k)`.
fn ln_comb(n: usize, k: usize) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    let nf = n as f64;
    let kf = k as f64;
    ln_gamma(nf + 1.0) - ln_gamma(kf + 1.0) - ln_gamma(nf - kf + 1.0)
}

/// Computes exact moments `(E[M1], E[M1^2])` of Fisher's Noncentral Hypergeometric distribution
/// with total `n`, target group `k`, draws `m`, and odds ratio `gamma`.
fn fnch_moments(n: usize, k: usize, m: usize, gamma: f64) -> (f64, f64) {
    let j_min = (m + k).saturating_sub(n);
    let j_max = m.min(k);
    if j_min == j_max {
        let jf = j_min as f64;
        return (jf, jf * jf);
    }
    let ln_g = gamma.ln();
    let mut log_w = Vec::with_capacity(j_max - j_min + 1);
    let mut max_lw = f64::NEG_INFINITY;
    for j in j_min..=j_max {
        let lw = ln_comb(k, j) + ln_comb(n - k, m - j) + (j as f64) * ln_g;
        if lw > max_lw {
            max_lw = lw;
        }
        log_w.push(lw);
    }
    let mut z = 0.0;
    let mut e1 = 0.0;
    let mut e2 = 0.0;
    for (idx, &lw) in log_w.iter().enumerate() {
        let j = (j_min + idx) as f64;
        let w = (lw - max_lw).exp();
        z += w;
        e1 += j * w;
        e2 += j * j * w;
    }
    (e1 / z, e2 / z)
}

/// Computes normal-approximation Rosenbaum upper and lower p-value bounds for `T = sum D_i q_i`
/// across sorted scores `q` under sensitivity parameter `Gamma >= 1.0`.
fn rosenbaum_bounds_for_scores(q_sorted: &[f64], t_obs: f64, m: usize, gamma: f64) -> (f64, f64) {
    let n = q_sorted.len();
    if n < 4 || m == 0 || m == n {
        return (1.0, 1.0);
    }
    // Precompute prefix sums of q and q^2 for O(1) stratum stats
    let mut pref1 = vec![0.0; n + 1];
    let mut pref2 = vec![0.0; n + 1];
    for i in 0..n {
        pref1[i + 1] = pref1[i] + q_sorted[i];
        pref2[i + 1] = pref2[i] + q_sorted[i] * q_sorted[i];
    }
    let total1 = pref1[n];
    let total2 = pref2[n];

    let eval_k = |k: usize, g: f64| -> (f64, f64) {
        // Bottom n - k items (group 0), top k items (group 1)
        let n0 = n - k;
        let sum0 = pref1[n0];
        let sum0_sq = pref2[n0];
        let sum1 = total1 - sum0;
        let sum1_sq = total2 - sum0_sq;
        let mu0 = sum0 / (n0 as f64);
        let mu1 = sum1 / (k as f64);
        let s0_sq = if n0 > 1 {
            ((sum0_sq - sum0 * sum0 / (n0 as f64)) / ((n0 - 1) as f64)).max(0.0)
        } else {
            0.0
        };
        let s1_sq = if k > 1 {
            ((sum1_sq - sum1 * sum1 / (k as f64)) / ((k - 1) as f64)).max(0.0)
        } else {
            0.0
        };

        let (em1, em1_sq) = fnch_moments(n, k, m, g);
        let vm1 = (em1_sq - em1 * em1).max(0.0);
        let exp_t = (m as f64) * mu0 + em1 * (mu1 - mu0);
        // E[M1*(k - M1)/k] = (k*E[M1] - E[M1^2])/k
        let f1 = ((k as f64) * em1 - em1_sq) / (k as f64);
        // E[(m - M1)*(n0 - m + M1)/n0]
        let em0 = (m as f64) - em1;
        let em0_sq = (m as f64).powi(2) - 2.0 * (m as f64) * em1 + em1_sq;
        let f0 = ((n0 as f64) * em0 - em0_sq) / (n0 as f64);
        let var_t = (mu1 - mu0).powi(2) * vm1 + f1 * s1_sq + f0 * s0_sq;
        (exp_t, var_t.max(1e-12).sqrt())
    };

    if (gamma - 1.0).abs() < 1e-12 {
        let (mu, sd) = eval_k(1, 1.0);
        let z = ((t_obs - mu) / sd).abs();
        let p = 2.0 * norm_cdf(-z);
        return (p, p);
    }

    // Worst-case upper p-value: maximize P(T >= |t_obs| centered) => minimize z_stat under Gamma
    let (mu_base, _) = eval_k(1, 1.0);
    let positive_dir = t_obs >= mu_base;

    let mut max_p_dir = 0.0_f64;
    let mut min_p_dir = 1.0_f64;
    for k in 1..n {
        // Upper bound in positive direction (top k favored by Gamma)
        let (mu_hi, sd_hi) = eval_k(k, gamma);
        // Lower bound (top k disfavored by 1/Gamma)
        let (mu_lo, sd_lo) = eval_k(k, 1.0 / gamma);
        let (p_hi, p_lo) = if positive_dir {
            (
                norm_cdf((mu_hi - t_obs) / sd_hi),
                norm_cdf((mu_lo - t_obs) / sd_lo),
            )
        } else {
            (
                norm_cdf((t_obs - mu_lo) / sd_lo),
                norm_cdf((t_obs - mu_hi) / sd_hi),
            )
        };
        if p_hi > max_p_dir {
            max_p_dir = p_hi;
        }
        if p_lo < min_p_dir {
            min_p_dir = p_lo;
        }
    }
    let p_upper = (2.0 * max_p_dir).min(1.0);
    let p_lower = (2.0 * min_p_dir).min(1.0);
    (p_lower, p_upper)
}

/// Runs Rosenbaum sensitivity analysis (`rdsensitivity`) over `(windows, gammas)`.
pub fn rdsensitivity(
    x: &[f64],
    y: &[f64],
    cfg: &RdSensitivityConfig,
) -> Result<RdSensitivityResult, RddiagError> {
    validate_finite("x", x)?;
    validate_finite("y", y)?;
    if x.len() != y.len() {
        return Err(RddiagError::InvalidInput("x and y lengths differ".into()));
    }
    if cfg.windows.is_empty() || cfg.gammas.is_empty() {
        return Err(RddiagError::InvalidInput(
            "windows and gammas must be non-empty".into(),
        ));
    }
    for &g in &cfg.gammas {
        if g < 1.0 || !g.is_finite() {
            return Err(RddiagError::InvalidInput(format!(
                "Rosenbaum Gamma must be >= 1.0, got {g}"
            )));
        }
    }

    let mut rows = Vec::with_capacity(cfg.windows.len() * cfg.gammas.len());
    for &w in &cfg.windows {
        if w <= 0.0 || !w.is_finite() {
            return Err(RddiagError::InvalidInput(format!(
                "window width must be positive, got {w}"
            )));
        }
        let mut y_win = Vec::new();
        let mut d_win = Vec::new();
        let mut nl = 0usize;
        let mut nr = 0usize;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if xi >= cfg.cutoff - w && xi <= cfg.cutoff + w {
                let tr = xi >= cfg.cutoff;
                y_win.push(yi);
                d_win.push(tr);
                if tr {
                    nr += 1;
                } else {
                    nl += 1;
                }
            }
        }
        if nl < 2 || nr < 2 {
            return Err(RddiagError::InsufficientData(format!(
                "insufficient observations in sensitivity window w={w}"
            )));
        }
        let scores: Vec<f64> = match cfg.stat {
            RandStat::Wilcoxon => average_ranks(&y_win),
            _ => y_win.clone(),
        };
        let t_obs: f64 = scores
            .iter()
            .zip(d_win.iter())
            .filter(|&(_, &tr)| tr)
            .map(|(&q, _)| q)
            .sum();
        let mut q_sorted = scores;
        q_sorted.sort_by(f64::total_cmp);

        for &gamma in &cfg.gammas {
            let (p_lower, p_upper) = rosenbaum_bounds_for_scores(&q_sorted, t_obs, nr, gamma);
            rows.push(SensitivityRow {
                w,
                gamma,
                n_left: nl,
                n_right: nr,
                p_lower,
                p_upper,
            });
        }
    }

    Ok(RdSensitivityResult {
        cutoff: cfg.cutoff,
        rows,
    })
}
