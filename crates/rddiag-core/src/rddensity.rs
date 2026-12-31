//! Boundary-adaptive local-polynomial density manipulation tests
//! (`rddensity`: Cattaneo, Jansson & Ma 2020 *JASA*; plus McCrary 2008 *J. Econometrics*).

use crate::error::RddiagError;
use crate::linalg::{gauss_legendre_01, invert_matrix, solve_wls, Kernel};
use crate::stats::{argsort, binom_test_two_sided, norm_cdf, quantile, validate_finite, variance};

/// Model restriction mode for `rddensity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitSelect {
    /// Separate local-polynomial EDF fits on left and right of cutoff.
    Unrestricted,
    /// Joint local-polynomial EDF fit imposing continuity of `F(c)` (and higher derivatives `k >= 2`).
    Restricted,
}

impl FitSelect {
    /// Parses `unrestricted` or `restricted`.
    pub fn parse(s: &str) -> Result<Self, RddiagError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "unrestricted" | "unrest" => Ok(Self::Unrestricted),
            "restricted" | "rest" => Ok(Self::Restricted),
            other => Err(RddiagError::InvalidInput(format!(
                "unknown fitselect '{other}', expected unrestricted or restricted"
            ))),
        }
    }

    /// String representation.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unrestricted => "unrestricted",
            Self::Restricted => "restricted",
        }
    }
}

/// Variance estimation method for `rddensity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VceMethod {
    /// Linearized influence-function jackknife.
    Jackknife,
    /// Exact delete-one jackknife, holding both bandwidths fixed.
    LeaveOneOut,
    /// Asymptotic plug-in variance estimator using kernel constants.
    Plugin,
}

impl VceMethod {
    /// Parses `jackknife`, `loo` or `plugin`.
    pub fn parse(s: &str) -> Result<Self, RddiagError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "jackknife" | "jk" => Ok(Self::Jackknife),
            "loo" => Ok(Self::LeaveOneOut),
            "plugin" | "plug-in" => Ok(Self::Plugin),
            other => Err(RddiagError::InvalidInput(format!(
                "unknown vce '{other}', expected jackknife, loo or plugin"
            ))),
        }
    }

    /// String representation.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Jackknife => "jackknife",
            Self::LeaveOneOut => "loo",
            Self::Plugin => "plugin",
        }
    }
}

/// Bandwidth selection criterion for `rddensity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BwSelect {
    /// Separate MSE-optimal bandwidths `(h_left, h_right)`.
    Each,
    /// Combined regularized MSE-optimal bandwidth `min(h_sum, h_diff)`.
    Comb,
    /// Common bandwidth minimizing MSE of `f_+(c) + f_-(c)`.
    Sum,
    /// Common bandwidth minimizing MSE of `f_+(c) - f_-(c)`.
    Diff,
}

impl BwSelect {
    /// Parses `each`, `comb`, `sum`, or `diff`.
    pub fn parse(s: &str) -> Result<Self, RddiagError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "each" => Ok(Self::Each),
            "comb" => Ok(Self::Comb),
            "sum" => Ok(Self::Sum),
            "diff" => Ok(Self::Diff),
            other => Err(RddiagError::InvalidInput(format!(
                "unknown bwselect '{other}', expected each, comb, sum, or diff"
            ))),
        }
    }

    /// String representation.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Each => "each",
            Self::Comb => "comb",
            Self::Sum => "sum",
            Self::Diff => "diff",
        }
    }
}

/// Configuration for `rddensity` (Cattaneo, Jansson & Ma 2020).
#[derive(Debug, Clone)]
pub struct RdDensityConfig {
    /// Cutoff threshold `c`.
    pub cutoff: f64,
    /// Polynomial order `p` for density point estimation (default `2`).
    pub p: usize,
    /// Polynomial order `q` for bias-corrected inference (default `p + 1`).
    pub q: usize,
    /// Kernel function (default `Triangular`).
    pub kernel: Kernel,
    /// Restricted vs Unrestricted CDF continuity model.
    pub fit_select: FitSelect,
    /// Variance estimator (`Jackknife` or `Plugin`).
    pub vce: VceMethod,
    /// MSE-optimal bandwidth selector (`Each`, `Comb`, `Sum`, `Diff`).
    pub bw_select: BwSelect,
    /// Optional manual left bandwidth `h_left`.
    pub h_left: Option<f64>,
    /// Optional manual right bandwidth `h_right`.
    pub h_right: Option<f64>,
    /// Whether to apply CJM variance-regularization to MSE bandwidth denominators.
    pub regularize: bool,
    /// Whether to aggregate ties/mass points when evaluating the EDF.
    pub mass_points: bool,
    /// Optional binomial local-randomization window radii around `c`.
    pub binomial_windows: Vec<f64>,
    /// Null treatment assignment probability `q_binom` for binomial check (default `0.5`).
    pub binomial_prob: f64,
}

impl Default for RdDensityConfig {
    fn default() -> Self {
        Self {
            cutoff: 0.0,
            p: 2,
            q: 3,
            kernel: Kernel::Triangular,
            fit_select: FitSelect::Unrestricted,
            vce: VceMethod::Jackknife,
            bw_select: BwSelect::Comb,
            h_left: None,
            h_right: None,
            regularize: true,
            mass_points: true,
            binomial_windows: Vec::new(),
            binomial_prob: 0.5,
        }
    }
}

/// Binomial local-randomization manipulation check inside a window `[c - w, c + w]`.
#[derive(Debug, Clone)]
pub struct BinomialCheckRow {
    /// Half-window width `w`.
    pub window: f64,
    /// Left observation count inside `[c - w, c)`.
    pub n_left: usize,
    /// Right observation count inside `[c, c + w]`.
    pub n_right: usize,
    /// Exact two-sided binomial test p-value.
    pub p_value: f64,
}

/// Result of `rddensity` (Cattaneo, Jansson & Ma 2020).
#[derive(Debug, Clone)]
pub struct RdDensityResult {
    /// Cutoff `c`.
    pub cutoff: f64,
    /// Total observations `N`.
    pub n_total: usize,
    /// Total observations left of cutoff (`X < c`).
    pub n_left: usize,
    /// Total observations right of cutoff (`X >= c`).
    pub n_right: usize,
    /// Effective observations left inside `h_left`.
    pub n_eff_left: usize,
    /// Effective observations right inside `h_right`.
    pub n_eff_right: usize,
    /// Selected or provided left bandwidth `h_left`.
    pub h_left: f64,
    /// Selected or provided right bandwidth `h_right`.
    pub h_right: f64,
    /// Estimated left boundary density `f_-(c)` (order `p`).
    pub f_left: f64,
    /// Estimated right boundary density `f_+(c)` (order `p`).
    pub f_right: f64,
    /// Standard error of `f_-(c)` (order `p`).
    pub se_left: f64,
    /// Standard error of `f_+(c)` (order `p`).
    pub se_right: f64,
    /// Density difference `f_+(c) - f_-(c)` (at test order `q`).
    pub diff_q: f64,
    /// Standard error of `f_+(c) - f_-(c)` (at test order `q`).
    pub se_diff_q: f64,
    /// Manipulation test statistic `T = (f_+ - f_-) / se`.
    pub t_stat: f64,
    /// Two-sided asymptotic normal p-value.
    pub p_value: f64,
    /// Binomial local-randomization check rows.
    pub binomial_checks: Vec<BinomialCheckRow>,
}

/// Computes exact CJM (2020) kernel constants `(var_const, bias_const)` on `[0, 1]` for order `p >= 1`.
///
/// `var_const = e_1^T Gamma_p^{-1} Omega_p Gamma_p^{-1} e_1` where `Omega_{ab} = \int_0^1 \int_0^1 min(u,v) u^a v^b K(u) K(v) du dv`.
/// `bias_const = e_1^T Gamma_p^{-1} B_p` where `B_a = \int_0^1 u^{p+1+a} K(u) du`.
pub fn cjm_kernel_constants(p: usize, kernel: Kernel) -> Result<(f64, f64), RddiagError> {
    if p == 0 || p > 10 {
        return Err(RddiagError::InvalidInput(
            "rddensity requires polynomial order p >= 1".into(),
        ));
    }
    let k = p + 1;
    let (nodes, weights) = gauss_legendre_01(24);
    let mut gamma = vec![0.0; k * k];
    let mut omega = vec![0.0; k * k];
    let mut bias_vec = vec![0.0; k];

    for (&u, &wu) in nodes.iter().zip(weights.iter()) {
        let ku = kernel.eval(u);
        let mut up = vec![1.0; 2 * k + 2];
        for j in 1..up.len() {
            up[j] = up[j - 1] * u;
        }
        for a in 0..k {
            bias_vec[a] += wu * up[a + p + 1] * ku;
            for b in 0..k {
                gamma[a * k + b] += wu * up[a + b] * ku;
            }
        }
        // Split inner integral at v = u so integrand is C^infinity on [0, u] and [u, 1]
        // Part 1: v = u * t in [0, u], dv = u dt, min(u, v) = v
        // Part 2: v = u + (1 - u) * t in [u, 1], dv = (1 - u) dt, min(u, v) = u
        let mut inner_b = vec![0.0; k];
        for (&t, &wt) in nodes.iter().zip(weights.iter()) {
            let v1 = u * t;
            let kv1 = kernel.eval(v1);
            let w1 = wt * u * v1 * kv1;
            let mut vp1 = 1.0;
            for ib in &mut inner_b {
                *ib += w1 * vp1;
                vp1 *= v1;
            }

            let v2 = u + (1.0 - u) * t;
            let kv2 = kernel.eval(v2);
            let w2 = wt * (1.0 - u) * u * kv2;
            let mut vp2 = 1.0;
            for ib in &mut inner_b {
                *ib += w2 * vp2;
                vp2 *= v2;
            }
        }
        for a in 0..k {
            let ua_ku = wu * up[a] * ku;
            for b in 0..k {
                omega[a * k + b] += ua_ku * inner_b[b];
            }
        }
    }
    let g_inv = invert_matrix(&gamma, k)?;
    // e_1^T G_inv Omega G_inv e_1 (row 1 of G_inv)
    let mut tmp = vec![0.0; k];
    for j in 0..k {
        let mut s = 0.0;
        for i in 0..k {
            s += g_inv[k + i] * omega[i * k + j];
        }
        tmp[j] = s;
    }
    let mut var_const = 0.0;
    for j in 0..k {
        var_const += tmp[j] * g_inv[k + j];
    }
    let mut bias_const = 0.0;
    for j in 0..k {
        bias_const += g_inv[k + j] * bias_vec[j];
    }
    Ok((var_const, bias_const))
}

struct SortedData {
    delete_one: bool,
    x_sorted: Vec<f64>,
    edf: Vec<f64>,
    mult: Vec<f64>,
    n_total: usize,
    n_left: usize,
    n_right: usize,
}

fn prepare_sorted_edf(
    x: &[f64],
    cutoff: f64,
    mass_points: bool,
) -> Result<SortedData, RddiagError> {
    validate_finite("x", x)?;
    let n_total = x.len();
    let order = argsort(x);
    let mut xs = Vec::with_capacity(n_total);
    let mut n_left = 0usize;
    let mut n_right = 0usize;
    for &idx in &order {
        let v = x[idx];
        xs.push(v);
        if v < cutoff {
            n_left += 1;
        } else {
            n_right += 1;
        }
    }
    if n_left < 5 || n_right < 5 {
        return Err(RddiagError::InsufficientData(format!(
            "need at least 5 observations on each side of cutoff {cutoff}, got ({n_left}, {n_right})"
        )));
    }

    if !mass_points {
        let edf: Vec<f64> = (1..=n_total)
            .map(|i| (i as f64) / (n_total as f64))
            .collect();
        let mult = vec![1.0; n_total];
        return Ok(SortedData {
            delete_one: false,
            x_sorted: xs,
            edf,
            mult,
            n_total,
            n_left,
            n_right,
        });
    }

    // Aggregate exact ties on the same side of cutoff while preserving true empirical CDF at each unique point
    let mut x_u = Vec::with_capacity(n_total);
    let mut edf_u = Vec::with_capacity(n_total);
    let mut mult_u = Vec::with_capacity(n_total);
    let mut i = 0usize;
    while i < n_total {
        let val = xs[i];
        let side = val >= cutoff;
        let mut j = i + 1;
        while j < n_total && (xs[j] - val).abs() == 0.0 && (xs[j] >= cutoff) == side {
            j += 1;
        }
        let count = (j - i) as f64;
        x_u.push(val);
        edf_u.push((j as f64) / (n_total as f64));
        mult_u.push(count);
        i = j;
    }

    Ok(SortedData {
        delete_one: false,
        x_sorted: x_u,
        edf: edf_u,
        mult: mult_u,
        n_total,
        n_left,
        n_right,
    })
}

impl SortedData {
    // Deleting j shifts the EDF numerator by -1 on the entire suffix.
    // Apply the suffix shift first, then remove one weighted observation
    // by Sherman-Morrison. Tied observations share one suffix and one row.
    fn adjust_deletions(
        &self,
        design: &[f64],
        weights: &[f64],
        indices: &[usize],
        bread: &[f64],
        resid: &mut [f64],
    ) -> Result<(), RddiagError> {
        if !self.delete_one {
            return Ok(());
        }
        let k = design.len() / indices.len();
        let n = self.n_total as f64;
        let mut suffix = vec![0.0; k];
        for i in (0..indices.len()).rev() {
            let row = &design[i * k..(i + 1) * k];
            for (v, &z) in suffix.iter_mut().zip(row) {
                *v += weights[i] * z;
            }
            let mut leverage = 0.0;
            let mut shift = 0.0;
            for (j, r) in bread.chunks_exact(k).enumerate() {
                let v = r.iter().zip(row).map(|(a, b)| a * b).sum::<f64>();
                leverage += v * row[j];
                shift += v * suffix[j];
            }
            let remaining = 1.0 - leverage * weights[i] / self.mult[indices[i]];
            if remaining <= 1e-12 {
                return Err(RddiagError::SingularMatrix(
                    "delete-one density fit loses rank".into(),
                ));
            }
            resid[i] = (resid[i] + (shift - 1.0) / n) / remaining;
        }
        Ok(())
    }
}

struct SideEdfFit {
    /// Derivatives `[F(c), f(c), f'(c), ..., f^{(p-1)}(c)]` (unscaled polynomial coeffs `[beta_0, beta_1, ...]`).
    beta: Vec<f64>,
    /// Density estimate `f(c) = beta_1`.
    f_hat: f64,
    /// Jackknife SE of `f(c)`.
    se_jk: f64,
    /// Plug-in asymptotic SE of `f(c)`.
    se_plugin: f64,
    /// Full influence vector over `data.x_sorted.len()` unique points (sum `mult_j * psi_j^2 / (n*(n-1))`).
    psi_jk: Vec<f64>,
    /// Effective raw observations inside bandwidth.
    n_eff: usize,
}

fn fit_edf_side(
    data: &SortedData,
    cutoff: f64,
    h: f64,
    p: usize,
    kernel: Kernel,
    is_right: bool,
    var_const: f64,
) -> Result<SideEdfFit, RddiagError> {
    if h <= 0.0 || !h.is_finite() {
        return Err(RddiagError::InvalidInput(format!(
            "bandwidth must be positive, got {h}"
        )));
    }
    let m = data.x_sorted.len();
    let k = p + 1;
    let mut act_pos = Vec::new();
    let mut act_u = Vec::new();
    let mut act_y = Vec::new();
    let mut act_w = Vec::new();
    let mut n_eff = 0usize;

    for idx in 0..m {
        let xi = data.x_sorted[idx];
        let on_side = if is_right { xi >= cutoff } else { xi < cutoff };
        if !on_side {
            continue;
        }
        let u = (xi - cutoff) / h;
        let kw = kernel.eval(u);
        if kw > 0.0 {
            let mult = data.mult[idx];
            act_pos.push(idx);
            act_u.push(u);
            act_y.push(data.edf[idx]);
            act_w.push(mult * kw / h);
            n_eff += mult.round() as usize;
        }
    }

    if act_pos.len() <= k {
        return Err(RddiagError::InsufficientData(format!(
            "only {} unique points inside bandwidth h={h:.4} for polynomial order p={p}",
            act_pos.len()
        )));
    }

    let n_act = act_pos.len();
    let mut design = vec![0.0; n_act * k];
    for i in 0..n_act {
        let mut up = 1.0;
        for j in 0..k {
            design[i * k + j] = up;
            up *= act_u[i];
        }
    }
    let (beta_scaled, inv, mut resid) = solve_wls(&design, &act_y, &act_w, n_act, k)?;
    data.adjust_deletions(&design, &act_w, &act_pos, &inv, &mut resid)?;

    let mut beta = vec![0.0; k];
    let mut h_pow = 1.0;
    for j in 0..k {
        beta[j] = beta_scaled[j] / h_pow;
        h_pow *= h;
    }
    let f_hat = beta[1];

    // Jackknife contributions over all m unique points
    // Note: alpha_i = (e_1^T / h) inv x_i (K(u_i)/h) * mult_i
    let mut alpha = vec![0.0; m];
    let mut resid_term = vec![0.0; m];
    for (local_i, &orig_idx) in act_pos.iter().enumerate() {
        let row = &design[local_i * k..(local_i + 1) * k];
        let mut s = 0.0;
        for j in 0..k {
            s += inv[k + j] * row[j];
        }
        // Per-unit-observation weight (before mult) times mult gives total alpha at orig_idx
        let a_total = (s / h) * act_w[local_i];
        alpha[orig_idx] = a_total;
        let mult = data.mult[orig_idx];
        // Residual leverage term per individual observation inside group `orig_idx`
        resid_term[orig_idx] = (a_total / mult) * resid[local_i];
    }

    // Reverse cumulative sum: Z_j = sum_{i >= j} alpha_i
    let mut z = vec![0.0; m];
    let mut running = 0.0;
    for j in (0..m).rev() {
        running += alpha[j];
        z[j] = running;
    }

    let nf = data.n_total as f64;
    let mut psi = vec![0.0; m];
    let mut mean_psi = 0.0;
    for (j, item) in psi.iter_mut().enumerate().take(m) {
        *item = z[j] + nf * resid_term[j];
        mean_psi += data.mult[j] * *item;
    }
    mean_psi /= nf;

    let mut ss = 0.0;
    for (j, &psi_val) in psi.iter().enumerate().take(m) {
        let d = psi_val - mean_psi;
        ss += data.mult[j] * d * d;
    }
    let var_jk = ss / (nf * (nf - 1.0));
    let se_jk = var_jk.max(0.0).sqrt();
    let se_plugin = (f_hat.max(0.0) * var_const / (nf * h)).max(0.0).sqrt();

    Ok(SideEdfFit {
        beta,
        f_hat,
        se_jk,
        se_plugin,
        psi_jk: psi,
        n_eff,
    })
}

#[derive(Clone)]
struct RestrictedEdfFit {
    f_left: f64,
    f_right: f64,
    diff: f64,
    se_left_jk: f64,
    se_right_jk: f64,
    se_diff_jk: f64,
    se_left_pi: f64,
    se_right_pi: f64,
    se_diff_pi: f64,
    n_eff_left: usize,
    n_eff_right: usize,
}

fn fit_edf_restricted(
    data: &SortedData,
    cutoff: f64,
    h_left: f64,
    h_right: f64,
    p: usize,
    kernel: Kernel,
) -> Result<RestrictedEdfFit, RddiagError> {
    if h_left <= 0.0 || h_right <= 0.0 {
        return Err(RddiagError::InvalidInput(
            "bandwidths must be positive".into(),
        ));
    }
    let m = data.x_sorted.len();
    // Columns: [1, u_scale * 1_{x<c}, u_scale * 1_{x>=c}, u_scale^2, ..., u_scale^p]
    // where u_scale = (x - c) / h_avg
    let h_avg = 0.5 * (h_left + h_right);
    let k = p + 2;
    let mut act_pos = Vec::new();
    let mut act_side_right = Vec::new();
    let mut act_u = Vec::new();
    let mut act_y = Vec::new();
    let mut act_w = Vec::new();
    let mut n_eff_l = 0usize;
    let mut n_eff_r = 0usize;

    for idx in 0..m {
        let xi = data.x_sorted[idx];
        let is_r = xi >= cutoff;
        let h_side = if is_r { h_right } else { h_left };
        let kw = kernel.eval((xi - cutoff) / h_side);
        if kw > 0.0 {
            let mult = data.mult[idx];
            act_pos.push(idx);
            act_side_right.push(is_r);
            act_u.push((xi - cutoff) / h_avg);
            act_y.push(data.edf[idx]);
            act_w.push(mult * kw / h_side);
            if is_r {
                n_eff_r += mult.round() as usize;
            } else {
                n_eff_l += mult.round() as usize;
            }
        }
    }

    if act_pos.len() <= k || n_eff_l < 2 || n_eff_r < 2 {
        return Err(RddiagError::InsufficientData(
            "insufficient observations for restricted rddensity fit".into(),
        ));
    }

    let n_act = act_pos.len();
    let mut design = vec![0.0; n_act * k];
    for i in 0..n_act {
        let u = act_u[i];
        design[i * k] = 1.0;
        if act_side_right[i] {
            design[i * k + 1] = 0.0;
            design[i * k + 2] = u;
        } else {
            design[i * k + 1] = u;
            design[i * k + 2] = 0.0;
        }
        let mut up = u * u;
        for j in 3..k {
            design[i * k + j] = up;
            up *= u;
        }
    }

    let (beta_scaled, inv, mut resid) = solve_wls(&design, &act_y, &act_w, n_act, k)?;
    data.adjust_deletions(&design, &act_w, &act_pos, &inv, &mut resid)?;
    let f_left = beta_scaled[1] / h_avg;
    let f_right = beta_scaled[2] / h_avg;
    let diff = f_right - f_left;

    // Plug-in linear-density CDF F_tilde(x) clamped to [0, 1] for exact joint Restricted covariance
    let f0_hat = beta_scaled[0];
    let f_tilde: Vec<f64> = data
        .x_sorted
        .iter()
        .map(|&xi| {
            let slope = if xi >= cutoff { f_right } else { f_left };
            (f0_hat + slope * (xi - cutoff)).clamp(0.0, 1.0)
        })
        .collect();

    let nf = data.n_total as f64;
    let compute_ses = |row_weights: &[f64]| -> (f64, f64) {
        let mut alpha = vec![0.0; m];
        let mut resid_term = vec![0.0; m];
        for (local_i, &orig_idx) in act_pos.iter().enumerate() {
            let row = &design[local_i * k..(local_i + 1) * k];
            let mut s = 0.0;
            for j in 0..k {
                s += row_weights[j] * row[j];
            }
            let a_total = (s / h_avg) * act_w[local_i];
            alpha[orig_idx] = a_total;
            resid_term[orig_idx] = (a_total / data.mult[orig_idx]) * resid[local_i];
        }
        let mut z = vec![0.0; m];
        let mut run = 0.0;
        for j in (0..m).rev() {
            run += alpha[j];
            z[j] = run;
        }
        let mut psi = vec![0.0; m];
        let mut mean_psi = 0.0;
        for j in 0..m {
            psi[j] = z[j] + nf * resid_term[j];
            mean_psi += data.mult[j] * psi[j];
        }
        mean_psi /= nf;
        let ss: f64 = (0..m)
            .map(|j| {
                let d = psi[j] - mean_psi;
                data.mult[j] * d * d
            })
            .sum();
        let se_jk = (ss / (nf * (nf - 1.0))).max(0.0).sqrt();

        // Exact O(m) joint Restricted plug-in SE: (1/n) * [sum_a alpha_a F_tilde_a (alpha_a + 2*tail_a) - (sum_a alpha_a F_tilde_a)^2]
        let mut s1 = 0.0;
        let mut quad = 0.0;
        for j in 0..m {
            let aj = alpha[j];
            if aj != 0.0 {
                let tail_gt = z[j] - aj;
                let ft = f_tilde[j];
                s1 += aj * ft;
                quad += aj * ft * (aj + 2.0 * tail_gt);
            }
        }
        let se_pi = ((quad - s1 * s1) / nf).max(0.0).sqrt();
        (se_jk, se_pi)
    };

    let row1: Vec<f64> = (0..k).map(|j| inv[k + j]).collect();
    let row2: Vec<f64> = (0..k).map(|j| inv[2 * k + j]).collect();
    let row_diff: Vec<f64> = (0..k).map(|j| inv[2 * k + j] - inv[k + j]).collect();

    let (se_l_jk, se_l_pi) = compute_ses(&row1);
    let (se_r_jk, se_r_pi) = compute_ses(&row2);
    let (se_d_jk, se_d_pi) = compute_ses(&row_diff);

    Ok(RestrictedEdfFit {
        f_left,
        f_right,
        diff,
        se_left_jk: se_l_jk,
        se_right_jk: se_r_jk,
        se_diff_jk: se_d_jk,
        se_left_pi: se_l_pi,
        se_right_pi: se_r_pi,
        se_diff_pi: se_d_pi,
        n_eff_left: n_eff_l,
        n_eff_right: n_eff_r,
    })
}

/// Selects MSE-optimal bandwidths `(h_left, h_right)` via CJM (2020) two-stage plug-in procedure.
pub fn select_rddensity_bandwidth(
    x: &[f64],
    cfg: &RdDensityConfig,
) -> Result<(f64, f64), RddiagError> {
    if cfg.p == 0
        || cfg.p > 9
        || !cfg.cutoff.is_finite()
        || !(0.0..=1.0).contains(&cfg.binomial_prob)
        || cfg
            .binomial_windows
            .iter()
            .any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err(RddiagError::InvalidInput(
            "invalid density order, cutoff or binomial check parameters".into(),
        ));
    }
    let data = prepare_sorted_edf(x, cfg.cutoff, cfg.mass_points)?;
    let nf = data.n_total as f64;
    let p = cfg.p;
    let q = p + 1;

    // Robust scale (Silverman min(sd, IQR/1.349))
    let sd = variance(x).sqrt().max(1e-8);
    let q75 = quantile(x, 0.75)?;
    let q25 = quantile(x, 0.25)?;
    let iqr_scale = ((q75 - q25) / 1.349).max(1e-8);
    let scale = sd.min(iqr_scale);

    // Ensure pilot spans at least q + 6 unique points on both sides
    let mut dl: Vec<f64> = data
        .x_sorted
        .iter()
        .filter(|&&v| v < cfg.cutoff)
        .map(|&v| (cfg.cutoff - v).abs())
        .collect();
    let mut dr: Vec<f64> = data
        .x_sorted
        .iter()
        .filter(|&&v| v >= cfg.cutoff)
        .map(|&v| (v - cfg.cutoff).abs())
        .collect();
    dl.sort_by(f64::total_cmp);
    dr.sort_by(f64::total_cmp);
    let min_pts = (q + 6).min(dl.len() - 1).min(dr.len() - 1);
    let min_h_l = dl[min_pts] * 1.25;
    let min_h_r = dr[min_pts] * 1.25;
    let max_h_l = dl.last().copied().unwrap_or(scale).max(min_h_l);
    let max_h_r = dr.last().copied().unwrap_or(scale).max(min_h_r);

    let h0 = (2.58 * scale * nf.powf(-1.0 / ((2 * p + 3) as f64))).max(min_h_l.max(min_h_r));
    let h_q = (2.58 * scale * nf.powf(-1.0 / ((2 * q + 3) as f64))).max(min_h_l.max(min_h_r));
    let h_q_l = h_q.min(max_h_l).max(min_h_l);
    let h_q_r = h_q.min(max_h_r).max(min_h_r);

    let (var_const, bias_const) = cjm_kernel_constants(p, cfg.kernel)?;

    // Pilot fits: degree p for f(c) and degree q=p+1 for f^{(p)}(c) = (p+1)! * beta_{p+1}
    let pilot_fl = fit_edf_side(
        &data,
        cfg.cutoff,
        h0.min(max_h_l).max(min_h_l),
        p,
        cfg.kernel,
        false,
        var_const,
    )?;
    let pilot_fr = fit_edf_side(
        &data,
        cfg.cutoff,
        h0.min(max_h_r).max(min_h_r),
        p,
        cfg.kernel,
        true,
        var_const,
    )?;
    let pilot_ql = fit_edf_side(&data, cfg.cutoff, h_q_l, q, cfg.kernel, false, var_const)?;
    let pilot_qr = fit_edf_side(&data, cfg.cutoff, h_q_r, q, cfg.kernel, true, var_const)?;

    let f_l = pilot_fl.f_hat.max(1e-6);
    let f_r = pilot_fr.f_hat.max(1e-6);
    let v_l = f_l * var_const;
    let v_r = f_r * var_const;

    // Leading bias term for f^{(p)} * bias_const / (p+1)! = beta_{q} * bias_const
    // Note: fit_edf_side returns unscaled Taylor coeff beta_{p+1} = F^{(p+1)}(c) / (p+1)! = f^{(p)}(c) / (p+1)!
    let b_l = pilot_ql.beta[q] * bias_const;
    let b_r = pilot_qr.beta[q] * bias_const;

    // Regularization term (approx variance of pilot curvature estimate)
    let reg_l = if cfg.regularize {
        (3.0 * f_l * var_const / (nf * h_q_l.powi(2 * p as i32 + 1))).max(1e-8)
    } else {
        1e-12
    };
    let reg_r = if cfg.regularize {
        (3.0 * f_r * var_const / (nf * h_q_r.powi(2 * p as i32 + 1))).max(1e-8)
    } else {
        1e-12
    };

    let exp = 1.0 / ((2 * p + 1) as f64);
    let p2 = 2.0 * (p as f64);
    let h_each_l = (v_l / (nf * p2 * (b_l * b_l + reg_l))).powf(exp);
    let h_each_r = (v_r / (nf * p2 * (b_r * b_r + reg_r))).powf(exp);

    let b_diff = b_r - b_l;
    let b_sum = b_r + b_l;
    let reg_joint = reg_l + reg_r;
    let h_diff = ((v_l + v_r) / (nf * p2 * (b_diff * b_diff + reg_joint))).powf(exp);
    let h_sum = ((v_l + v_r) / (nf * p2 * (b_sum * b_sum + reg_joint))).powf(exp);

    let (raw_l, raw_r) = match cfg.bw_select {
        BwSelect::Each => (h_each_l, h_each_r),
        BwSelect::Sum => (h_sum, h_sum),
        BwSelect::Diff => (h_diff, h_diff),
        BwSelect::Comb => {
            let hc = h_sum.min(h_diff);
            (h_each_l.min(hc.max(min_h_l)), h_each_r.min(hc.max(min_h_r)))
        }
    };

    Ok((raw_l.clamp(min_h_l, max_h_l), raw_r.clamp(min_h_r, max_h_r)))
}

/// Runs the Cattaneo, Jansson & Ma (2020, *JASA*) local-polynomial density manipulation test.
pub fn rddensity(x: &[f64], cfg: &RdDensityConfig) -> Result<RdDensityResult, RddiagError> {
    if cfg.p == 0 || cfg.q < cfg.p || cfg.q > 10 {
        return Err(RddiagError::InvalidInput(
            "rddensity requires 1 <= p <= q <= 10 and p <= 9".into(),
        ));
    }
    if cfg.p == 0
        || cfg.p > 9
        || !cfg.cutoff.is_finite()
        || !(0.0..=1.0).contains(&cfg.binomial_prob)
        || cfg
            .binomial_windows
            .iter()
            .any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err(RddiagError::InvalidInput(
            "invalid density order, cutoff or binomial check parameters".into(),
        ));
    }
    let mut data = prepare_sorted_edf(x, cfg.cutoff, cfg.mass_points)?;
    data.delete_one = cfg.vce == VceMethod::LeaveOneOut;
    let (auto_hl, auto_hr) = if cfg.h_left.is_some() && cfg.h_right.is_some() {
        (1.0, 1.0)
    } else {
        select_rddensity_bandwidth(x, cfg)?
    };
    let h_left = cfg.h_left.unwrap_or(auto_hl);
    let h_right = cfg.h_right.unwrap_or(auto_hr);

    let (var_c_p, _) = cjm_kernel_constants(cfg.p, cfg.kernel)?;
    let (var_c_q, _) = cjm_kernel_constants(cfg.q, cfg.kernel)?;
    let nf = data.n_total as f64;
    let m = data.x_sorted.len();

    let (f_left, f_right, se_left, se_right, diff_q, se_diff_q, n_eff_l, n_eff_r) = match cfg
        .fit_select
    {
        FitSelect::Unrestricted => {
            let fit_lp =
                fit_edf_side(&data, cfg.cutoff, h_left, cfg.p, cfg.kernel, false, var_c_p)?;
            let fit_rp =
                fit_edf_side(&data, cfg.cutoff, h_right, cfg.p, cfg.kernel, true, var_c_p)?;
            let fit_lq = if cfg.q == cfg.p {
                None
            } else {
                Some(fit_edf_side(
                    &data, cfg.cutoff, h_left, cfg.q, cfg.kernel, false, var_c_q,
                )?)
            };
            let fit_rq = if cfg.q == cfg.p {
                None
            } else {
                Some(fit_edf_side(
                    &data, cfg.cutoff, h_right, cfg.q, cfg.kernel, true, var_c_q,
                )?)
            };

            let (se_l, se_r) = match cfg.vce {
                VceMethod::Jackknife | VceMethod::LeaveOneOut => (fit_lp.se_jk, fit_rp.se_jk),
                VceMethod::Plugin => (fit_lp.se_plugin, fit_rp.se_plugin),
            };

            let (fl_q, fr_q) = match (&fit_lq, &fit_rq) {
                (Some(lq), Some(rq)) => (lq, rq),
                _ => (&fit_lp, &fit_rp),
            };
            let diff_q = fr_q.f_hat - fl_q.f_hat;
            let se_diff_q = match cfg.vce {
                VceMethod::Jackknife | VceMethod::LeaveOneOut => {
                    let mut psi_d = vec![0.0; m];
                    let mut mean_d = 0.0;
                    for (j, d_item) in psi_d.iter_mut().enumerate().take(m) {
                        *d_item = fr_q.psi_jk[j] - fl_q.psi_jk[j];
                        mean_d += data.mult[j] * *d_item;
                    }
                    mean_d /= nf;
                    let ss: f64 = (0..m)
                        .map(|j| {
                            let d = psi_d[j] - mean_d;
                            data.mult[j] * d * d
                        })
                        .sum();
                    (ss / (nf * (nf - 1.0))).max(0.0).sqrt()
                }
                VceMethod::Plugin => (fl_q.se_plugin.powi(2) + fr_q.se_plugin.powi(2)).sqrt(),
            };
            (
                fit_lp.f_hat,
                fit_rp.f_hat,
                se_l,
                se_r,
                diff_q,
                se_diff_q,
                fit_lp.n_eff,
                fit_rp.n_eff,
            )
        }
        FitSelect::Restricted => {
            let res_p = fit_edf_restricted(&data, cfg.cutoff, h_left, h_right, cfg.p, cfg.kernel)?;
            let res_q = if cfg.q == cfg.p {
                res_p.clone()
            } else {
                fit_edf_restricted(&data, cfg.cutoff, h_left, h_right, cfg.q, cfg.kernel)?
            };
            let (se_l, se_r, se_d) = match cfg.vce {
                VceMethod::Jackknife | VceMethod::LeaveOneOut => {
                    (res_p.se_left_jk, res_p.se_right_jk, res_q.se_diff_jk)
                }
                VceMethod::Plugin => (res_p.se_left_pi, res_p.se_right_pi, res_q.se_diff_pi),
            };
            (
                res_p.f_left,
                res_p.f_right,
                se_l,
                se_r,
                res_q.diff,
                se_d,
                res_p.n_eff_left,
                res_p.n_eff_right,
            )
        }
    };

    if !se_diff_q.is_finite() || se_diff_q <= 0.0 {
        return Err(RddiagError::ConvergenceFailure(
            "density difference has no estimable variance".into(),
        ));
    }
    let t_stat = diff_q / se_diff_q;
    let p_value = 2.0 * norm_cdf(-t_stat.abs());

    // Binomial local-randomization checks across user windows or default narrow windows
    let windows = if cfg.binomial_windows.is_empty() {
        vec![0.25 * h_left.min(h_right), 0.5 * h_left.min(h_right)]
    } else {
        cfg.binomial_windows.clone()
    };
    let mut binomial_checks = Vec::with_capacity(windows.len());
    for w in windows {
        if w <= 0.0 || !w.is_finite() {
            continue;
        }
        let mut nl = 0usize;
        let mut nr = 0usize;
        for &xi in x {
            if xi >= cfg.cutoff - w && xi < cfg.cutoff {
                nl += 1;
            } else if xi >= cfg.cutoff && xi <= cfg.cutoff + w {
                nr += 1;
            }
        }
        let pv = binom_test_two_sided(nr, nl + nr, cfg.binomial_prob);
        binomial_checks.push(BinomialCheckRow {
            window: w,
            n_left: nl,
            n_right: nr,
            p_value: pv,
        });
    }

    Ok(RdDensityResult {
        cutoff: cfg.cutoff,
        n_total: data.n_total,
        n_left: data.n_left,
        n_right: data.n_right,
        n_eff_left: n_eff_l,
        n_eff_right: n_eff_r,
        h_left,
        h_right,
        f_left,
        f_right,
        se_left,
        se_right,
        diff_q,
        se_diff_q,
        t_stat,
        p_value,
        binomial_checks,
    })
}

/// Configuration for the McCrary (2008) binned local-linear density discontinuity test.
#[derive(Debug, Clone)]
pub struct McCraryConfig {
    /// Cutoff threshold `c`.
    pub cutoff: f64,
    /// Optional user binwidth `b` (automatic `2 * sd * N^{-1/2}` if `None`).
    pub binwidth: Option<f64>,
    /// Optional user smoothing bandwidth `h` (automatic ROT fourth-order pilot if `None`).
    pub bandwidth: Option<f64>,
}

impl Default for McCraryConfig {
    fn default() -> Self {
        Self {
            cutoff: 0.0,
            binwidth: None,
            bandwidth: None,
        }
    }
}

/// Result of the McCrary (2008) density test.
#[derive(Debug, Clone)]
pub struct McCraryResult {
    /// Cutoff `c`.
    pub cutoff: f64,
    /// Total observations `N`.
    pub n_total: usize,
    /// Binwidth `b`.
    pub binwidth: f64,
    /// Local-linear smoothing bandwidth `h`.
    pub bandwidth: f64,
    /// Estimated left boundary density `f_-(c)`.
    pub f_left: f64,
    /// Estimated right boundary density `f_+(c)`.
    pub f_right: f64,
    /// Log discontinuity `theta = ln(f_+(c)) - ln(f_-(c))`.
    pub theta: f64,
    /// Asymptotic standard error of `theta`.
    pub se: f64,
    /// Z-statistic `theta / se`.
    pub z_stat: f64,
    /// Two-sided p-value.
    pub p_value: f64,
    /// Number of histogram bins used on the left and right.
    pub n_bins_left: usize,
    /// Number of histogram bins used on the right.
    pub n_bins_right: usize,
}

/// Runs the classic McCrary (2008) binned local-linear density test.
pub fn mccrary_test(x: &[f64], cfg: &McCraryConfig) -> Result<McCraryResult, RddiagError> {
    validate_finite("x", x)?;
    let n = x.len();
    if n < 20 {
        return Err(RddiagError::InsufficientData(
            "mccrary_test requires at least 20 observations".into(),
        ));
    }
    let sd = variance(x).sqrt().max(1e-8);
    let nf = n as f64;
    let binwidth = cfg.binwidth.unwrap_or_else(|| 2.0 * sd * nf.powf(-0.5));

    let min_x = x.iter().copied().fold(f64::INFINITY, f64::min);
    let max_x = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min_x >= cfg.cutoff || max_x < cfg.cutoff {
        return Err(RddiagError::InsufficientData(
            "observations must straddle the cutoff in mccrary_test".into(),
        ));
    }

    if !cfg.cutoff.is_finite()
        || cfg.binwidth.is_some_and(|w| w <= 0.0 || !w.is_finite())
        || (max_x - min_x) / binwidth > 2_000_000.0
    {
        return Err(RddiagError::InvalidInput(
            "invalid cutoff or binwidth, or more than two million histogram bins".into(),
        ));
    }
    let n_bins_l = (((cfg.cutoff - min_x) / binwidth).ceil() as usize).max(2);
    let n_bins_r = (((max_x - cfg.cutoff) / binwidth).ceil() as usize + 1).max(2);
    let mut counts_l = vec![0usize; n_bins_l];
    let mut counts_r = vec![0usize; n_bins_r];

    for &xi in x {
        if xi < cfg.cutoff {
            let j = (((cfg.cutoff - xi) / binwidth).ceil() as usize)
                .saturating_sub(1)
                .min(n_bins_l - 1);
            counts_l[j] += 1;
        } else {
            let j = (((xi - cfg.cutoff) / binwidth).floor() as usize).min(n_bins_r - 1);
            counts_r[j] += 1;
        }
    }

    // Midpoints & normalized heights Y_j = count_j / (n * b)
    let mut mid_l = Vec::with_capacity(n_bins_l);
    let mut y_l = Vec::with_capacity(n_bins_l);
    for (j, &cnt) in counts_l.iter().enumerate() {
        mid_l.push(cfg.cutoff - ((j as f64) + 0.5) * binwidth);
        y_l.push((cnt as f64) / (nf * binwidth));
    }
    let mut mid_r = Vec::with_capacity(n_bins_r);
    let mut y_r = Vec::with_capacity(n_bins_r);
    for (j, &cnt) in counts_r.iter().enumerate() {
        mid_r.push(cfg.cutoff + ((j as f64) + 0.5) * binwidth);
        y_r.push((cnt as f64) / (nf * binwidth));
    }

    // Automatic Step 2 bandwidth (McCrary 2008 Eq. 11 via 4th-order pilot polynomial on bins)
    let bandwidth = if let Some(h) = cfg.bandwidth {
        h
    } else {
        let pilot_curv = |mids: &[f64], ys: &[f64]| -> (f64, f64) {
            let nb = mids.len();
            if nb < 6 {
                return (1.0 / (sd * sd * sd).max(1e-8), variance(ys).max(1e-6));
            }
            let k = 5; // degree 4
            let mut des = vec![0.0; nb * k];
            let w = vec![1.0; nb];
            for i in 0..nb {
                let dx = mids[i] - cfg.cutoff;
                let mut p = 1.0;
                for j in 0..k {
                    des[i * k + j] = p;
                    p *= dx;
                }
            }
            match solve_wls(&des, ys, &w, nb, k) {
                Ok((beta, _, res)) => {
                    let f2 = 2.0 * beta[2];
                    let sig2 = res.iter().map(|&r| r * r).sum::<f64>() / ((nb - k).max(1) as f64);
                    (f2, sig2)
                }
                Err(_) => (1.0 / (sd * sd * sd).max(1e-8), variance(ys).max(1e-6)),
            }
        };
        let (f2_l, s2_l) = pilot_curv(&mid_l, &y_l);
        let (f2_r, s2_r) = pilot_curv(&mid_r, &y_r);
        let span_l = cfg.cutoff - min_x;
        let span_r = max_x - cfg.cutoff;
        let hl_opt = 3.348 * (s2_l * span_l / (f2_l * f2_l + 1e-8)).powf(0.2);
        let hr_opt = 3.348 * (s2_r * span_r / (f2_r * f2_r + 1e-8)).powf(0.2);
        let min_h = 3.0 * binwidth;
        let max_h = span_l.min(span_r).max(min_h);
        (0.5 * (hl_opt + hr_opt)).clamp(min_h, max_h)
    };

    if bandwidth <= 0.0 || !bandwidth.is_finite() {
        return Err(RddiagError::InvalidInput(
            "McCrary bandwidth must be positive".into(),
        ));
    }

    let fit_bin_ll = |mids: &[f64], ys: &[f64]| -> Result<f64, RddiagError> {
        let mut bx = Vec::new();
        let mut by = Vec::new();
        let mut bw = Vec::new();
        for (&mx, &yv) in mids.iter().zip(ys.iter()) {
            let u = (mx - cfg.cutoff) / bandwidth;
            let kw = Kernel::Triangular.eval(u);
            if kw > 0.0 {
                bx.push(u);
                by.push(yv);
                bw.push(kw);
            }
        }
        if bx.len() < 3 {
            return Err(RddiagError::InsufficientData(
                "fewer than 3 histogram bins inside McCrary bandwidth".into(),
            ));
        }
        let mut des = vec![0.0; bx.len() * 2];
        for i in 0..bx.len() {
            des[i * 2] = 1.0;
            des[i * 2 + 1] = bx[i];
        }
        let (beta, _, _) = solve_wls(&des, &by, &bw, bx.len(), 2)?;
        Ok(beta[0])
    };

    let f_left = fit_bin_ll(&mid_l, &y_l)?;
    let f_right = fit_bin_ll(&mid_r, &y_r)?;
    if f_left <= 0.0 || f_right <= 0.0 {
        return Err(RddiagError::ConvergenceFailure(format!(
            "McCrary estimated non-positive boundary density (f_l={f_left}, f_r={f_right})"
        )));
    }

    let theta = f_right.ln() - f_left.ln();
    // Exact McCrary (2008) Theorem 1 asymptotic variance for triangular local linear:
    // 24 / (5 * N * h) * (1 / f_+ + 1 / f_-)
    let se = ((24.0 / (5.0 * nf * bandwidth)) * (1.0 / f_left + 1.0 / f_right)).sqrt();
    let z_stat = if se > 0.0 { theta / se } else { 0.0 };
    let p_value = 2.0 * norm_cdf(-z_stat.abs());

    Ok(McCraryResult {
        cutoff: cfg.cutoff,
        n_total: n,
        binwidth,
        bandwidth,
        f_left,
        f_right,
        theta,
        se,
        z_stat,
        p_value,
        n_bins_left: n_bins_l,
        n_bins_right: n_bins_r,
    })
}
