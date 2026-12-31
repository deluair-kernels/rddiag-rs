//! Linear algebra, kernel weighting, and local-polynomial regression engines.

use std::collections::HashMap;

use crate::error::RddiagError;
use crate::stats::norm_ppf;

/// Kernel weighting function for local-polynomial RD estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Triangular kernel: `K(u) = (1 - |u|) * I(|u| <= 1)`.
    Triangular,
    /// Epanechnikov kernel: `K(u) = 0.75 * (1 - u^2) * I(|u| <= 1)`.
    Epanechnikov,
    /// Uniform kernel: `K(u) = 0.5 * I(|u| <= 1)`.
    Uniform,
}

impl Kernel {
    /// Parses kernel name case-insensitively (`triangular`, `epanechnikov`, `uniform`).
    pub fn parse(name: &str) -> Result<Self, RddiagError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "triangular" | "tri" => Ok(Self::Triangular),
            "epanechnikov" | "epa" => Ok(Self::Epanechnikov),
            "uniform" | "uni" => Ok(Self::Uniform),
            other => Err(RddiagError::InvalidInput(format!(
                "unknown kernel '{other}', expected triangular, epanechnikov, or uniform"
            ))),
        }
    }

    /// Evaluates the unnormalized-on-halfline kernel `K(u)` at normalized distance `u`.
    #[inline]
    #[must_use]
    pub fn eval(self, u: f64) -> f64 {
        let a = u.abs();
        if a > 1.0 {
            return 0.0;
        }
        match self {
            Self::Triangular => 1.0 - a,
            Self::Epanechnikov => 0.75 * (1.0 - a * a),
            Self::Uniform => 0.5,
        }
    }

    /// String label for serialization.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Triangular => "triangular",
            Self::Epanechnikov => "epanechnikov",
            Self::Uniform => "uniform",
        }
    }
}

/// Solves a square linear system `A x = b` (`n x n`) via Gaussian elimination with partial pivoting.
pub fn solve_linear(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, RddiagError> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return Err(RddiagError::InvalidInput(
            "mismatched matrix dimensions in solve_linear".into(),
        ));
    }
    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = mat[col * n + col].abs();
        for r in (col + 1)..n {
            let v = mat[r * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-14 || !max_val.is_finite() {
            return Err(RddiagError::SingularMatrix(
                "matrix is singular or numerically ill-conditioned".into(),
            ));
        }
        if pivot_row != col {
            for j in col..n {
                mat.swap(col * n + j, pivot_row * n + j);
            }
            rhs.swap(col, pivot_row);
        }
        let piv = mat[col * n + col];
        for r in (col + 1)..n {
            let factor = mat[r * n + col] / piv;
            if factor != 0.0 {
                mat[r * n + col] = 0.0;
                for j in (col + 1)..n {
                    mat[r * n + j] -= factor * mat[col * n + j];
                }
                rhs[r] -= factor * rhs[col];
            }
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..n {
            s -= mat[i * n + j] * x[j];
        }
        x[i] = s / mat[i * n + i];
    }
    Ok(x)
}

/// Computes matrix inverse `A^{-1}` (`n x n`) via Gauss-Jordan elimination with partial pivoting.
pub fn invert_matrix(a: &[f64], n: usize) -> Result<Vec<f64>, RddiagError> {
    if n == 0 || a.len() != n * n {
        return Err(RddiagError::InvalidInput(
            "mismatched matrix dimensions in invert_matrix".into(),
        ));
    }
    let mut mat = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = mat[col * n + col].abs();
        for r in (col + 1)..n {
            let v = mat[r * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-14 || !max_val.is_finite() {
            return Err(RddiagError::SingularMatrix(
                "cannot invert singular matrix".into(),
            ));
        }
        if pivot_row != col {
            for j in 0..n {
                mat.swap(col * n + j, pivot_row * n + j);
                inv.swap(col * n + j, pivot_row * n + j);
            }
        }
        let piv = mat[col * n + col];
        for j in 0..n {
            mat[col * n + j] /= piv;
            inv[col * n + j] /= piv;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = mat[r * n + col];
            if factor != 0.0 {
                for j in 0..n {
                    mat[r * n + j] -= factor * mat[col * n + j];
                    inv[r * n + j] -= factor * inv[col * n + j];
                }
            }
        }
    }
    Ok(inv)
}

/// Output of a weighted least squares fit: `(beta, (X^T W X)^{-1}, residuals)`.
pub type WlsFit = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Solves weighted least squares `min_beta sum_i w_i (y_i - x_i^T beta)^2`.
///
/// `x` is row-major `n x k`. Returns `(beta, (X^T W X)^{-1}, residuals)`.
pub fn solve_wls(
    x: &[f64],
    y: &[f64],
    w: &[f64],
    n: usize,
    k: usize,
) -> Result<WlsFit, RddiagError> {
    if n < k {
        return Err(RddiagError::InsufficientData(format!(
            "need at least {k} observations for WLS fit, got {n}"
        )));
    }
    if x.len() != n * k || y.len() != n || w.len() != n {
        return Err(RddiagError::InvalidInput(
            "dimension mismatch in solve_wls".into(),
        ));
    }
    let mut xtwx = vec![0.0; k * k];
    let mut xtwy = vec![0.0; k];
    for i in 0..n {
        let wi = w[i];
        if wi == 0.0 {
            continue;
        }
        let row = &x[i * k..(i + 1) * k];
        for a in 0..k {
            let wxa = wi * row[a];
            xtwy[a] += wxa * y[i];
            for b in a..k {
                xtwx[a * k + b] += wxa * row[b];
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            xtwx[a * k + b] = xtwx[b * k + a];
        }
    }
    let inv = invert_matrix(&xtwx, k)?;
    let mut beta = vec![0.0; k];
    for a in 0..k {
        let mut s = 0.0;
        for b in 0..k {
            s += inv[a * k + b] * xtwy[b];
        }
        beta[a] = s;
    }
    let mut resid = vec![0.0; n];
    for i in 0..n {
        let row = &x[i * k..(i + 1) * k];
        let mut pred = 0.0;
        for a in 0..k {
            pred += row[a] * beta[a];
        }
        resid[i] = y[i] - pred;
    }
    Ok((beta, inv, resid))
}

/// Fitted one-sided local-polynomial regression summary.
#[derive(Debug, Clone)]
pub struct LocalPolySide {
    /// Raw Taylor coefficients `[beta_0, beta_1, ..., beta_p]` matching `sum beta_k (x - c)^k`.
    pub beta: Vec<f64>,
    /// Intercept estimate `beta_0` (value at cutoff `c`).
    pub intercept: f64,
    /// Variance-based standard error of `beta_0` (HC1 or cluster-robust).
    pub se_intercept: f64,
    /// Polynomial order `p`.
    pub order: usize,
    /// Effective sample size (observations with positive kernel weight).
    pub n_eff: usize,
    /// Influence vector `psi_{0,i}` on `indices`: `e_0^T (X^T W X)^{-1} x_i w_i resid_i`.
    pub influence: Vec<f64>,
    /// Influence vector `psi_{p,i}` for the highest derivative coefficient `beta_p`:
    /// `(1 / h^p) * e_p^T (X^T W X)^{-1} x_i w_i resid_i`.
    pub influence_highest: Vec<f64>,
    /// Original indices of observations in this side's active window.
    pub indices: Vec<usize>,
}

/// Fits a one-sided local-polynomial regression of `y` on `(x - c)` over `indices` using `kernel` and `h`.
///
/// If `cluster` is `Some`, computes cluster-robust sandwich SE; otherwise computes HC1 sandwich SE.
#[allow(clippy::too_many_arguments)]
pub fn fit_local_poly_side(
    x: &[f64],
    y: &[f64],
    indices: &[usize],
    cutoff: f64,
    h: f64,
    p: usize,
    kernel: Kernel,
    cluster: Option<&[i64]>,
) -> Result<LocalPolySide, RddiagError> {
    if h <= 0.0 || !h.is_finite() {
        return Err(RddiagError::InvalidInput(format!(
            "bandwidth h must be positive and finite, got {h}"
        )));
    }
    let k = p + 1;
    let mut act_idx = Vec::new();
    let mut act_y = Vec::new();
    let mut act_w = Vec::new();
    let mut act_u = Vec::new();
    for &idx in indices {
        let u = (x[idx] - cutoff) / h;
        let kw = kernel.eval(u);
        if kw > 0.0 {
            act_idx.push(idx);
            act_y.push(y[idx]);
            act_w.push(kw / h);
            act_u.push(u);
        }
    }
    let n_eff = act_idx.len();
    if n_eff <= k {
        return Err(RddiagError::InsufficientData(format!(
            "only {n_eff} effective observations in bandwidth h={h:.4} for polynomial order p={p}"
        )));
    }

    let mut design = vec![0.0; n_eff * k];
    for i in 0..n_eff {
        let mut upow = 1.0;
        for j in 0..k {
            design[i * k + j] = upow;
            upow *= act_u[i];
        }
    }
    let (beta_scaled, inv, resid) = solve_wls(&design, &act_y, &act_w, n_eff, k)?;

    // Unscale beta_j -> beta_j / h^j so beta corresponds to (x - c)^j
    let mut beta = vec![0.0; k];
    let mut h_pow = 1.0;
    for j in 0..k {
        beta[j] = beta_scaled[j] / h_pow;
        h_pow *= h;
    }

    // Influence vectors for intercept (j = 0) and highest-order coefficient (j = p)
    let h_p_scale = h.powi(p as i32);
    let mut influence = vec![0.0; n_eff];
    let mut influence_highest = vec![0.0; n_eff];
    for i in 0..n_eff {
        let row = &design[i * k..(i + 1) * k];
        let mut s0 = 0.0;
        let mut sp = 0.0;
        for j in 0..k {
            s0 += inv[j] * row[j];
            sp += inv[p * k + j] * row[j];
        }
        let wr = act_w[i] * resid[i];
        influence[i] = s0 * wr;
        influence_highest[i] = (sp / h_p_scale) * wr;
    }

    let dof_scale = (n_eff as f64) / ((n_eff - k) as f64);
    let var0 = if let Some(cl) = cluster {
        let mut cluster_sums: HashMap<i64, f64> = HashMap::new();
        for (i, &orig_idx) in act_idx.iter().enumerate() {
            *cluster_sums.entry(cl[orig_idx]).or_insert(0.0) += influence[i];
        }
        let g = cluster_sums.len();
        let cl_scale = if g > 1 {
            (g as f64) / ((g - 1) as f64) * dof_scale
        } else {
            dof_scale
        };
        cl_scale * cluster_sums.values().map(|&s| s * s).sum::<f64>()
    } else {
        dof_scale * influence.iter().map(|&psi| psi * psi).sum::<f64>()
    };

    Ok(LocalPolySide {
        beta,
        intercept: beta_scaled[0],
        se_intercept: var0.max(0.0).sqrt(),
        order: p,
        n_eff,
        influence,
        influence_highest,
        indices: act_idx,
    })
}

/// Complete local-polynomial Sharp or Fuzzy RD estimate (conventional & robust bias-corrected).
#[derive(Debug, Clone)]
pub struct LocalPolyRdResult {
    /// Cutoff value.
    pub cutoff: f64,
    /// Point estimation bandwidth `h`.
    pub h: f64,
    /// Bias-correction bandwidth `b`.
    pub b: f64,
    /// Conventional RD point estimate.
    pub tau_conv: f64,
    /// Conventional RD standard error.
    pub se_conv: f64,
    /// Robust bias-corrected (CCT 2014) RD point estimate.
    pub tau_rbc: f64,
    /// Robust bias-corrected (CCT 2014) standard error.
    pub se_rbc: f64,
    /// Two-sided robust p-value.
    pub p_value_rbc: f64,
    /// Confidence interval lower bound (robust, 95% or configured alpha).
    pub ci_low_rbc: f64,
    /// Confidence interval upper bound (robust).
    pub ci_high_rbc: f64,
    /// Effective observations left of cutoff.
    pub n_eff_left: usize,
    /// Effective observations right of cutoff.
    pub n_eff_right: usize,
}

/// Computes an MSE-optimal IK/CCT-style bandwidth for sharp/fuzzy local-polynomial RD.
pub fn select_rd_bandwidth(
    x: &[f64],
    y: &[f64],
    cutoff: f64,
    p: usize,
    kernel: Kernel,
) -> Result<(f64, f64), RddiagError> {
    let n = x.len();
    let mut left_x = Vec::new();
    let mut right_x = Vec::new();
    let mut left_idx = Vec::new();
    let mut right_idx = Vec::new();
    for (i, &xi) in x.iter().enumerate() {
        if xi < cutoff {
            left_x.push(xi);
            left_idx.push(i);
        } else {
            right_x.push(xi);
            right_idx.push(i);
        }
    }
    if left_x.len() < p + 4 || right_x.len() < p + 4 {
        return Err(RddiagError::InsufficientData(
            "too few observations on one side of cutoff for bandwidth selection".into(),
        ));
    }
    let m_x = x.iter().sum::<f64>() / (n as f64);
    let sd_x = (x.iter().map(|&v| (v - m_x) * (v - m_x)).sum::<f64>() / ((n - 1) as f64))
        .sqrt()
        .max(1e-8);
    let h_pilot = (1.84 * sd_x * (n as f64).powf(-1.0 / 5.0)).max(1e-6);

    // Ensure pilot spans enough observations on both sides
    let mut d_left: Vec<f64> = left_x.iter().map(|&v| (cutoff - v).abs()).collect();
    let mut d_right: Vec<f64> = right_x.iter().map(|&v| (v - cutoff).abs()).collect();
    d_left.sort_by(f64::total_cmp);
    d_right.sort_by(f64::total_cmp);
    let min_span =
        d_left[(p + 4).min(d_left.len() - 1)].max(d_right[(p + 4).min(d_right.len() - 1)]) * 1.25;
    let h_p = h_pilot.max(min_span);

    // Pilot fit of degree (p + 1) to estimate bias curvature and conditional variance
    let q = p + 1;
    let h_q = (h_p * (n as f64).powf(1.0 / 5.0 - 1.0 / ((2 * q + 3) as f64))).max(min_span);
    let side_l = fit_local_poly_side(x, y, &left_idx, cutoff, h_q, q, kernel, None)?;
    let side_r = fit_local_poly_side(x, y, &right_idx, cutoff, h_q, q, kernel, None)?;

    let v_est = (side_l.se_intercept.powi(2) + side_r.se_intercept.powi(2)) * (n as f64) * h_q;
    let curv_diff = side_r.beta[q] - side_l.beta[q];

    // Kernel constants via 16-point Gauss-Legendre on [0, 1]
    let (c_var, c_bias) = rd_kernel_constants(p, kernel)?;
    let denom = (2.0 * ((p + 1) as f64)) * c_bias * c_bias * curv_diff * curv_diff + 1e-6 * v_est;
    let h_opt = ((c_var * v_est / denom) / (n as f64)).powf(1.0 / ((2 * p + 3) as f64));
    let max_range =
        (d_left.last().copied().unwrap_or(sd_x)).min(d_right.last().copied().unwrap_or(sd_x));
    let h_clamped = h_opt.clamp(min_span, max_range.max(min_span));
    let b_clamped = (h_clamped / 0.8).clamp(min_span, max_range.max(min_span));
    Ok((h_clamped, b_clamped))
}

/// Computes local-polynomial RD asymptotic `(var_const, bias_const)` on `[0, 1]` for order `p`.
pub fn rd_kernel_constants(p: usize, kernel: Kernel) -> Result<(f64, f64), RddiagError> {
    let k = p + 1;
    let (nodes, weights) = gauss_legendre_01(24);
    let mut gamma = vec![0.0; k * k];
    let mut psi = vec![0.0; k * k];
    let mut nu = vec![0.0; k];
    for (&u, &w) in nodes.iter().zip(weights.iter()) {
        let ku = kernel.eval(u);
        let mut up = vec![1.0; 2 * k + 2];
        for j in 1..up.len() {
            up[j] = up[j - 1] * u;
        }
        for a in 0..k {
            nu[a] += w * up[a + k] * ku;
            for b in 0..k {
                gamma[a * k + b] += w * up[a + b] * ku;
                psi[a * k + b] += w * up[a + b] * ku * ku;
            }
        }
    }
    let g_inv = invert_matrix(&gamma, k)?;
    // e_0^T G^{-1} Psi G^{-1} e_0
    let mut v_row = vec![0.0; k];
    for j in 0..k {
        let mut s = 0.0;
        for i in 0..k {
            s += g_inv[i] * psi[i * k + j];
        }
        v_row[j] = s;
    }
    let mut var_c = 0.0;
    for j in 0..k {
        var_c += v_row[j] * g_inv[j];
    }
    let mut bias_c = 0.0;
    for j in 0..k {
        bias_c += g_inv[j] * nu[j];
    }
    Ok((2.0 * var_c, bias_c))
}

/// Estimates sharp or fuzzy local-polynomial RD with CCT (2014) robust bias correction.
#[allow(clippy::too_many_arguments)]
pub fn estimate_local_poly_rd(
    x: &[f64],
    y: &[f64],
    t_fuzzy: Option<&[f64]>,
    cutoff: f64,
    p: usize,
    h_opt: Option<f64>,
    b_opt: Option<f64>,
    kernel: Kernel,
    cluster: Option<&[i64]>,
    alpha: f64,
) -> Result<LocalPolyRdResult, RddiagError> {
    let n = x.len();
    if y.len() != n {
        return Err(RddiagError::InvalidInput("x and y lengths differ".into()));
    }
    if let Some(tf) = t_fuzzy {
        if tf.len() != n {
            return Err(RddiagError::InvalidInput(
                "t_fuzzy length differs from x".into(),
            ));
        }
    }
    if let Some(cl) = cluster {
        if cl.len() != n {
            return Err(RddiagError::InvalidInput(
                "cluster length differs from x".into(),
            ));
        }
    }
    let (h, b) = match (h_opt, b_opt) {
        (Some(hh), Some(bb)) => (hh, bb),
        (Some(hh), None) => (hh, hh / 0.8),
        (None, Some(bb)) => (bb * 0.8, bb),
        (None, None) => select_rd_bandwidth(x, y, cutoff, p, kernel)?,
    };

    let mut left_idx = Vec::new();
    let mut right_idx = Vec::new();
    for (i, &xi) in x.iter().enumerate() {
        if xi < cutoff {
            left_idx.push(i);
        } else {
            right_idx.push(i);
        }
    }

    let q = p + 1;
    let y_l_p = fit_local_poly_side(x, y, &left_idx, cutoff, h, p, kernel, cluster)?;
    let y_r_p = fit_local_poly_side(x, y, &right_idx, cutoff, h, p, kernel, cluster)?;
    let y_l_q = fit_local_poly_side(x, y, &left_idx, cutoff, b, q, kernel, cluster)?;
    let y_r_q = fit_local_poly_side(x, y, &right_idx, cutoff, b, q, kernel, cluster)?;

    // Bias correction weights & CCT (2014) robust sandwich variance
    let bw_l = side_bias_weight(x, &left_idx, cutoff, h, p, q, kernel)?;
    let bw_r = side_bias_weight(x, &right_idx, cutoff, h, p, q, kernel)?;

    let (tau_conv, se_conv, tau_rbc, se_rbc) = if let Some(tf) = t_fuzzy {
        let t_l_p = fit_local_poly_side(x, tf, &left_idx, cutoff, h, p, kernel, cluster)?;
        let t_r_p = fit_local_poly_side(x, tf, &right_idx, cutoff, h, p, kernel, cluster)?;
        let t_l_q = fit_local_poly_side(x, tf, &left_idx, cutoff, b, q, kernel, cluster)?;
        let t_r_q = fit_local_poly_side(x, tf, &right_idx, cutoff, b, q, kernel, cluster)?;

        let rf_conv = y_r_p.intercept - y_l_p.intercept;
        let fs_conv = t_r_p.intercept - t_l_p.intercept;
        if fs_conv.abs() < 1e-12 {
            return Err(RddiagError::SingularMatrix(
                "fuzzy RD first-stage jump is numerically zero".into(),
            ));
        }
        let tau_c = rf_conv / fs_conv;
        let se_c = fuzzy_conv_se(&y_l_p, &y_r_p, &t_l_p, &t_r_p, tau_c, fs_conv, cluster);

        // CCT (2014) bias-corrected numerator and denominator using same (h, b)
        let rf_bc =
            (y_r_p.intercept - bw_r * y_r_q.beta[q]) - (y_l_p.intercept - bw_l * y_l_q.beta[q]);
        let fs_bc =
            (t_r_p.intercept - bw_r * t_r_q.beta[q]) - (t_l_p.intercept - bw_l * t_l_q.beta[q]);
        if fs_bc.abs() < 1e-12 {
            return Err(RddiagError::SingularMatrix(
                "fuzzy RD bias-corrected first-stage jump is numerically zero".into(),
            ));
        }
        let tau_b = rf_bc / fs_bc;
        let inf_y_l = side_rbc_influence(&y_l_p, &y_l_q, bw_l);
        let inf_y_r = side_rbc_influence(&y_r_p, &y_r_q, bw_r);
        let inf_t_l = side_rbc_influence(&t_l_p, &t_l_q, bw_l);
        let inf_t_r = side_rbc_influence(&t_r_p, &t_r_q, bw_r);
        let var_l = fuzzy_side_var_from_maps(&inf_y_l, &inf_t_l, tau_b, fs_bc, cluster);
        let var_r = fuzzy_side_var_from_maps(&inf_y_r, &inf_t_r, tau_b, fs_bc, cluster);
        (tau_c, se_c, tau_b, (var_l + var_r).max(0.0).sqrt())
    } else {
        let tau_c = y_r_p.intercept - y_l_p.intercept;
        let se_c = (y_l_p.se_intercept.powi(2) + y_r_p.se_intercept.powi(2)).sqrt();
        let bias_l = bw_l * y_l_q.beta[q];
        let bias_r = bw_r * y_r_q.beta[q];
        let tau_b = (y_r_p.intercept - bias_r) - (y_l_p.intercept - bias_l);

        let inf_l = side_rbc_influence(&y_l_p, &y_l_q, bw_l);
        let inf_r = side_rbc_influence(&y_r_p, &y_r_q, bw_r);
        let var_l = variance_from_influence_map(&inf_l, cluster);
        let var_r = variance_from_influence_map(&inf_r, cluster);
        let se_b = (var_l + var_r).max(0.0).sqrt();
        (tau_c, se_c, tau_b, se_b)
    };

    let z = if se_rbc > 0.0 { tau_rbc / se_rbc } else { 0.0 };
    let p_val = 2.0 * (1.0 - crate::stats::norm_cdf(z.abs()));
    let z_crit = norm_ppf(1.0 - 0.5 * alpha)?;
    Ok(LocalPolyRdResult {
        cutoff,
        h,
        b,
        tau_conv,
        se_conv,
        tau_rbc,
        se_rbc,
        p_value_rbc: p_val,
        ci_low_rbc: tau_rbc - z_crit * se_rbc,
        ci_high_rbc: tau_rbc + z_crit * se_rbc,
        n_eff_left: y_l_p.n_eff,
        n_eff_right: y_r_p.n_eff,
    })
}

fn side_bias_weight(
    x: &[f64],
    indices: &[usize],
    cutoff: f64,
    h: f64,
    p: usize,
    q: usize,
    kernel: Kernel,
) -> Result<f64, RddiagError> {
    let k = p + 1;
    let mut g = vec![0.0; k * k];
    let mut m_q = vec![0.0; k];
    for &idx in indices {
        let u = (x[idx] - cutoff) / h;
        let kw = kernel.eval(u);
        if kw > 0.0 {
            let w = kw / h;
            let mut up = vec![1.0; k + q + 1];
            for j in 1..up.len() {
                up[j] = up[j - 1] * u;
            }
            let dx_q = (x[idx] - cutoff).powi(q as i32);
            for a in 0..k {
                m_q[a] += w * up[a] * dx_q;
                for b in 0..k {
                    g[a * k + b] += w * up[a + b];
                }
            }
        }
    }
    let g_inv = invert_matrix(&g, k)?;
    let mut bias_weight = 0.0;
    for j in 0..k {
        bias_weight += g_inv[j] * m_q[j];
    }
    Ok(bias_weight)
}

/// Exact CCT (2014) combined side influence map `orig_idx -> psi_bc_i` with HC1 residual scaling.
fn side_rbc_influence(
    side_p: &LocalPolySide,
    side_q: &LocalPolySide,
    bias_weight: f64,
) -> HashMap<usize, f64> {
    let kp = side_p.order + 1;
    let kq = side_q.order + 1;
    let scale_p = ((side_p.n_eff as f64) / ((side_p.n_eff - kp) as f64)).sqrt();
    let scale_q = ((side_q.n_eff as f64) / ((side_q.n_eff - kq) as f64)).sqrt();

    let mut inf_map = HashMap::with_capacity(side_p.n_eff.max(side_q.n_eff));
    for (i, &orig) in side_p.indices.iter().enumerate() {
        *inf_map.entry(orig).or_insert(0.0) += scale_p * side_p.influence[i];
    }
    for (i, &orig) in side_q.indices.iter().enumerate() {
        *inf_map.entry(orig).or_insert(0.0) -= bias_weight * scale_q * side_q.influence_highest[i];
    }
    inf_map
}

fn variance_from_influence_map(inf_map: &HashMap<usize, f64>, cluster: Option<&[i64]>) -> f64 {
    if let Some(cl) = cluster {
        let mut cs: HashMap<i64, f64> = HashMap::new();
        for (&orig, &psi) in inf_map {
            *cs.entry(cl[orig]).or_insert(0.0) += psi;
        }
        let g = cs.len();
        let scale = if g > 1 {
            (g as f64) / ((g - 1) as f64)
        } else {
            1.0
        };
        scale * cs.values().map(|&v| v * v).sum::<f64>()
    } else {
        inf_map.values().map(|&v| v * v).sum::<f64>()
    }
}

fn fuzzy_side_var_from_maps(
    inf_y: &HashMap<usize, f64>,
    inf_t: &HashMap<usize, f64>,
    tau: f64,
    fs_jump: f64,
    cluster: Option<&[i64]>,
) -> f64 {
    let mut combined: HashMap<usize, f64> = HashMap::with_capacity(inf_y.len().max(inf_t.len()));
    for (&orig, &py) in inf_y {
        *combined.entry(orig).or_insert(0.0) += py / fs_jump;
    }
    for (&orig, &pt) in inf_t {
        *combined.entry(orig).or_insert(0.0) -= (tau * pt) / fs_jump;
    }
    variance_from_influence_map(&combined, cluster)
}

fn fuzzy_conv_se(
    y_l: &LocalPolySide,
    y_r: &LocalPolySide,
    t_l: &LocalPolySide,
    t_r: &LocalPolySide,
    tau: f64,
    fs_jump: f64,
    cluster: Option<&[i64]>,
) -> f64 {
    let side_var = |ys: &LocalPolySide, ts: &LocalPolySide| -> f64 {
        let k = ys.order + 1;
        let dof_scale = (ys.n_eff as f64) / ((ys.n_eff - k) as f64);
        let combined: Vec<f64> = ys
            .influence
            .iter()
            .zip(ts.influence.iter())
            .map(|(&yi, &ti)| (yi - tau * ti) / fs_jump)
            .collect();
        if let Some(cl) = cluster {
            let mut cs: HashMap<i64, f64> = HashMap::new();
            for (i, &orig) in ys.indices.iter().enumerate() {
                *cs.entry(cl[orig]).or_insert(0.0) += combined[i];
            }
            let g = cs.len();
            let cl_scale = if g > 1 {
                (g as f64) / ((g - 1) as f64) * dof_scale
            } else {
                dof_scale
            };
            cl_scale * cs.values().map(|&v| v * v).sum::<f64>()
        } else {
            dof_scale * combined.iter().map(|&v| v * v).sum::<f64>()
        }
    };
    (side_var(y_l, t_l) + side_var(y_r, t_r)).max(0.0).sqrt()
}

/// Computes `n`-point Gauss-Legendre quadrature nodes and weights on `[0, 1]`.
#[must_use]
pub fn gauss_legendre_01(n: usize) -> (Vec<f64>, Vec<f64>) {
    let m = n.div_ceil(2);
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    for i in 0..m {
        let mut z = (std::f64::consts::PI * ((i as f64) + 0.75) / ((n as f64) + 0.5)).cos();
        let mut pp = 0.0;
        for _ in 0..30 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                let jf = j as f64;
                p1 = ((2.0 * jf - 1.0) * z * p2 - (jf - 1.0) * p3) / jf;
            }
            pp = (n as f64) * (z * p1 - p2) / (z * z - 1.0);
            let z1 = z;
            z = z1 - p1 / pp;
            if (z - z1).abs() < 1e-15 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - z * z) * pp * pp);
        nodes[i] = 0.5 * (1.0 - z);
        nodes[n - 1 - i] = 0.5 * (1.0 + z);
        weights[i] = 0.5 * w;
        weights[n - 1 - i] = 0.5 * w;
    }
    (nodes, weights)
}
