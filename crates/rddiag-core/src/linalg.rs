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
    if k == 0 || n.checked_mul(k) != Some(x.len()) || y.len() != n || w.len() != n {
        return Err(RddiagError::InvalidInput(
            "dimension mismatch in solve_wls".into(),
        ));
    }
    if w.iter().any(|v| !v.is_finite() || *v < 0.0) || x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(RddiagError::InvalidInput(
            "non-finite design or invalid weight".into(),
        ));
    }
    // Column-pivoted Householder QR on sqrt(W) X. Store columns contiguously
    // and apply each reflector to the response alongside the remaining columns.
    let roots: Vec<_> = w.iter().map(|v| v.sqrt()).collect();
    let mut cols: Vec<Vec<_>> = (0..k)
        .map(|j| (0..n).map(|i| x[i * k + j] * roots[i]).collect())
        .collect();
    let mut rhs: Vec<_> = y.iter().zip(&roots).map(|(a, b)| a * b).collect();
    let mut perm: Vec<_> = (0..k).collect();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut tol = 0.0;
    for j in 0..k {
        let mut pivot = j;
        let mut len = 0.0;
        for (i, col) in cols.iter().enumerate().skip(j) {
            let size = norm(&col[j..]);
            if size > len {
                pivot = i;
                len = size;
            }
        }
        if j == 0 {
            tol = len * f64::EPSILON * n as f64;
        }
        if !len.is_finite() || len <= tol {
            return Err(RddiagError::SingularMatrix(format!(
                "weighted design has numerical rank {j} of {k}"
            )));
        }
        cols.swap(j, pivot);
        perm.swap(j, pivot);
        let (left, right) = cols.split_at_mut(j + 1);
        let v = &mut left[j][j..];
        let diag = -len.copysign(v[0]);
        v[0] -= diag;
        let den = v[0];
        for value in v.iter_mut() {
            *value /= den;
        }
        let tau = -den / diag;
        for col in right.iter_mut().chain(std::iter::once(&mut rhs)) {
            let tail = &mut col[j..];
            let factor = tau * v.iter().zip(tail.iter()).map(|(a, b)| a * b).sum::<f64>();
            for (value, weight) in tail.iter_mut().zip(v.iter()) {
                *value -= factor * weight;
            }
        }
        v[0] = diag;
    }
    // Back solve for beta and P R^-1. The sandwich bread is P R^-1 R^-T P^T.
    let mut beta = vec![0.0; k];
    let mut ri = vec![0.0; k * k];
    for i in (0..k).rev() {
        let r = perm[i];
        let diag = cols[i][i];
        beta[r] = (rhs[i] - (i + 1..k).map(|j| cols[j][i] * beta[perm[j]]).sum::<f64>()) / diag;
        for a in i..k {
            let dot = (i + 1..=a)
                .map(|j| cols[j][i] * ri[perm[j] * k + a])
                .sum::<f64>();
            ri[r * k + a] = (f64::from(i == a) - dot) / diag;
        }
    }
    let mut inv = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            inv[i * k + j] = (0..k).map(|a| ri[i * k + a] * ri[j * k + a]).sum();
        }
    }
    if inv.iter().chain(&beta).any(|v| !v.is_finite()) {
        return Err(RddiagError::SingularMatrix("weighted fit overflow".into()));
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
    if p > 12
        || x.len() != y.len()
        || cluster.is_some_and(|cl| cl.len() != x.len())
        || indices.iter().any(|&i| i >= x.len())
    {
        return Err(RddiagError::InvalidInput(
            "invalid polynomial order or side dimensions".into(),
        ));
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
    if p > 10 || x.len() != y.len() {
        return Err(RddiagError::InvalidInput(
            "invalid order or dimensions".into(),
        ));
    }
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
    if p > 10 {
        return Err(RddiagError::InvalidInput(
            "polynomial order must be <= 10".into(),
        ));
    }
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
    if p > 10 || !cutoff.is_finite() || !(alpha > 0.0 && alpha < 1.0) {
        return Err(RddiagError::InvalidInput(
            "require finite cutoff, p <= 10 and 0 < alpha < 1".into(),
        ));
    }
    crate::stats::validate_finite("x", x)?;
    crate::stats::validate_finite("y", y)?;
    if let Some(t) = t_fuzzy {
        crate::stats::validate_finite("t_fuzzy", t)?;
    }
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

    // Combine both sides before summing by cluster. A single cluster may
    // contribute to both fits and to both terms of the fuzzy delta method.
    let treatment = if let Some(tf) = t_fuzzy {
        Some([
            fit_local_poly_side(x, tf, &left_idx, cutoff, h, p, kernel, None)?,
            fit_local_poly_side(x, tf, &right_idx, cutoff, h, p, kernel, None)?,
            fit_local_poly_side(x, tf, &left_idx, cutoff, b, q, kernel, None)?,
            fit_local_poly_side(x, tf, &right_idx, cutoff, b, q, kernel, None)?,
        ])
    } else {
        None
    };
    let outcome = [y_l_p, y_r_p, y_l_q, y_r_q];
    let estimate = |corrected: bool| -> Result<(f64, f64), RddiagError> {
        let jump = |s: &[LocalPolySide; 4]| {
            let raw = s[1].intercept - s[0].intercept;
            if corrected {
                raw + bw_l * s[2].beta[q] - bw_r * s[3].beta[q]
            } else {
                raw
            }
        };
        let fs = treatment.as_ref().map_or(1.0, jump);
        if fs.abs() < 1e-12 {
            return Err(RddiagError::SingularMatrix(
                "fuzzy first-stage jump is numerically zero".into(),
            ));
        }
        let tau = jump(&outcome) / fs;
        let mut scores = vec![0.0; n];
        let mut active = vec![false; n];
        for (j, factor) in [-1.0, 1.0, bw_l, -bw_r]
            .into_iter()
            .take(if corrected { 4 } else { 2 })
            .enumerate()
        {
            let side = &outcome[j];
            let scale =
                factor / fs * (side.n_eff as f64 / (side.n_eff - side.order - 1) as f64).sqrt();
            for (i, &idx) in side.indices.iter().enumerate() {
                let value = |s: &LocalPolySide| {
                    if j < 2 {
                        s.influence[i]
                    } else {
                        s.influence_highest[i]
                    }
                };
                let first = treatment.as_ref().map_or(0.0, |t| value(&t[j]));
                scores[idx] += scale * (value(side) - tau * first);
                active[idx] = true;
            }
        }
        let var = if let Some(ids) = cluster {
            let mut groups = std::collections::BTreeMap::new();
            for (i, score) in scores.iter().enumerate() {
                if active[i] {
                    *groups.entry(ids[i]).or_insert(0.0) += score;
                }
            }
            let g = groups.len() as f64;
            if g < 2.0 {
                return Err(RddiagError::InsufficientData(
                    "need two active clusters".into(),
                ));
            }
            g / (g - 1.0) * groups.values().map(|v| v * v).sum::<f64>()
        } else {
            scores.iter().map(|v| v * v).sum::<f64>()
        };
        if !tau.is_finite() || !var.is_finite() || var <= 0.0 {
            return Err(RddiagError::ConvergenceFailure(
                "non-finite jump or degenerate variance".into(),
            ));
        }
        Ok((tau, var.sqrt()))
    };
    let (tau_conv, se_conv) = estimate(false)?;
    let (tau_rbc, se_rbc) = estimate(true)?;
    let z = tau_rbc / se_rbc;
    let p_val = 2.0 * crate::stats::norm_cdf(-z.abs());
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
        n_eff_left: outcome[0].n_eff,
        n_eff_right: outcome[1].n_eff,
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
    let mut design = Vec::new();
    let mut target = Vec::new();
    let mut weights = Vec::new();
    for &idx in indices {
        let u = (x[idx] - cutoff) / h;
        let w = kernel.eval(u);
        if w > 0.0 {
            let mut power = 1.0;
            for _ in 0..k {
                design.push(power);
                power *= u;
            }
            target.push((x[idx] - cutoff).powi(q as i32));
            weights.push(w);
        }
    }
    Ok(solve_wls(&design, &target, &weights, target.len(), k)?.0[0])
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
