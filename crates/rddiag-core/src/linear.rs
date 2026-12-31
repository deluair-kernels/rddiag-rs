//! Triangular local-linear RD with separate slopes and a common bandwidth.
use crate::RddiagError;

/// Conventional sharp RD estimate in outcome units.
#[derive(Debug, Clone, Copy)]
pub struct LinearFit {
    /// Right intercept minus left intercept.
    pub jump: f64,
    /// Heteroskedasticity-consistent standard error.
    pub se: f64,
    /// Positive weight counts, left then right.
    pub counts: [usize; 2],
}

/// Two-pass, constant-space HC0 estimator. Scores equal to the cutoff go right.
/// Uses normalized moments, rejecting poorly conditioned designs.
pub fn local_linear(x: &[f64], y: &[f64], cutoff: f64, h: f64) -> Result<LinearFit, RddiagError> {
    if x.len() != y.len() || !cutoff.is_finite() || !h.is_finite() || h <= 0.0 {
        return Err(RddiagError::InvalidInput(
            "invalid dimensions, cutoff or bandwidth".into(),
        ));
    }
    let scale = h.recip();
    let parts = chunks(x, y, |x, y| {
        let mut sums = [[0.0; 5]; 2];
        let mut counts = [0; 2];

        for (&xi, &yi) in x.iter().zip(y) {
            let u = (xi - cutoff) * scale;
            if !u.is_finite() || !yi.is_finite() {
                return Err(RddiagError::InvalidInput("non-finite observation".into()));
            }
            let w = 1.0 - u.abs();
            if w <= 0.0 {
                continue;
            }
            let j = usize::from(xi >= cutoff);
            counts[j] += 1;
            let s = &mut sums[j];
            s[0] += w;
            s[1] = w.mul_add(u, s[1]);
            s[2] = (w * u).mul_add(u, s[2]);
            s[3] = w.mul_add(yi, s[3]);
            s[4] = (w * u).mul_add(yi, s[4]);
        }
        Ok((sums, counts))
    })?;
    let mut sums = [[0.0; 5]; 2];
    let mut counts = [0; 2];
    for (partial, ns) in parts {
        for j in 0..2 {
            counts[j] += ns[j];
            for (sum, v) in sums[j].iter_mut().zip(partial[j]) {
                *sum += v;
            }
        }
    }
    let mut fit = [[0.0; 4]; 2];
    for j in 0..2 {
        let [a, b, c, d, e] = sums[j];
        let det = a * c - b * b;
        if counts[j] <= 2 || det <= 64.0 * f64::EPSILON * a * c {
            return Err(RddiagError::SingularMatrix(
                "insufficient variation on one side".into(),
            ));
        }
        fit[j] = [
            (c * d - b * e) / det,
            (a * e - b * d) / det,
            c / det,
            -b / det,
        ];
    }
    let variance: f64 = chunks(x, y, |x, y| {
        let mut ss = [0.0; 4];
        for (xs, ys) in x.chunks(4).zip(y.chunks(4)) {
            for ((sum, &xi), &yi) in ss.iter_mut().zip(xs).zip(ys) {
                let u = (xi - cutoff) * scale;
                let w = (1.0 - u.abs()).max(0.0);
                let [intercept, slope, l0, l1] = fit[usize::from(xi >= cutoff)];
                let influence = (-slope).mul_add(u, yi - intercept) * w * l1.mul_add(u, l0);
                *sum = influence.mul_add(influence, *sum);
            }
        }
        Ok(ss.iter().sum::<f64>())
    })?
    .into_iter()
    .sum();
    let jump = fit[1][0] - fit[0][0];
    if !jump.is_finite() || !variance.is_finite() {
        return Err(RddiagError::InvalidInput(
            "overflow in local linear fit".into(),
        ));
    }
    Ok(LinearFit {
        jump,
        se: variance.sqrt(),
        counts,
    })
}

// Each pass reduces contiguous score/outcome slices in a fixed order.
fn chunks<T: Send>(
    x: &[f64],
    y: &[f64],
    f: impl Fn(&[f64], &[f64]) -> Result<T, RddiagError> + Sync,
) -> Result<Vec<T>, RddiagError> {
    if x.len() < 131072 {
        return Ok(vec![f(x, y)?]);
    }
    std::thread::scope(|scope| {
        let block = x.len().div_ceil(4);
        let mut jobs = Vec::with_capacity(3);
        let fun = &f;
        for (xs, ys) in x.chunks(block).zip(y.chunks(block)).skip(1) {
            jobs.push(scope.spawn(move || fun(xs, ys)));
        }
        let mut out = Vec::with_capacity(4);
        out.push(f(&x[..block], &y[..block])?);
        for job in jobs {
            out.push(
                job.join()
                    .map_err(|_| RddiagError::IoError("RD worker failed".into()))??,
            );
        }
        Ok(out)
    })
}

/// Covariance estimator for the four-parameter local linear regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variance {
    /// Unadjusted sandwich.
    Hc0,
    /// Degrees of freedom correction.
    Hc1,
    /// Divide squared residuals by one minus leverage.
    Hc2,
    /// Delete-one leverage correction.
    Hc3,
    /// Finite sample corrected cluster scores.
    Crv1,
    /// Cluster inverse square root adjustment in weighted coordinates.
    Crv2,
    /// Leave-cluster-out adjustment about the full fit.
    Crv3,
    /// Bartlett covariance in original row order, with maximum lag.
    Hac(usize),
    /// Fixed-design wild bootstrap with independent Rademacher multipliers.
    Bootstrap {
        /// Number of draws.
        reps: usize,
        /// Reproducible seed.
        seed: u64,
    },
}

#[derive(Default, Clone, Copy)]
struct Block {
    gram: [f64; 3],
    score: [f64; 2],
}

impl Block {
    // For Z with orthonormal columns, Z_g' f(Z_g Z_g') = f(Z_g' Z_g) Z_g'.
    // This computes CR2/3 with two-dimensional blocks even for large groups.
    fn adjusted(&self, method: Variance) -> Result<[f64; 2], RddiagError> {
        if method == Variance::Crv1 {
            return Ok(self.score);
        }
        let [a, b, c] = self.gram;
        let [x, y] = self.score;
        let angle = 0.5 * (2.0 * b).atan2(a - c);
        let (s, t) = angle.sin_cos();
        let mid = 0.5 * (a + c);
        let delta = (0.5 * (a - c)).hypot(b);
        let small = 1.0 - mid - delta;
        let large = 1.0 - mid + delta;
        if small <= 1e-12 {
            return Err(RddiagError::SingularMatrix(
                "deleting a cluster destroys identification".into(),
            ));
        }
        let power = if method == Variance::Crv2 { -0.5 } else { -1.0 };
        let high = (t * x + s * y) * small.powf(power);
        let low = (t * y - s * x) * large.powf(power);
        Ok([t * high - s * low, s * high + t * low])
    }
}

/// Fit a sharp local-linear jump. Cluster IDs can span both sides of the cutoff.
pub fn linear_inference(
    x: &[f64],
    y: &[f64],
    cutoff: f64,
    h: f64,
    method: Variance,
    cluster: Option<&[i64]>,
) -> Result<LinearFit, RddiagError> {
    use std::collections::BTreeMap;
    let clustered = matches!(method, Variance::Crv1 | Variance::Crv2 | Variance::Crv3);
    if clustered != cluster.is_some() || cluster.is_some_and(|ids| ids.len() != x.len()) {
        return Err(RddiagError::InvalidInput(
            "provide aligned cluster IDs only for CRV methods".into(),
        ));
    }
    let mut fit = local_linear(x, y, cutoff, h)?;
    let n = fit.counts.iter().sum::<usize>() as f64;
    if method == Variance::Hc0 {
        return Ok(fit);
    }
    if method == Variance::Hc1 {
        fit.se *= (n / (n - 4.0)).sqrt();
        return Ok(fit);
    }
    let mut scores = vec![0.0; x.len()];
    let mut groups = BTreeMap::<i64, [Block; 2]>::new();
    let mut contrast = [[0.0; 2]; 2];
    for (j, direction) in [-1.0, 1.0].into_iter().enumerate() {
        let mut design = Vec::new();
        let mut response = Vec::new();
        let mut weights = Vec::new();
        let mut indices = Vec::new();
        for (i, &xi) in x.iter().enumerate() {
            let u = (xi - cutoff) * h.recip();
            if usize::from(xi >= cutoff) == j && u.abs() < 1.0 {
                design.extend([1.0, u]);
                response.push(y[i]);
                weights.push(1.0 - u.abs());
                indices.push(i);
            }
        }
        let (_, bread, resid) =
            crate::linalg::solve_wls(&design, &response, &weights, indices.len(), 2)?;
        let sum = weights.iter().sum::<f64>();
        let center = -bread[1] / bread[3];
        let z0 = 1.0 / sum.sqrt();
        let scale = bread[3].sqrt();
        contrast[j] = [direction * z0, -direction * center * scale];
        for (r, &i) in indices.iter().enumerate() {
            let z1 = (design[2 * r + 1] - center) * scale;
            let w = weights[r];
            let wr = w * resid[r];
            if let Some(ids) = cluster {
                let b = &mut groups.entry(ids[i]).or_default()[j];
                b.gram[0] += w * z0 * z0;
                b.gram[1] += w * z0 * z1;
                b.gram[2] += w * z1 * z1;
                b.score[0] += wr * z0;
                b.score[1] += wr * z1;
            } else {
                let leave = 1.0 - w * (z0 * z0 + z1 * z1);
                if matches!(method, Variance::Hc2 | Variance::Hc3) && leave <= 1e-12 {
                    return Err(RddiagError::SingularMatrix("unit leverage".into()));
                }
                let divisor = match method {
                    Variance::Hc2 => leave.sqrt(),
                    Variance::Hc3 => leave,
                    _ => 1.0,
                };
                scores[i] = wr * (contrast[j][0] * z0 + contrast[j][1] * z1) / divisor;
            }
        }
    }
    let variance = match method {
        Variance::Crv1 | Variance::Crv2 | Variance::Crv3 => {
            let g = groups.len() as f64;
            if g < 2.0 {
                return Err(RddiagError::InsufficientData(
                    "need two active clusters".into(),
                ));
            }
            let mut ss = 0.0;
            for blocks in groups.values() {
                let mut psi = 0.0;
                for j in 0..2 {
                    let [a, b] = blocks[j].adjusted(method)?;
                    psi += a * contrast[j][0] + b * contrast[j][1];
                }
                ss += psi * psi;
            }
            ss * match method {
                Variance::Crv1 => g / (g - 1.0) * (n - 1.0) / (n - 4.0),
                Variance::Crv3 => (g - 1.0) / g,
                _ => 1.0,
            }
        }
        Variance::Hac(lags) => {
            if lags >= x.len() {
                return Err(RddiagError::InvalidInput(
                    "lags must be less than row count".into(),
                ));
            }
            let mut ss = scores.iter().map(|v| v * v).sum::<f64>();
            for lag in 1..=lags {
                let cov = scores
                    .iter()
                    .zip(&scores[lag..])
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                ss += 2.0 * (1.0 - lag as f64 / (lags + 1) as f64) * cov;
            }
            ss
        }
        Variance::Bootstrap { reps, seed } => {
            if reps < 2 {
                return Err(RddiagError::InvalidInput(
                    "bootstrap requires at least two draws".into(),
                ));
            }
            let mut rng = crate::stats::Rng::from_seed(seed);
            let (mut mean, mut ss) = (0.0, 0.0);
            for rep in 1..=reps {
                let draw = scores
                    .iter()
                    .map(|&v| if rng.next_u64() & 1 == 0 { v } else { -v })
                    .sum::<f64>();
                let delta = draw - mean;
                mean += delta / rep as f64;
                ss += delta * (draw - mean);
            }
            ss / (reps - 1) as f64
        }
        _ => scores.iter().map(|v| v * v).sum(),
    };
    if !variance.is_finite() || variance < 0.0 {
        return Err(RddiagError::ConvergenceFailure("invalid variance".into()));
    }
    fit.se = variance.sqrt();
    Ok(fit)
}
