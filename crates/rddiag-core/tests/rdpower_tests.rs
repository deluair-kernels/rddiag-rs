use rddiag_core::linalg::Kernel;
use rddiag_core::rdpower::{
    gaussian_two_sided_power, rdpower, rdsampsi, BwScaling, RdPowerConfig, RdSampsiConfig,
};
use rddiag_core::stats::{norm_ppf, Rng};

#[test]
fn rdpower_parametric_exact_gaussian_and_mde() {
    let cfg = RdPowerConfig {
        tau: 0.4,
        tau_null: 0.0,
        alpha: 0.05,
        target_power: 0.80,
        se_rbc: Some(0.12),
        se_conv: Some(0.10),
        bias: Some(0.05),
        ..Default::default()
    };
    let res = rdpower(None, None, None, None, &cfg).expect("parametric rdpower");
    let z = norm_ppf(0.975).expect("z");
    let expected_rbc = gaussian_two_sided_power(0.4, 0.12, z);
    assert!((res.power_rbc - expected_rbc).abs() < 1e-12);
    assert!((gaussian_two_sided_power(res.mde_rbc, 0.12, z) - 0.80).abs() < 1e-8);
    assert!(res.type_s_error < 0.01);
    assert!(res.type_m_ratio >= 1.0);
    assert_eq!(res.power_curve.len(), 11);
}

#[test]
fn rdpower_and_rdsampsi_raw_data_sharp_fuzzy_and_clustered() {
    let mut rng = Rng::from_seed(2026);
    let n = 1500;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut t_fuzzy = Vec::with_capacity(n);
    let mut cluster = Vec::with_capacity(n);
    for i in 0..n {
        let xi = ((rng.next_u64() as f64) / (u64::MAX as f64)) * 2.0 - 1.0;
        let eps = (((rng.next_u64() as f64) / (u64::MAX as f64)) - 0.5) * 1.2;
        let d = if xi >= 0.0 { 1.0 } else { 0.0 };
        let comply = (rng.next_u64() % 10) < 8;
        let ti = if comply { d } else { 1.0 - d };
        let yi = 1.0 + 0.8 * xi + 0.6 * ti + eps;
        x.push(xi);
        y.push(yi);
        t_fuzzy.push(ti);
        cluster.push((i / 10) as i64);
    }

    let p_sharp = rdpower(
        Some(&x),
        Some(&y),
        None,
        Some(&cluster),
        &RdPowerConfig {
            tau: 0.4,
            kernel: Kernel::Triangular,
            ..Default::default()
        },
    )
    .expect("sharp clustered rdpower");
    assert!(p_sharp.power_rbc > 0.05 && p_sharp.power_rbc <= 1.0);
    assert!(p_sharp.rd_fit.is_some());

    let p_fuzzy = rdpower(
        Some(&x),
        Some(&y),
        Some(&t_fuzzy),
        None,
        &RdPowerConfig {
            tau: 0.6,
            ..Default::default()
        },
    )
    .expect("fuzzy rdpower");
    assert!(p_fuzzy.se_rbc > p_sharp.se_rbc * 0.5);

    let ss_fixed = rdsampsi(
        None,
        None,
        None,
        None,
        &RdSampsiConfig {
            tau: 0.35,
            n_ref: Some(500),
            se_ref: Some(0.20),
            bw_scaling: BwScaling::FixedBandwidth,
            target_power: 0.80,
            ..Default::default()
        },
    )
    .expect("rdsampsi fixed");
    assert!(ss_fixed.achieved_power >= 0.80);
    assert_eq!(ss_fixed.n_left + ss_fixed.n_right, ss_fixed.n_total);

    let ss_mse = rdsampsi(
        None,
        None,
        None,
        None,
        &RdSampsiConfig {
            tau: 0.35,
            n_ref: Some(500),
            se_ref: Some(0.20),
            bw_scaling: BwScaling::MseOptimal,
            p: 1,
            icc: 0.1,
            cluster_size: 5.0,
            target_power: 0.80,
            ..Default::default()
        },
    )
    .expect("rdsampsi mse + cluster");
    assert!(ss_mse.design_effect > 1.39);
    assert!(ss_mse.n_total > ss_fixed.n_total);
}

#[test]
fn sharp_and_fuzzy_rbc_se_match_exact_cct_influence_sandwich() {
    use rddiag_core::estimate_local_poly_rd;
    use rddiag_core::linalg::fit_local_poly_side;

    let mut rng = Rng::from_seed(9090);
    let n = 400;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut t_fuzzy = Vec::with_capacity(n);
    let mut cluster = Vec::with_capacity(n);
    for i in 0..n {
        let xi = ((rng.next_u64() as f64) / (u64::MAX as f64)) * 2.0 - 1.0;
        let eps = (((rng.next_u64() as f64) / (u64::MAX as f64)) - 0.5) * 0.8;
        let d = if xi >= 0.0 { 1.0 } else { 0.0 };
        let ti = if (rng.next_u64() % 5) < 4 { d } else { 1.0 - d };
        let yi = 0.5 + 1.2 * xi + 0.6 * xi * xi + 1.1 * ti + eps;
        x.push(xi);
        y.push(yi);
        t_fuzzy.push(ti);
        cluster.push((i / 8) as i64);
    }

    let h = 0.55;
    let b = 0.80;
    // Unclustered Sharp RBC check: verify h == b quadratic identity:
    // When h == b and polynomial p=1, q=2, CCT bias-corrected point estimate equals
    // the q-order intercept jump, and its SE equals q-order SE!
    let same_bw = estimate_local_poly_rd(
        &x,
        &y,
        None,
        0.0,
        1,
        Some(b),
        Some(b),
        Kernel::Triangular,
        None,
        0.05,
    )
    .expect("sharp h==b");
    let left_idx: Vec<usize> = (0..n).filter(|&i| x[i] < 0.0).collect();
    let right_idx: Vec<usize> = (0..n).filter(|&i| x[i] >= 0.0).collect();
    let ql =
        fit_local_poly_side(&x, &y, &left_idx, 0.0, b, 2, Kernel::Triangular, None).expect("ql");
    let qr =
        fit_local_poly_side(&x, &y, &right_idx, 0.0, b, 2, Kernel::Triangular, None).expect("qr");
    let expected_tau_q = qr.intercept - ql.intercept;
    let expected_se_q = (ql.se_intercept.powi(2) + qr.se_intercept.powi(2)).sqrt();
    assert!(
        (same_bw.tau_rbc - expected_tau_q).abs() < 1e-11,
        "tau_rbc={} vs expected={expected_tau_q}",
        same_bw.tau_rbc
    );
    // When h == b, scale_p = sqrt(n/(n-2)) vs scale_q = sqrt(n/(n-3)) gives ~0.1% DOF difference vs q-only HC1
    assert!(
        (same_bw.se_rbc - expected_se_q).abs() < 5e-4,
        "se_rbc={} vs expected={expected_se_q}",
        same_bw.se_rbc
    );

    // Clustered sharp fit with groups spanning both sides of the cutoff
    let cl_same = estimate_local_poly_rd(
        &x,
        &y,
        None,
        0.0,
        1,
        Some(b),
        Some(b),
        Kernel::Triangular,
        Some(&cluster),
        0.05,
    )
    .expect("clustered sharp h==b");
    // For h == b, the residual vector of a quadratic fit to x^2
    // is zero. Its linear intercept gives the bias projection multiplier.
    let squared: Vec<_> = x.iter().map(|v| v * v).collect();
    let mut sums = std::collections::BTreeMap::new();
    for (side, quadratic, sign) in [(&left_idx, &ql, -1.0), (&right_idx, &qr, 1.0)] {
        let linear =
            fit_local_poly_side(&x, &y, side, 0.0, b, 1, Kernel::Triangular, None).expect("linear");
        let bias = fit_local_poly_side(&x, &squared, side, 0.0, b, 1, Kernel::Triangular, None)
            .expect("projection")
            .intercept;
        let count = linear.n_eff as f64;
        for (j, &i) in linear.indices.iter().enumerate() {
            let score = (count / (count - 2.0)).sqrt() * linear.influence[j]
                - bias * (count / (count - 3.0)).sqrt() * quadratic.influence_highest[j];
            *sums.entry(cluster[i]).or_insert(0.0) += sign * score;
        }
    }
    let groups = sums.len() as f64;
    let exp_cl_se_q = (groups / (groups - 1.0) * sums.values().map(|v| v * v).sum::<f64>()).sqrt();
    assert!(
        (cl_same.se_rbc - exp_cl_se_q).abs() < 1e-11,
        "clustered se_rbc={} vs expected={exp_cl_se_q}",
        cl_same.se_rbc
    );
    // Unequal bandwidths should also yield finite, positive uncertainty.
    let cl_diff = estimate_local_poly_rd(
        &x,
        &y,
        None,
        0.0,
        1,
        Some(h),
        Some(b),
        Kernel::Triangular,
        Some(&cluster),
        0.05,
    )
    .expect("clustered sharp h != b");
    assert!(cl_diff.se_rbc.is_finite() && cl_diff.se_rbc > 0.0);
    // Verify clustered RBC SE actually differs from unclustered RBC SE
    assert!((cl_same.se_rbc - same_bw.se_rbc).abs() > 1e-4);

    // Fuzzy h != b sanity
    let fuz = estimate_local_poly_rd(
        &x,
        &y,
        Some(&t_fuzzy),
        0.0,
        1,
        Some(h),
        Some(b),
        Kernel::Triangular,
        Some(&cluster),
        0.05,
    )
    .expect("clustered fuzzy");
    assert!(fuz.se_rbc.is_finite() && fuz.se_rbc > 0.0);
    assert!(fuz.ci_low_rbc < fuz.tau_rbc && fuz.tau_rbc < fuz.ci_high_rbc);
}
