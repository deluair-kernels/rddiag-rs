use rddiag_core::linalg::Kernel;
use rddiag_core::rddensity::{
    cjm_kernel_constants, mccrary_test, rddensity, BwSelect, FitSelect, McCraryConfig,
    RdDensityConfig, VceMethod,
};
use rddiag_core::stats::{norm_pdf, Rng};

fn sample_standard_normal(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::from_seed(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = ((rng.next_u64() as f64) + 1.0) / ((u64::MAX as f64) + 2.0);
        let u2 = ((rng.next_u64() as f64) + 1.0) / ((u64::MAX as f64) + 2.0);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < n {
            out.push(r * theta.sin());
        }
    }
    out
}

#[test]
fn cjm_kernel_constants_match_exact_analytical_values() {
    let (v_tri, b_tri) = cjm_kernel_constants(2, Kernel::Triangular).expect("tri constants");
    assert!((v_tri - 40.0 / 7.0).abs() < 1e-12, "v_tri={v_tri}");
    assert!((b_tri + 3.0 / 7.0).abs() < 1e-12, "b_tri={b_tri}");

    let (v_uni, b_uni) = cjm_kernel_constants(2, Kernel::Uniform).expect("uni constants");
    assert!((v_uni - 192.0 / 35.0).abs() < 1e-12, "v_uni={v_uni}");
    assert!((b_uni + 0.6).abs() < 1e-12, "b_uni={b_uni}");
}

#[test]
fn rddensity_continuous_normal_does_not_reject_across_modes() {
    let x = sample_standard_normal(3000, 12345);
    let true_f0 = norm_pdf(0.0);

    for kernel in [Kernel::Triangular, Kernel::Epanechnikov, Kernel::Uniform] {
        for fit_select in [FitSelect::Unrestricted, FitSelect::Restricted] {
            for vce in [VceMethod::Jackknife, VceMethod::Plugin] {
                let cfg = RdDensityConfig {
                    cutoff: 0.0,
                    kernel,
                    fit_select,
                    vce,
                    bw_select: BwSelect::Comb,
                    ..Default::default()
                };
                let res = rddensity(&x, &cfg).expect("rddensity should succeed");
                assert!((res.f_left - true_f0).abs() < 0.08);
                assert!((res.f_right - true_f0).abs() < 0.08);
                assert!(
                    res.p_value > 0.01,
                    "unexpected rejection for N(0,1): p={}, kernel={:?}, fit={:?}, vce={:?}",
                    res.p_value,
                    kernel,
                    fit_select,
                    vce
                );
                assert!(!res.binomial_checks.is_empty());
            }
        }
    }
}

#[test]
fn rddensity_and_mccrary_detect_sorting_manipulation() {
    let mut x = sample_standard_normal(4000, 999);
    // Partial sorting manipulation: 65% of units in [-0.35, 0) manipulate into [0, 0.35]
    for (idx, xi) in x.iter_mut().enumerate() {
        if *xi >= -0.35 && *xi < 0.0 && (idx % 10) < 7 {
            *xi = -*xi * 0.9;
        }
    }

    for bw_sel in [
        BwSelect::Each,
        BwSelect::Comb,
        BwSelect::Sum,
        BwSelect::Diff,
    ] {
        let res = rddensity(
            &x,
            &RdDensityConfig {
                bw_select: bw_sel,
                ..Default::default()
            },
        )
        .expect("rddensity manipulated");
        assert!(res.f_right > res.f_left);
        assert!(res.t_stat > 3.0, "t_stat={} for {:?}", res.t_stat, bw_sel);
        assert!(res.p_value < 0.005);
    }

    let mc = mccrary_test(&x, &McCraryConfig::default()).expect("mccrary manipulated");
    assert!(mc.theta > 0.3);
    assert!(mc.z_stat > 4.0);
    assert!(mc.p_value < 1e-4);
}

#[test]
fn rddensity_handles_mass_points_and_rejects_invalid_inputs() {
    let mut x = sample_standard_normal(1000, 77);
    // Round to 0.05 increments to create mass points / ties
    for xi in &mut x {
        *xi = (*xi * 20.0).round() / 20.0;
    }
    let res = rddensity(
        &x,
        &RdDensityConfig {
            mass_points: true,
            ..Default::default()
        },
    )
    .expect("rddensity with ties");
    assert!(res.f_left.is_finite() && res.f_right.is_finite());

    assert!(rddensity(&[], &RdDensityConfig::default()).is_err());
    assert!(rddensity(&[1.0, 2.0, 3.0], &RdDensityConfig::default()).is_err());
}
