use rddiag_core::rdlocrand::{
    rdrandinf, rdsensitivity, rdwinselect, RandStat, RdRandInfConfig, RdSensitivityConfig,
    RdWinSelectConfig,
};
use rddiag_core::stats::Rng;

#[test]
fn rdrandinf_exact_mc_statistics_and_hl_ci() {
    // Small window where exact enumeration (12 choose 6 = 924) runs
    let x = vec![
        -0.5, -0.4, -0.3, -0.2, -0.15, -0.05, 0.05, 0.15, 0.2, 0.3, 0.4, 0.5,
    ];
    let y = vec![1.1, 0.9, 1.0, 1.2, 0.8, 1.0, 2.5, 2.7, 2.4, 2.6, 2.8, 2.5];

    for stat in [
        RandStat::DiffMeans,
        RandStat::Wilcoxon,
        RandStat::KolmogorovSmirnov,
        RandStat::LocalLinearCovariateAdj,
    ] {
        let res = rdrandinf(
            &x,
            &y,
            None,
            None,
            &RdRandInfConfig {
                cutoff: 0.0,
                w_left: -0.6,
                w_right: 0.6,
                stat,
                exact_threshold: 2000,
                ..Default::default()
            },
        )
        .expect("rdrandinf exact");
        assert!(res.used_exact);
        assert_eq!(res.permutations_used, 924);
        assert!(res.p_value_two_sided < 0.02);
        if stat != RandStat::KolmogorovSmirnov {
            let lo = res.ci_low.expect("ci_low");
            let hi = res.ci_high.expect("ci_high");
            let hl = res.hl_estimate.expect("hl");
            assert!(lo <= hl && hl <= hi);
            assert!(lo > 0.5);
        }
    }
}

#[test]
fn rdwinselect_detects_covariate_imbalance_boundary() {
    let mut rng = Rng::from_seed(31415);
    let n = 400;
    let mut x = Vec::with_capacity(n);
    let mut z1 = Vec::with_capacity(n);
    let mut z2 = Vec::with_capacity(n);
    for i in 0..n {
        let xi = -1.0 + 2.0 * ((i as f64) + 0.5) / (n as f64);
        let e1 = ((rng.next_u64() as f64) / (u64::MAX as f64)) - 0.5;
        let e2 = ((rng.next_u64() as f64) / (u64::MAX as f64)) - 0.5;
        // Balanced inside |x| <= 0.35, strong covariate jump outside |x| > 0.35
        let shift = if xi > 0.35 {
            1.8
        } else if xi < -0.35 {
            -1.8
        } else {
            0.0
        };
        x.push(xi);
        z1.push(shift + e1);
        z2.push(0.5 * shift + e2);
    }
    let res = rdwinselect(
        &x,
        &[z1, z2],
        &RdWinSelectConfig {
            cutoff: 0.0,
            windows: vec![0.15, 0.25, 0.34, 0.50, 0.70, 0.90],
            level: 0.15,
            reps: 300,
            seed: 42,
            ..Default::default()
        },
    )
    .expect("rdwinselect");

    assert!(
        res.selected_w <= 0.35,
        "expected selected_w <= 0.35, got {}",
        res.selected_w
    );
    let wide = res.rows.last().expect("wide row");
    assert!(wide.min_p_value < 0.01);
    assert!(wide.hotelling_p < 0.01);
}

#[test]
fn rdsensitivity_bounds_monotone_in_gamma() {
    let x = vec![
        -0.4, -0.35, -0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,
        0.4,
    ];
    let y = vec![
        0.1, 0.2, 0.0, 0.3, 0.15, 0.25, 0.05, 0.2, 1.5, 1.7, 1.6, 1.8, 1.4, 1.9, 1.65, 1.75,
    ];
    let res = rdsensitivity(
        &x,
        &y,
        &RdSensitivityConfig {
            cutoff: 0.0,
            windows: vec![0.45],
            gammas: vec![1.0, 1.5, 2.5, 5.0],
            stat: RandStat::Wilcoxon,
        },
    )
    .expect("rdsensitivity");

    assert_eq!(res.rows.len(), 4);
    assert!((res.rows[0].p_lower - res.rows[0].p_upper).abs() < 1e-12);
    for w in res.rows.windows(2) {
        assert!(w[1].p_upper >= w[0].p_upper - 1e-12);
        assert!(w[1].p_lower <= w[0].p_lower + 1e-12);
    }
}

#[test]
fn rdrandinf_returns_none_ci_when_min_p_exceeds_alpha() {
    // 4 observations (2 left, 2 right) => C(4, 2) = 6 => min p = 1/6 = 0.1667 >= 0.05
    let x = vec![-0.2, -0.1, 0.1, 0.2];
    let y = vec![0.0, 0.5, 5.0, 6.0];
    let res = rdrandinf(
        &x,
        &y,
        None,
        None,
        &RdRandInfConfig {
            cutoff: 0.0,
            w_left: -0.3,
            w_right: 0.3,
            stat: RandStat::DiffMeans,
            alpha: 0.05,
            exact_threshold: 100,
            ..Default::default()
        },
    )
    .expect("tiny window");
    assert!(res.used_exact);
    assert_eq!(res.permutations_used, 6);
    assert!(res.ci_low.is_none());
    assert!(res.ci_high.is_none());
}
