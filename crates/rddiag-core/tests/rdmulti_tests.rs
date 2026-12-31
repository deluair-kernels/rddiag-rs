use rddiag_core::rdmulti::{
    haversine_meters, rdmc, rdms, BoundarySpatialIndex, DistanceMetric, RdMcConfig, RdMsConfig,
};
use rddiag_core::stats::Rng;

#[test]
fn rdmc_recovers_heterogeneous_cutoffs_and_rejects_equality() {
    let mut rng = Rng::from_seed(777);
    let cutoffs = vec![-2.0, 0.0, 2.0];
    let taus = [1.0, 2.0, 3.5];
    let n_per = 800;
    let mut x = Vec::with_capacity(n_per * 3);
    let mut y = Vec::with_capacity(n_per * 3);
    let mut cid = Vec::with_capacity(n_per * 3);

    for (m, (&c, &tau)) in cutoffs.iter().zip(taus.iter()).enumerate() {
        for _ in 0..n_per {
            let dx = ((rng.next_u64() as f64) / (u64::MAX as f64)) * 1.6 - 0.8;
            let eps = (((rng.next_u64() as f64) / (u64::MAX as f64)) - 0.5) * 0.4;
            let tr = if dx >= 0.0 { 1.0 } else { 0.0 };
            x.push(c + dx);
            y.push(0.5 + 0.4 * dx + tau * tr + eps);
            cid.push(m);
        }
    }

    let res = rdmc(
        &x,
        &y,
        None,
        Some(&cid),
        None,
        &RdMcConfig {
            cutoffs: cutoffs.clone(),
            ..Default::default()
        },
    )
    .expect("rdmc");

    assert_eq!(res.by_cutoff.len(), 3);
    for (m, &tau) in taus.iter().enumerate() {
        assert!(
            (res.by_cutoff[m].rd.tau_rbc - tau).abs() < 0.12,
            "cutoff {m}: est={} vs true={tau}",
            res.by_cutoff[m].rd.tau_rbc
        );
    }
    assert!(res.heterogeneity_p_value < 1e-6);
    assert!(res.i_squared > 0.90);
}

#[test]
fn rdms_spatial_index_matches_bruteforce_and_recovers_boundary_jump() {
    // Polyline with 10 segments along s2 = 0.25 * sin(s1)
    let boundary: Vec<(f64, f64)> = (0..=10)
        .map(|k| {
            let sx = -1.0 + 0.2 * (k as f64);
            (sx, 0.25 * (2.0 * sx).sin())
        })
        .collect();
    let idx = BoundarySpatialIndex::from_polyline(&boundary, DistanceMetric::Euclidean)
        .expect("spatial index");

    let mut rng = Rng::from_seed(555);
    let n = 1200;
    let mut s1 = Vec::with_capacity(n);
    let mut s2 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut treated = Vec::with_capacity(n);

    for _ in 0..n {
        let px = ((rng.next_u64() as f64) / (u64::MAX as f64)) * 2.0 - 1.0;
        let py = ((rng.next_u64() as f64) / (u64::MAX as f64)) * 2.0 - 1.0;
        let tr = py >= 0.25 * (2.0 * px).sin();

        // Brute-force verify nearest segment distance
        let mut bf_dist = f64::INFINITY;
        for w in boundary.windows(2) {
            let (ax, ay) = w[0];
            let (bx, by) = w[1];
            let vx = bx - ax;
            let vy = by - ay;
            let t = (((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy)).clamp(0.0, 1.0);
            let qx = ax + t * vx;
            let qy = ay + t * vy;
            let d = ((px - qx).powi(2) + (py - qy).powi(2)).sqrt();
            if d < bf_dist {
                bf_dist = d;
            }
        }
        let (idx_dist, _, _, _) = idx.nearest_projection(px, py);
        assert!((idx_dist - bf_dist).abs() < 1e-13);

        let eps = (((rng.next_u64() as f64) / (u64::MAX as f64)) - 0.5) * 0.3;
        s1.push(px);
        s2.push(py);
        treated.push(tr);
        y.push(1.0 + 0.5 * px + (if tr { 1.75 } else { 0.0 }) + eps);
    }

    let res = rdms(
        &s1,
        &s2,
        &y,
        &treated,
        None,
        None,
        &RdMsConfig {
            boundary,
            metric: DistanceMetric::Euclidean,
            eval_points: vec![(-0.5, 0.25 * (-1.0_f64).sin()), (0.5, 0.25 * 1.0_f64.sin())],
            p: 1,
            kernel: rddiag_core::Kernel::Triangular,
            h: None,
            b: None,
            alpha: 0.05,
        },
    )
    .expect("rdms euclidean");
    assert!((res.pooled_boundary.tau_rbc - 1.75).abs() < 0.15);
    assert_eq!(res.by_point.len(), 2);

    // Geodesic Haversine sanity check (~111.19 km per degree latitude)
    let d_deg = haversine_meters(35.0, -84.0, 36.0, -84.0);
    assert!((d_deg - 111_195.0).abs() < 150.0);

    let geo_boundary = vec![(35.95, -84.1), (36.0, -83.9)];
    let mut gs1 = Vec::new();
    let mut gs2 = Vec::new();
    let mut gy = Vec::new();
    let mut gtr = Vec::new();
    for i in 0..300 {
        let lat = 35.85 + 0.25 * ((i as f64) / 300.0);
        let lon = -84.08 + 0.16 * (((i * 37) % 300) as f64 / 300.0);
        let tr = lat >= 35.975;
        gs1.push(lat);
        gs2.push(lon);
        gtr.push(tr);
        gy.push(if tr { 2.2 } else { 0.4 } + 0.1 * (lat - 35.975));
    }
    let geo_res = rdms(
        &gs1,
        &gs2,
        &gy,
        &gtr,
        None,
        None,
        &RdMsConfig {
            boundary: geo_boundary,
            metric: DistanceMetric::Geodesic,
            eval_points: Vec::new(),
            p: 1,
            kernel: rddiag_core::Kernel::Triangular,
            h: None,
            b: None,
            alpha: 0.05,
        },
    )
    .expect("rdms geodesic");
    assert!((geo_res.pooled_boundary.tau_rbc - 1.8).abs() < 0.25);
}
