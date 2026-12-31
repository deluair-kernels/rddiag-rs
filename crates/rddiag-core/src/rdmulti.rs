//! Multi-cutoff RD (`rdmc`) and 2D geographic/multi-score boundary RD (`rdms`).

use std::collections::HashMap;

use crate::error::RddiagError;
use crate::linalg::{estimate_local_poly_rd, Kernel, LocalPolyRdResult};
use crate::stats::{chi2_sf, validate_finite};

/// Configuration for multi-cutoff RD (`rdmc`).
#[derive(Debug, Clone)]
pub struct RdMcConfig {
    /// Vector of cutoffs `c_1, ..., c_M`.
    pub cutoffs: Vec<f64>,
    /// Polynomial order `p` (default `1`).
    pub p: usize,
    /// Kernel function (default `Triangular`).
    pub kernel: Kernel,
    /// Optional per-cutoff point bandwidths (length `M`).
    pub h_list: Option<Vec<f64>>,
    /// Optional per-cutoff bias bandwidths (length `M`).
    pub b_list: Option<Vec<f64>>,
    /// Significance level `alpha` (default `0.05`).
    pub alpha: f64,
}

impl Default for RdMcConfig {
    fn default() -> Self {
        Self {
            cutoffs: vec![0.0],
            p: 1,
            kernel: Kernel::Triangular,
            h_list: None,
            b_list: None,
            alpha: 0.05,
        }
    }
}

/// Per-cutoff estimation row in `rdmc`.
#[derive(Debug, Clone)]
pub struct CutoffEstimate {
    /// Cutoff index `0..M`.
    pub cutoff_index: usize,
    /// Cutoff threshold `c_m`.
    pub cutoff: f64,
    /// Local-polynomial RD estimate & inference.
    pub rd: LocalPolyRdResult,
    /// Inverse-variance weight assigned in pooled IVW average.
    pub ivw_weight: f64,
    /// Sample-share weight assigned in pooled sample-weighted average.
    pub sample_weight: f64,
}

/// Result of multi-cutoff RD (`rdmc`).
#[derive(Debug, Clone)]
pub struct RdMcResult {
    /// Per-cutoff estimates.
    pub by_cutoff: Vec<CutoffEstimate>,
    /// Pooled RD fit on centered running variable `X - c_i`.
    pub pooled_centered: LocalPolyRdResult,
    /// Inverse-variance weighted pooled estimate across cutoffs.
    pub tau_ivw: f64,
    /// Standard error of `tau_ivw`.
    pub se_ivw: f64,
    /// Effective-sample-weighted pooled estimate across cutoffs.
    pub tau_sample_weighted: f64,
    /// Standard error of `tau_sample_weighted`.
    pub se_sample_weighted: f64,
    /// Heterogeneity Wald / Cochran Q statistic `H_0: tau_1 = ... = tau_M`.
    pub heterogeneity_q: f64,
    /// Degrees of freedom `M - 1`.
    pub heterogeneity_df: usize,
    /// Heterogeneity test p-value.
    pub heterogeneity_p_value: f64,
    /// Higgins `I^2` heterogeneity share in `[0, 1]`.
    pub i_squared: f64,
}

/// Runs multi-cutoff RD (`rdmc`) for sharp or fuzzy designs.
pub fn rdmc(
    x: &[f64],
    y: &[f64],
    t_fuzzy: Option<&[f64]>,
    cutoff_id: Option<&[usize]>,
    cluster: Option<&[i64]>,
    cfg: &RdMcConfig,
) -> Result<RdMcResult, RddiagError> {
    validate_finite("x", x)?;
    validate_finite("y", y)?;
    let n = x.len();
    if y.len() != n {
        return Err(RddiagError::InvalidInput("x and y lengths differ".into()));
    }
    if cfg.cutoffs.is_empty() {
        return Err(RddiagError::InvalidInput(
            "rdmc requires at least one cutoff".into(),
        ));
    }
    validate_finite("cutoffs", &cfg.cutoffs)?;
    let m_cutoffs = cfg.cutoffs.len();
    if let Some(hl) = &cfg.h_list {
        if hl.len() != m_cutoffs {
            return Err(RddiagError::InvalidInput(
                "h_list length must match cutoffs length".into(),
            ));
        }
    }
    if let Some(bl) = &cfg.b_list {
        if bl.len() != m_cutoffs {
            return Err(RddiagError::InvalidInput(
                "b_list length must match cutoffs length".into(),
            ));
        }
    }

    // Assign each observation to its cutoff index
    let assigned: Vec<usize> = if let Some(cid) = cutoff_id {
        if cid.len() != n {
            return Err(RddiagError::InvalidInput(
                "cutoff_id length differs from x".into(),
            ));
        }
        for &c in cid {
            if c >= m_cutoffs {
                return Err(RddiagError::InvalidInput(format!(
                    "cutoff_id {c} out of range 0..{m_cutoffs}"
                )));
            }
        }
        cid.to_vec()
    } else {
        x.iter()
            .map(|&xi| {
                let mut best_m = 0usize;
                let mut best_d = (xi - cfg.cutoffs[0]).abs();
                for (m, &cm) in cfg.cutoffs.iter().enumerate().skip(1) {
                    let d = (xi - cm).abs();
                    if d < best_d {
                        best_d = d;
                        best_m = m;
                    }
                }
                best_m
            })
            .collect()
    };

    // Centered running variable for pooled estimation
    let x_centered: Vec<f64> = (0..n).map(|i| x[i] - cfg.cutoffs[assigned[i]]).collect();
    let pooled_centered = estimate_local_poly_rd(
        &x_centered,
        y,
        t_fuzzy,
        0.0,
        cfg.p,
        None,
        None,
        cfg.kernel,
        cluster,
        cfg.alpha,
    )?;

    // Per-cutoff estimation
    let mut raw_results = Vec::with_capacity(m_cutoffs);
    let mut inv_vars = Vec::with_capacity(m_cutoffs);
    let mut eff_ns = Vec::with_capacity(m_cutoffs);

    let mut groups = vec![Vec::new(); m_cutoffs];
    for (i, &group) in assigned.iter().enumerate() {
        groups[group].push(i);
    }
    for (m, indices) in groups.iter().enumerate() {
        let mut xm = Vec::new();
        let mut ym = Vec::new();
        let mut tm = Vec::new();
        let mut cm = Vec::new();
        for &i in indices {
            xm.push(x[i]);
            ym.push(y[i]);
            if let Some(tf) = t_fuzzy {
                tm.push(tf[i]);
            }
            if let Some(cl) = cluster {
                cm.push(cl[i]);
            }
        }
        let h_m = cfg.h_list.as_ref().map(|v| v[m]);
        let b_m = cfg.b_list.as_ref().map(|v| v[m]);
        let rd_m = estimate_local_poly_rd(
            &xm,
            &ym,
            t_fuzzy.map(|_| tm.as_slice()),
            cfg.cutoffs[m],
            cfg.p,
            h_m,
            b_m,
            cfg.kernel,
            cluster.map(|_| cm.as_slice()),
            cfg.alpha,
        )?;
        let iv = 1.0 / rd_m.se_rbc.max(1e-12).powi(2);
        let en = (rd_m.n_eff_left + rd_m.n_eff_right) as f64;
        inv_vars.push(iv);
        eff_ns.push(en);
        raw_results.push(rd_m);
    }

    let sum_iv: f64 = inv_vars.iter().sum();
    let sum_en: f64 = eff_ns.iter().sum();
    let mut by_cutoff = Vec::with_capacity(m_cutoffs);
    let mut tau_ivw = 0.0;
    let mut tau_sw = 0.0;
    let mut var_sw = 0.0;

    for m in 0..m_cutoffs {
        let ivw = inv_vars[m] / sum_iv;
        let sw = eff_ns[m] / sum_en;
        tau_ivw += ivw * raw_results[m].tau_rbc;
        tau_sw += sw * raw_results[m].tau_rbc;
        var_sw += sw * sw * raw_results[m].se_rbc.powi(2);
        by_cutoff.push(CutoffEstimate {
            cutoff_index: m,
            cutoff: cfg.cutoffs[m],
            rd: raw_results[m].clone(),
            ivw_weight: ivw,
            sample_weight: sw,
        });
    }
    let se_ivw = (1.0 / sum_iv).sqrt();
    let se_sw = var_sw.sqrt();

    let (het_q, het_df, het_p, i_sq) = if m_cutoffs > 1 {
        let q: f64 = by_cutoff
            .iter()
            .zip(inv_vars.iter())
            .map(|(ce, &iv)| iv * (ce.rd.tau_rbc - tau_ivw).powi(2))
            .sum();
        let df = m_cutoffs - 1;
        let pv = chi2_sf(q, df as f64);
        let i2 = if q > df as f64 {
            ((q - df as f64) / q).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (q, df, pv, i2)
    } else {
        (0.0, 0, 1.0, 0.0)
    };

    Ok(RdMcResult {
        by_cutoff,
        pooled_centered,
        tau_ivw,
        se_ivw,
        tau_sample_weighted: tau_sw,
        se_sample_weighted: se_sw,
        heterogeneity_q: het_q,
        heterogeneity_df: het_df,
        heterogeneity_p_value: het_p,
        i_squared: i_sq,
    })
}

/// Distance metric for 2D geographic / multi-score boundary RD (`rdms`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    /// Planar Euclidean 2D perpendicular projection distance.
    Euclidean,
    /// Spherical geodesic perpendicular distance in meters (inputs are `(lat_deg, lon_deg)`).
    Geodesic,
}

impl DistanceMetric {
    /// Parses `euclidean` or `geodesic`.
    pub fn parse(s: &str) -> Result<Self, RddiagError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "euclidean" | "planar" | "l2" => Ok(Self::Euclidean),
            "geodesic" | "haversine" | "geo" => Ok(Self::Geodesic),
            other => Err(RddiagError::InvalidInput(format!(
                "unknown metric '{other}', expected euclidean or geodesic"
            ))),
        }
    }

    /// String representation.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Euclidean => "euclidean",
            Self::Geodesic => "geodesic",
        }
    }
}

/// Haversine geodesic distance in meters between `(lat1, lon1)` and `(lat2, lon2)` in degrees.
#[must_use]
pub fn haversine_meters(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    const EARTH_RADIUS_M: f64 = 6_371_008.8;
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = (0.5 * dp).sin().powi(2) + p1.cos() * p2.cos() * (0.5 * dl).sin().powi(2);
    let c = 2.0 * a.sqrt().min(1.0).asin();
    EARTH_RADIUS_M * c
}

/// Boundary segment `(a, b)` for spatial indexing.
#[derive(Debug, Clone, Copy)]
struct Segment2D {
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    seg_id: usize,
}

/// Uniform 2D grid spatial index over boundary segments for fast exact nearest-segment queries.
#[derive(Debug, Clone)]
pub struct BoundarySpatialIndex {
    segments: Vec<Segment2D>,
    min_x: f64,
    min_y: f64,
    cell_w: f64,
    cell_h: f64,
    nx: usize,
    ny: usize,
    cells: HashMap<(usize, usize), Vec<usize>>,
    metric: DistanceMetric,
}

impl BoundarySpatialIndex {
    /// Builds a uniform grid spatial index over a boundary polyline (vertices `>= 2`).
    pub fn from_polyline(
        boundary: &[(f64, f64)],
        metric: DistanceMetric,
    ) -> Result<Self, RddiagError> {
        if boundary.len() < 2 {
            return Err(RddiagError::InvalidInput(
                "boundary polyline requires at least 2 vertices".into(),
            ));
        }
        let m = boundary.len() - 1;
        let mut segments = Vec::with_capacity(m);
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        for (seg_id, w) in boundary.windows(2).enumerate() {
            let (ax, ay) = w[0];
            let (bx, by) = w[1];
            if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
                return Err(RddiagError::InvalidInput(
                    "boundary vertex contains non-finite coordinate".into(),
                ));
            }
            if metric == DistanceMetric::Geodesic
                && (ax.abs() > 90.0
                    || bx.abs() > 90.0
                    || (ax + bx).abs() < 1e-12
                        && ((ay - by).rem_euclid(360.0) - 180.0).abs() < 1e-12)
            {
                return Err(RddiagError::InvalidInput(
                    "invalid latitude or antipodal arc".into(),
                ));
            }
            let smin_x = ax.min(bx);
            let smax_x = ax.max(bx);
            let smin_y = ay.min(by);
            let smax_y = ay.max(by);
            min_x = min_x.min(smin_x);
            max_x = max_x.max(smax_x);
            min_y = min_y.min(smin_y);
            max_y = max_y.max(smax_y);
            segments.push(Segment2D {
                ax,
                ay,
                bx,
                by,
                min_x: smin_x,
                max_x: smax_x,
                min_y: smin_y,
                max_y: smax_y,
                seg_id,
            });
        }

        let grid_n = ((m as f64).sqrt().ceil() as usize).clamp(4, 64);
        let span_x = (max_x - min_x).max(1e-9);
        let span_y = (max_y - min_y).max(1e-9);
        let cell_w = span_x / (grid_n as f64);
        let cell_h = span_y / (grid_n as f64);

        let mut cells: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for (idx, s) in segments.iter().enumerate() {
            let gx0 = (((s.min_x - min_x) / cell_w).floor() as isize)
                .clamp(0, (grid_n - 1) as isize) as usize;
            let gx1 = (((s.max_x - min_x) / cell_w).floor() as isize)
                .clamp(0, (grid_n - 1) as isize) as usize;
            let gy0 = (((s.min_y - min_y) / cell_h).floor() as isize)
                .clamp(0, (grid_n - 1) as isize) as usize;
            let gy1 = (((s.max_y - min_y) / cell_h).floor() as isize)
                .clamp(0, (grid_n - 1) as isize) as usize;
            for gx in gx0..=gx1 {
                for gy in gy0..=gy1 {
                    cells.entry((gx, gy)).or_default().push(idx);
                }
            }
        }

        Ok(Self {
            segments,
            min_x,
            min_y,
            cell_w,
            cell_h,
            nx: grid_n,
            ny: grid_n,
            cells,
            metric,
        })
    }

    fn point_dist(&self, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
        match self.metric {
            DistanceMetric::Euclidean => ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt(),
            DistanceMetric::Geodesic => haversine_meters(x1, y1, x2, y2),
        }
    }

    /// Projects `(px, py)` perpendicularly onto segment `s`, returning `(dist, proj_x, proj_y)`.
    fn project_onto_segment(&self, px: f64, py: f64, s: &Segment2D) -> (f64, f64, f64) {
        match self.metric {
            DistanceMetric::Euclidean => {
                let vx = s.bx - s.ax;
                let vy = s.by - s.ay;
                let len2 = vx * vx + vy * vy;
                let t = if len2 > 1e-24 {
                    (((px - s.ax) * vx + (py - s.ay) * vy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let qx = s.ax + t * vx;
                let qy = s.ay + t * vy;
                let d = ((px - qx).powi(2) + (py - qy).powi(2)).sqrt();
                (d, qx, qy)
            }
            DistanceMetric::Geodesic => {
                let (qx, qy) = arc_projection((px, py), (s.ax, s.ay), (s.bx, s.by));
                (haversine_meters(px, py, qx, qy), qx, qy)
            }
        }
    }

    /// Lower-bound distance from point `(px, py)` to segment bounding box `[s.min_x..s.max_x, s.min_y..s.max_y]`.
    fn box_lower_bound(&self, px: f64, py: f64, s: &Segment2D) -> f64 {
        let cx = px.clamp(s.min_x, s.max_x);
        let cy = py.clamp(s.min_y, s.max_y);
        self.point_dist(px, py, cx, cy)
    }

    /// Exact nearest segment lookup returning `(distance, proj_x, proj_y, seg_id)`.
    #[must_use]
    pub fn nearest_projection(&self, px: f64, py: f64) -> (f64, f64, f64, usize) {
        // Latitude/longitude boxes do not bound great-circle arcs, especially
        // across the antimeridian. Search arcs without planar pruning.
        if self.metric == DistanceMetric::Geodesic {
            let mut best = (f64::INFINITY, 0.0, 0.0, 0);
            for seg in &self.segments {
                let (d, x, y) = self.project_onto_segment(px, py, seg);
                if d < best.0 {
                    best = (d, x, y, seg.seg_id);
                }
            }
            return best;
        }
        let gx = (((px - self.min_x) / self.cell_w).floor() as isize)
            .clamp(0, (self.nx - 1) as isize) as usize;
        let gy = (((py - self.min_y) / self.cell_h).floor() as isize)
            .clamp(0, (self.ny - 1) as isize) as usize;

        let mut best_dist = f64::INFINITY;
        let mut best_qx = self.segments[0].ax;
        let mut best_qy = self.segments[0].ay;
        let mut best_seg = 0usize;
        let mut seen = vec![false; self.segments.len()];

        // Expanding square ring around (gx, gy)
        let max_r = self.nx.max(self.ny) as isize;
        for r in 0..=max_r {
            // Check cell-ring lower bound distance before visiting outer rings
            if r > 1 && best_dist.is_finite() {
                let ring_min_x =
                    (self.min_x + ((gx as isize - r + 1).max(0) as f64) * self.cell_w).min(px);
                let ring_max_x = (self.min_x + ((gx as isize + r) as f64) * self.cell_w).max(px);
                let dx_box = (px - ring_min_x).min(ring_max_x - px).max(0.0);
                let ring_min_y =
                    (self.min_y + ((gy as isize - r + 1).max(0) as f64) * self.cell_h).min(py);
                let ring_max_y = (self.min_y + ((gy as isize + r) as f64) * self.cell_h).max(py);
                let dy_box = (py - ring_min_y).min(ring_max_y - py).max(0.0);
                let min_cell_d = match self.metric {
                    DistanceMetric::Euclidean => dx_box.min(dy_box),
                    DistanceMetric::Geodesic => haversine_meters(px, py, px + dx_box, py)
                        .min(haversine_meters(px, py, px, py + dy_box)),
                };
                if min_cell_d > best_dist {
                    break;
                }
            }

            let x_lo = (gx as isize - r).max(0) as usize;
            let x_hi = (gx as isize + r).min((self.nx - 1) as isize) as usize;
            let y_lo = (gy as isize - r).max(0) as usize;
            let y_hi = (gy as isize + r).min((self.ny - 1) as isize) as usize;

            for cx in x_lo..=x_hi {
                for cy in y_lo..=y_hi {
                    if r > 0 && cx != x_lo && cx != x_hi && cy != y_lo && cy != y_hi {
                        continue;
                    }
                    if let Some(bucket) = self.cells.get(&(cx, cy)) {
                        for &seg_idx in bucket {
                            if seen[seg_idx] {
                                continue;
                            }
                            seen[seg_idx] = true;
                            let seg = &self.segments[seg_idx];
                            if self.box_lower_bound(px, py, seg) > best_dist {
                                continue;
                            }
                            let (d, qx, qy) = self.project_onto_segment(px, py, seg);
                            if d < best_dist {
                                best_dist = d;
                                best_qx = qx;
                                best_qy = qy;
                                best_seg = seg.seg_id;
                            }
                        }
                    }
                }
            }
        }
        (best_dist, best_qx, best_qy, best_seg)
    }
}

/// Configuration for 2D geographic / multi-score boundary RD (`rdms`).
#[derive(Debug, Clone)]
pub struct RdMsConfig {
    /// Ordered boundary polyline vertices `[(s1_0, s2_0), ..., (s1_B, s2_B)]`.
    /// For `DistanceMetric::Geodesic`, coordinates are `(latitude_deg, longitude_deg)`.
    pub boundary: Vec<(f64, f64)>,
    /// Distance metric (`Euclidean` or `Geodesic`).
    pub metric: DistanceMetric,
    /// Optional boundary evaluation points `[(s1_k, s2_k)]`; defaults to segment midpoints if empty.
    pub eval_points: Vec<(f64, f64)>,
    /// Polynomial order `p` (default `1`).
    pub p: usize,
    /// Kernel function (default `Triangular`).
    pub kernel: Kernel,
    /// Optional global point bandwidth `h`.
    pub h: Option<f64>,
    /// Optional global bias bandwidth `b`.
    pub b: Option<f64>,
    /// Significance level `alpha` (default `0.05`).
    pub alpha: f64,
}

/// Per-boundary evaluation point / segment RD estimate.
#[derive(Debug, Clone)]
pub struct BoundaryPointEstimate {
    /// Evaluation point index.
    pub point_index: usize,
    /// Boundary point coordinate `s1`.
    pub s1: f64,
    /// Boundary point coordinate `s2`.
    pub s2: f64,
    /// Local-polynomial RD result centered at this boundary point.
    pub rd: LocalPolyRdResult,
}

/// Result of 2D boundary RD (`rdms`).
#[derive(Debug, Clone)]
pub struct RdMsResult {
    /// Signed perpendicular running variable `d_i` (`>= 0` if treated, `< 0` if control).
    pub signed_distances: Vec<f64>,
    /// Perpendicular projection coordinates `(proj_s1, proj_s2)` on the boundary.
    pub projections: Vec<(f64, f64)>,
    /// Nearest boundary segment index for each observation.
    pub nearest_segment: Vec<usize>,
    /// Pooled boundary RD estimate across all observations using signed perpendicular distance.
    pub pooled_boundary: LocalPolyRdResult,
    /// Estimates at each boundary evaluation point / segment.
    pub by_point: Vec<BoundaryPointEstimate>,
    /// Evaluation indices and reasons for failed point fits.
    pub excluded_points: Vec<(usize, String)>,
    /// Heterogeneity Wald Q across boundary evaluation points.
    pub heterogeneity_q: f64,
    /// Degrees of freedom.
    pub heterogeneity_df: usize,
    /// Heterogeneity p-value.
    pub heterogeneity_p_value: f64,
}

/// Runs 2D geographic / multi-score boundary RD (`rdms`) using a spatial grid index.
pub fn rdms(
    s1: &[f64],
    s2: &[f64],
    y: &[f64],
    treated: &[bool],
    t_fuzzy: Option<&[f64]>,
    cluster: Option<&[i64]>,
    cfg: &RdMsConfig,
) -> Result<RdMsResult, RddiagError> {
    validate_finite("s1", s1)?;
    validate_finite("s2", s2)?;
    validate_finite("y", y)?;
    let n = s1.len();
    if s2.len() != n || y.len() != n || treated.len() != n {
        return Err(RddiagError::InvalidInput(
            "s1, s2, y, and treated must have identical lengths".into(),
        ));
    }

    if cfg.metric == DistanceMetric::Geodesic && s1.iter().any(|v| v.abs() > 90.0)
        || cfg.eval_points.iter().any(|&(a, b)| {
            !a.is_finite()
                || !b.is_finite()
                || (cfg.metric == DistanceMetric::Geodesic && a.abs() > 90.0)
        })
    {
        return Err(RddiagError::InvalidInput(
            "invalid geographic or evaluation coordinates".into(),
        ));
    }
    let index = BoundarySpatialIndex::from_polyline(&cfg.boundary, cfg.metric)?;
    let mut signed_distances = Vec::with_capacity(n);
    let mut projections = Vec::with_capacity(n);
    let mut nearest_segment = Vec::with_capacity(n);

    for i in 0..n {
        let (dist, qx, qy, seg) = index.nearest_projection(s1[i], s2[i]);
        if !treated[i] && dist == 0.0 {
            return Err(RddiagError::InvalidInput(
                "control exactly on boundary conflicts with right-inclusive cutoff".into(),
            ));
        }
        let signed = if treated[i] { dist } else { -dist };
        signed_distances.push(signed);
        projections.push((qx, qy));
        nearest_segment.push(seg);
    }

    let pooled_boundary = estimate_local_poly_rd(
        &signed_distances,
        y,
        t_fuzzy,
        0.0,
        cfg.p,
        cfg.h,
        cfg.b,
        cfg.kernel,
        cluster,
        cfg.alpha,
    )?;

    // Determine boundary evaluation points (supplied or segment midpoints)
    let eval_pts: Vec<(f64, f64)> = if !cfg.eval_points.is_empty() {
        cfg.eval_points.clone()
    } else {
        cfg.boundary
            .windows(2)
            .map(|w| {
                if cfg.metric == DistanceMetric::Geodesic {
                    let a = unit(w[0]);
                    let b = unit(w[1]);
                    angles([a[0] + b[0], a[1] + b[1], a[2] + b[2]])
                } else {
                    (0.5 * (w[0].0 + w[1].0), 0.5 * (w[0].1 + w[1].1))
                }
            })
            .collect()
    };

    let mut by_point = Vec::new();
    let mut excluded_points = Vec::new();
    for (pt_idx, &(bx, by)) in eval_pts.iter().enumerate() {
        // Keele & Titiunik (2015) local-to-boundary-point running variable:
        // signed 2D distance to evaluation point `(bx, by)`: `sign(treated_i) * dist(S_i, b_k)`
        let mut d_k = Vec::with_capacity(n);
        for i in 0..n {
            let dk = index.point_dist(s1[i], s2[i], bx, by);
            d_k.push(if treated[i] { dk } else { -dk });
        }
        match estimate_local_poly_rd(
            &d_k, y, t_fuzzy, 0.0, cfg.p, cfg.h, cfg.b, cfg.kernel, cluster, cfg.alpha,
        ) {
            Ok(rd_k) => by_point.push(BoundaryPointEstimate {
                point_index: pt_idx,
                s1: bx,
                s2: by,
                rd: rd_k,
            }),
            Err(e) => excluded_points.push((pt_idx, e.to_string())),
        }
    }

    let (het_q, het_df, het_p) = if by_point.len() > 1 {
        let ivs: Vec<f64> = by_point
            .iter()
            .map(|bp| 1.0 / bp.rd.se_rbc.max(1e-12).powi(2))
            .collect();
        let sum_iv: f64 = ivs.iter().sum();
        let tau_ivw: f64 = by_point
            .iter()
            .zip(ivs.iter())
            .map(|(bp, &iv)| (iv / sum_iv) * bp.rd.tau_rbc)
            .sum();
        let q: f64 = by_point
            .iter()
            .zip(ivs.iter())
            .map(|(bp, &iv)| iv * (bp.rd.tau_rbc - tau_ivw).powi(2))
            .sum();
        let df = by_point.len() - 1;
        let pv = chi2_sf(q, df as f64);
        (q, df, pv)
    } else {
        (0.0, 0, 1.0)
    };

    Ok(RdMsResult {
        signed_distances,
        projections,
        nearest_segment,
        pooled_boundary,
        by_point,
        excluded_points,
        heterogeneity_q: het_q,
        heterogeneity_df: het_df,
        heterogeneity_p_value: het_p,
    })
}

fn unit((lat, lon): (f64, f64)) -> [f64; 3] {
    let (s, c) = lat.to_radians().sin_cos();
    let (y, x) = lon.to_radians().sin_cos();
    [c * x, c * y, s]
}

fn angles([x, y, z]: [f64; 3]) -> (f64, f64) {
    (z.atan2(x.hypot(y)).to_degrees(), y.atan2(x).to_degrees())
}

fn arc_projection(p: (f64, f64), start: (f64, f64), end: (f64, f64)) -> (f64, f64) {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let (a, b, v) = (unit(start), unit(end), unit(p));
    let normal = cross(a, b);
    let q = cross(normal, cross(v, normal));
    if dot(q, q) > 0.0 && dot(cross(a, q), normal) >= 0.0 && dot(cross(q, b), normal) >= 0.0 {
        angles(q)
    } else if dot(a, v) >= dot(b, v) {
        start
    } else {
        end
    }
}
