#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Pure `std` Rust library implementing selected `rdpackages` Regression Discontinuity
//! diagnostics:
//!
//! - [`rddensity`]: Cattaneo, Jansson & Ma (2020) boundary-adaptive local-polynomial density
//!   manipulation test + binomial local randomization check + McCrary (2008) binned local-linear test.
//! - [`rdpower`]: Cattaneo, Titiunik & Vazquez-Bare (2019) asymptotic power (`rdpower`) and
//!   minimum sample-size solver (`rdsampsi`) for sharp and fuzzy RD designs.
//! - [`rdlocrand`]: Exact Fisher permutation randomization inference (`rdrandinf`), automated
//!   nested covariate-balance window selection (`rdwinselect` with Hotelling `T^2`), and
//!   approximate Rosenbaum sensitivity bounds (`rdsensitivity`).
//! - [`rdmulti`]: Multi-cutoff RD (`rdmc`) with pooled & heterogeneity tests, and 2D
//!   geographic/multi-score boundary RD (`rdms`) with Euclidean/geodesic spatial indexing.

pub mod error;
pub mod input;
pub mod json;
pub mod linalg;
pub mod linear;
pub mod rddensity;
pub mod rdlocrand;
pub mod rdmulti;
pub mod rdpower;
pub mod stats;

pub use error::RddiagError;
pub use json::JsonValue;
pub use linalg::{estimate_local_poly_rd, Kernel, LocalPolyRdResult};
pub use rddensity::{
    mccrary_test, rddensity, BwSelect, FitSelect, McCraryConfig, McCraryResult, RdDensityConfig,
    RdDensityResult, VceMethod,
};
pub use rdlocrand::{
    rdrandinf, rdsensitivity, rdwinselect, RandStat, RdRandInfConfig, RdRandInfResult,
    RdSensitivityConfig, RdSensitivityResult, RdWinSelectConfig, RdWinSelectResult,
};
pub use rdmulti::{
    haversine_meters, rdmc, rdms, BoundarySpatialIndex, DistanceMetric, RdMcConfig, RdMcResult,
    RdMsConfig, RdMsResult,
};
pub use rdpower::{
    rdpower, rdsampsi, BwScaling, RdPowerConfig, RdPowerResult, RdSampsiConfig, RdSampsiResult,
};
