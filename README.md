# rddiag-rs

Complete Regression Discontinuity (RD) diagnostics, power & sample-size planning, local-randomization inference, and multi-cutoff / 2D boundary RD suite in pure `std` Rust (`#![forbid(unsafe_code)]`, zero external crate dependencies).

Designed as a high-speed, zero-dependency replacement for the Stata `rdpackages` ecosystem (`rddensity`, `rdpower`, `rdlocrand`, `rdmulti`).

## Capabilities

1. **Density Manipulation Diagnostics (`rddensity` + `mccrary`):**
   - **Cattaneo, Jansson & Ma (2020, *JASA*):** Boundary-adaptive local-polynomial empirical-CDF density estimators (`Unrestricted` and continuity-constrained `Restricted`), `Triangular` / `Epanechnikov` / `Uniform` kernels, exact $O(n)$ leave-one-out jackknife and analytical plug-in SEs, two-stage regularized MSE-optimal bandwidth selectors (`Each`, `Comb`, `Sum`, `Diff`), mass-point / tie aggregation, and exact two-sided binomial local-randomization window checks.
   - **McCrary (2008, *J. Econometrics*):** Binned local-linear boundary density discontinuity estimator with automatic Step 1/Step 2 binwidth and smoothing bandwidth selection, log discontinuity $\hat{\theta}$, and exact asymptotic SE.
2. **Power & Sample Size Planning (`rdpower` + `rdsampsi`):**
   - **Cattaneo, Titiunik & Vazquez-Bare (2019):** Exact asymptotic power calculation for sharp and fuzzy local-polynomial RD designs with robust bias-corrected (CCT 2014) and clustered standard errors, Minimum Detectable Effect (MDE) solver, Gelman-Carlin Type-S / Type-M diagnostics, and effect-size power curves.
   - **`rdsampsi`:** Minimum sample-size solver under both `FixedBandwidth` ($N^{-1/2}$) and `MseOptimal` ($N^{-(p+1)/(2p+3)}$) scaling regimes with cluster design-effect (`icc`, `cluster_size`) inflation.
3. **Local Randomization Inference (`rdlocrand`: `rdrandinf`, `rdwinselect`, `rdsensitivity`):**
   - **`rdrandinf`:** Exact combinatorial enumeration (for small windows) and seeded `Xoshiro256++` Monte Carlo Fisher permutation tests (`DiffMeans`, `Wilcoxon`, `KolmogorovSmirnov`, `LocalLinearCovariateAdj`), fuzzy/IV Wald randomization inference, and inverted Hodges-Lehmann confidence intervals.
   - **`rdwinselect`:** Automated nested covariate-balance window selection with per-covariate Fisher/asymptotic balance p-values and joint **Hotelling $T^2$** F-tests.
   - **`rdsensitivity`:** Exact Rosenbaum (2002, Theorem 4.2) sensitivity bounds across $\Gamma \ge 1$ using Fisher's noncentral hypergeometric moments.
4. **Multi-Cutoff & 2D Geographic Boundary RD (`rdmulti`: `rdmc`, `rdms`):**
   - **`rdmc`:** Cutoff-specific sharp/fuzzy local-polynomial RD estimates, pooled centered & inverse-variance / sample-weighted averages, and cutoff heterogeneity Wald $Q$ / $I^2$ tests.
   - **`rdms`:** 2D multi-score & geographic boundary RD with uniform-grid spatial index (`BoundarySpatialIndex`), exact Euclidean and WGS84/Haversine geodesic perpendicular segment projection, pooled boundary RD, and boundary-point local-polynomial heterogeneity diagnostics.

## Workspace Layout

- `crates/rddiag-core`: Pure `std` library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
- `crates/rddiag-cli`: Zero-dependency `rddiag` CLI (`rddensity`, `mccrary`, `rdpower`, `rdsampsi`, `rdrandinf`, `rdwinselect`, `rdsensitivity`, `rdmc`, `rdms`, `suite`)
- `benchmarks/`: Seeded data generator (`generate_data.py`), NumPy/SciPy parity & timing runner (`run_benchmarks.py` with `--check` and `--out`), and canonical receipt (`results.json`)
- `scripts/verify.sh`: Idempotent 5-gate local CI verification script

## CLI Usage

```bash
cargo build --release -p rddiag-cli
./target/release/rddiag rddensity --input request.json --pretty
./target/release/rddiag rdpower --input power_request.json
./target/release/rddiag rdrandinf --input randinf_request.json
./target/release/rddiag rdms --input boundary_request.json
./target/release/rddiag suite --input full_suite.json
```

## Measured Parity & Scale Benchmark

Evaluated end-to-end across the full multi-module RD diagnostics `suite` (`N = 20,000` observations covering `rddensity`, `mccrary`, `rdpower`, `rdsampsi`, `rdrandinf`, `rdwinselect`, `rdsensitivity`, `rdmc`, and `rdms`; single-threaded `1 thread` execution on Rust):

| Engine | Threads | Median Time (ms) | Peak RSS (MiB) | Speedup vs Python | Max Abs Diff |
|---|---:|---:|---:|---:|---:|
| `rddiag` (`rust_m5`, release) | 1 thread | 53.871 | 19.219 | 9.55x | 7.763e-13 |
| Python (`numpy`/`scipy`) | 1 thread | 514.430 | 127.438 | 1.00x | reference |

## Local Verification

```bash
./scripts/verify.sh
```
