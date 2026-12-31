# rddiag-rs

Regression discontinuity diagnostics in Rust. The library and CLI use the standard library only. The CLI accepts JSON requests and numeric columns from CSV.

## U.S. Senate elections

At a zero election margin, the estimated jump in subsequent vote share is **7.49 percentage points**. This is a conventional local-linear estimate with triangular weights, separate slopes and HC0 uncertainty. The result uses 607 observations with positive weight. The [Senate extract](data/MANIFEST.md) covers 1914–2010. All 1,390 margins enter the density analysis. Vote analyses exclude 93 missing outcomes before applying windows.

| Senate diagnostic | Left / right | Estimate | SE | Two-sided p |
|---|---:|---:|---:|---:|
| Vote jump, percentage points | 319 / 288 | 7.487286 | 1.560245 | 1.59629e-06 |
| Cubic density difference per margin point | 331 / 308 | -0.001640 | 0.005159 | 0.750561 |
| McCrary log density ratio | 100 / 101 bins overall | -0.062113 | 0.155266 | 0.689128 |
| Fisher mean difference, percentage points | 3 / 6 | 13.969418 | n/a | 0.0357143 |

The first three rows use a 15-point half-window. The density test compares cubic empirical-CDF slopes using a fixed-bandwidth delete-one jackknife. The CLI also reports quadratic estimates for each side. McCrary uses one-point bins with the cutoff on a bin edge. Neither sorting test rejects at 5%. They cannot establish random assignment.

The last row uses an illustrative ±0.25-point window. With three controls and six treated elections, just three of 84 possible assignments have an absolute mean difference at least as large as observed. This inference assumes complete random assignment within the window. The window is a user choice, independent of the balance selector.

For a hypothetical five-point effect, the bias-corrected fit at equal 15-point estimation and bias bandwidths gives 60.54% Gaussian power at the 5% level. Under fixed-bandwidth scaling, the smallest effective sample reaching 80% power is 961. This calculation holds the reference variance structure fixed.

## Run locally

```sh
cargo build --release
rd=./target/release/rddiag
"$rd" linear -i data/senate.csv --options '{"x":"margin","y":"vote","h":15}'
"$rd" linear -i data/senate.csv --options '{"x":"margin","y":"vote","h":15,"cluster":"year","vce":"crv2"}'
"$rd" rddensity -i data/senate.csv --options '{"x":"margin","h_left":15,"h_right":15,"vce":"loo"}'
"$rd" mccrary -i data/senate.csv --options '{"x":"margin","binwidth":1,"bandwidth":15}'
"$rd" rdrandinf -i data/senate.csv --options '{"x":"margin","y":"vote","w_left":-0.25,"w_right":0.25,"compute_ci":false}'
"$rd" rdwinselect -i data/senate.csv --options '{"x":"margin","covs":["dpresdem","dmidterm"],"windows":[1,2,3,4],"reps":0}'
"$rd" sensitivity-grid -i data/senate.csv --options '{"x":"margin","y":"vote","windows":[0.25],"tau_grid":[0,5]}'
"$rd" rdpower -i data/senate.csv --options '{"x":"margin","y":"vote","h":15,"b":15,"tau":5}'
"$rd" rdsampsi -i data/senate.csv --options '{"x":"margin","y":"vote","h":15,"b":15,"tau":5}'
printf '%s\n' '{"tau":5,"se_rbc":1.5602454907384273,"target_power":0.8}' | "$rd" rdpower -i - --pretty
```

With `--options`, name the CSV columns and supply scalar parameters in the same object. CSV supports header rows, quoted commas and escaped quotes within a single line. Without that flag, supply JSON arrays for the observation fields. Use JSON `null` for missing numbers. Empty strings, `NA`, `N/A`, `NaN`, `null` and `.` are missing markers. The reader drops the entire observation across requested columns and reports a nonzero `dropped` count. Invalid numeric cells, fractional identifiers and unequal column lengths fail. Use `suite` with a JSON object keyed by the original nine commands.

## Methods and scope

| Command | Method and interpretation |
|---|---|
| `linear` | Sharp triangular local-linear RD, right side includes zero. Set `h` and optionally `cutoff`. HC0–HC3, CRV1–CRV3, Bartlett HAC with `lags`, or fixed-design Rademacher wild bootstrap with `reps` and `seed`. Use lowercase names such as `hc3` and `bootstrap`. |
| `rddensity`, `mccrary` | Cattaneo–Jansson–Ma style boundary CDF fits, restricted or unrestricted, with tie aggregation and binomial checks. Choose `jackknife` for the default linearization, `loo` for delete-one refits or `plugin` for analytical uncertainty. McCrary estimates a binned log density ratio. |
| `rdpower`, `rdsampsi` | Two-sided Gaussian power, minimum detectable effect and integer sample-size search. Supply reference uncertainty or raw data. Sharp and fuzzy polynomial fits use conventional and bias-corrected scores, with optional cluster IDs. Required counts refer to effective observations under the selected scaling and design effect. |
| `rdrandinf`, `rdwinselect` | Enumerate assignments up to `exact_threshold`, otherwise use seeded permutations with the observed assignment included in the p-value. Nested windows stop at the first balance failure. A failed first window returns an error. Balance uses minimum marginal p-values, with Hotelling's test reported separately. |
| `sensitivity-grid`, `rdsensitivity` | The grid varies the symmetric half-window and sharp null effect. The older command computes normal-approximation sensitivity bounds over hidden-bias odds ratios. |
| `rdmc`, `rdms` | Supply `cutoffs` and optional zero-based `cutoff_id` for multiple cutoffs. Omission assigns the nearest cutoff. For boundaries, supply `s1`, `s2`, `y`, binary `treated` and an ordered `boundary` polyline. Geodesic coordinates are latitude then longitude in degrees, with spherical distances in meters. Failed point fits appear in `excluded_points`. |

The extended covariance menu applies to `linear`. HC1 uses the joint four-parameter degrees of freedom. CRV2 and CRV3 adjust weighted residuals by the inverse square root or inverse of the cluster residual-maker block. CRV3 centers on the full fit with multiplier (G−1)/G. HAC uses complete-case input order, retaining zero scores outside the bandwidth. Choose a defensible ordering before using it.

Automatic bandwidths are implementation-specific plug-in rules. Fixed bandwidths make comparisons reproducible. The general polynomial estimator uses separate degree-specific residuals and HC1 scaling. A fuzzy ratio with a near-zero first stage can be unreliable. Inverted randomization intervals use numerical bracketing. Overlapping geographic windows and shared clusters across cutoffs can invalidate independence-based heterogeneity p-values. The implementation does not cover every option or default in [rdpackages](https://github.com/rdpackages).

## Same-host benchmark

The [timing receipt](benchmarks/results.json) contains seven raw runs per engine, compiler flags, versions, hashes and absolute differences from Rust. The [49-industry workload](data/MANIFEST.md) contains 330,603 adjacent trading-day return pairs. A triangular local-linear regression of today's return on yesterday's return uses cutoff zero and half-width 0.05005. There are 325,023 positive weights. The Rust jump is −0.0001895704 with HC0 SE 0.0000779873 in decimal return units. This is a throughput workload with dependent observations, unsuitable for causal interpretation.

| Engine | Compute ms | Wall ms | Compute / Rust | Absolute jump error | Absolute SE error |
|---|---:|---:|---:|---:|---:|
| Rust | 0.631167 | 14.539 | 1.00× | 0.000e+00 | 0.000e+00 |
| Clang | 0.773000 | 24.442 | 1.22× | 2.711e-19 | 1.355e-20 |
| NumPy | 7.104833 | 77.174 | 11.26× | 1.238e-16 | 1.328e-18 |
| R | 30.000000 | 201.543 | 47.53× | 2.120e-16 | 1.342e-16 |
| Stata regress | 94.000000 | 881.712 | 148.93× | 2.302e-16 | 5.752e-17 |
| Stata rdrobust | 471.000000 | 1264.826 | 746.24× | 2.076e-17 | 1.103e-17 |

Times are medians. Compute ratios divide each median by the Rust median. R and Stata timers have coarser resolution than the native timers. Errors are maximum absolute differences over all runs. Each fresh process reads the same two-column CSV. Compute starts after loading. Wall time includes launch, imports, parsing, computation and exit. Pair construction and compilation precede the trials. Engine order rotates between rounds.

The Apple M4 host ran Rust 1.101.0 and Apple Clang 21.0.0 with native CPU targeting and four workers each, including thread creation in the kernel. NumPy 2.6.0 under Python 3.12.13 uses vectorized weighted cross-products. R 4.6.2 uses `lm.wfit`. BLAS thread limits were set to one. StataNow 19.5 SE uses `timer on 1`. Its weighted `regress` standard error is converted from HC1 to HC0. The additional `rdrobust` row times the whole command including bias correction, comparing only the conventional jump and HC0 SE. These ratios describe this estimator and machine. They do not measure the full diagnostics suite.

## Verify and reproduce

```sh
./scripts/verify.sh
```

The local gate runs formatting, Clippy, release tests, benchmark linting, numerical checks and receipt validation. It rebuilds the panel, reruns the Rust kernel, checks the empirical estimates against NumPy/SciPy and compares both tables with the receipt. The seeded nine-command fixture remains a numerical regression check. Verification needs Rust, Clang, Python and uv. Set `RDDIAG_PYTHON` to use a Python environment containing NumPy and SciPy.

To replace the timing receipt on macOS, install R and Stata SE, set `STATA` and `RSCRIPT` if needed, and run the following commands. The pinned Stata files stay in `target/`. Recompute the README tables with `tables` in `benchmarks/run_benchmarks.py` after measuring.

```sh
mkdir -p target/ado
rev=b879aeb60c66c09ef93780888f576e743936c135
for file in rdrobust.ado rdbwselect.ado lrdrobust.mlib; do
  curl -fsSL "https://raw.githubusercontent.com/rdpackages/rdrobust/$rev/stata/$file" -o "target/ado/$file"
done
uv run --with numpy,scipy benchmarks/measure.py
```
