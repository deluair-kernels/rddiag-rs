# Codebase ledger

## 2026-12-30 · Verified locally

The workspace contains a dependency-free Rust core, the `rddiag` CLI and a release benchmark example. `scripts/verify.sh` is the local entry point. Data sources and hashes are in [the manifest](../data/MANIFEST.md). The [receipt](../benchmarks/results.json) records times in milliseconds, individual trials, the source revision of Stata rdrobust and the empirical estimates.

| Area | Finding at 4c502d6 | Change and verification |
|---|---|---|
| Ingestion | JSON arrays only, rounded cluster IDs | Joint complete-case filtering for JSON and header CSV. Senate vote fits drop 93 records while density uses all margins. Identifiers must be exactly representable integers. |
| Local polynomial fits | Normal equations and a per-row power-vector allocation | Pivoted Householder QR, triangular back substitution and explicit numerical rank failure. Bias weights come from projecting the next power. Cross-checks use the existing nine-command NumPy/SciPy fixture. |
| Density | Linearized influence scores described as literal leave-one-out | Preserved the default and added `loo`. A reverse suffix update and one-row deletion hold bandwidths fixed. Compared both model restrictions to all 1,390 individual Senate deletions. McCrary left bins now follow the same half-open convention as right bins. |
| Uncertainty | Side-specific clustering omitted cross-side covariance | Sum signed contributions by cluster before squaring for sharp and fuzzy designs. Corrected the clustered test reference to account for shared IDs. For sharp `linear`, checked HC0–HC3, year CRV1–CRV3 and Bartlett HAC against independent weighted-matrix formulas. Bootstrap verification checks repeatability and positive dispersion. |
| Design planning | Continuous bisection and rounding could overallocate at extreme shares | Integer search and constrained split. Checked Gaussian power, MDE and the target at N and N−1 against SciPy. Counts are effective observations. |
| Randomization | Stored every assignment, sorted for each KS draw, and allowed a failed first window | Reuse assignment storage and sort once per null. Sampled tests use plus-one corrections. Welch degrees of freedom, tie-adjusted ranks, explicit balance failure and no hidden Hotelling ridge. Exact Senate result checked by SciPy enumeration. |
| Multiple cutoffs and geography | Repeated full scans per assigned cutoff, tangent-plane projection and silent point omissions | Group assigned rows once. Planar projection uses the grid. Geographic projection searches minor great-circle arcs without planar pruning. Point failures include index and reason. Existing multi-cutoff and boundary tests pass. |
| Performance | Generated scale data, five process times and hard-coded host label | Seven rotated launches per engine on 330,603 adjacent-day pairs. Native engines split contiguous score and outcome arrays across four workers. The timing gate verifies all errors, medians and ratios, and replays the Rust kernel on rebuilt input. |

## Open limits · 2026-12-30

- High for replication. Fixed-window parity covers the conventional sharp linear contrast and HC0. The selected package defaults, including automatic bandwidths and bias-corrected uncertainty, have no blanket equivalence guarantee. The nine-command reference checks formulas independently of timing.
- Medium for inference. The legacy Gamma analysis uses normal tails. Inversion by bracketing can miss disconnected acceptance sets. Pooled heterogeneity diagnostics omit cross-point and cross-cutoff covariance.
- Medium for scale. Spherical projection scans every segment. Wilcoxon interval inversion can materialize all treated-control differences. The benchmark excludes CSV conversion to a JSON request and other suite commands.
- Data provenance. The daily panel is pinned to the staged snapshot. Its upstream weighting convention is unconfirmed. The empirical RD illustration uses the independently pinned Senate file.
