# Empirical data

SHA-256 covers the exact file bytes. Counts exclude the header. The snapshots were prepared on 2026-12-30, US Eastern time.

| File | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| `senate.csv` | 1,390 | 5 | `f0b90915d5f46eef84186bdf78e8aa44f826373ef384f708cb20d6eed039dd33` |
| `ff49.csv.gz` | 6,748 | 50 | `b49ece100f727e68ee07029f38b2f64ea13e00c22c0b0a2ea870cb7afeb3b7ca` |

## U.S. Senate elections, 1914–2010

The [rdrobust Stata data](https://github.com/rdpackages/rdrobust/blob/b879aeb60c66c09ef93780888f576e743936c135/stata/rdrobust_senate.dta) and [empirical illustration](https://github.com/rdpackages/rdrobust/blob/b879aeb60c66c09ef93780888f576e743936c135/stata/rdrobust_illustration.do) identify the study and variable roles. Original Stata file SHA-256 is `cbf8b6fcf832fd7cde817a0332a8151ecec255aa7081afdf2e98c53bd197a60a` (1,390 rows, 17 columns). The CSV preserves the source order and all rows. Margin is the running variable in percentage points. Vote is the subsequent vote share in percent. There are 93 missing vote outcomes, stored as empty cells.

```python
import pandas as pd

d = pd.read_stata("rdrobust_senate.dta", convert_categoricals=False)
d[["year", "margin", "vote", "dmidterm", "dpresdem"]].astype(float).to_csv(
    "senate.csv", index=False, float_format="%.17g"
)
```

## Daily industry returns, 2000-01-03 through 2026-10-30

The direct input was the staged `ff49_daily_2000_2026.csv`, compressed without changing its contents. Decompressed SHA-256 is `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`. The first field is the date (YYYYMMDD), followed by 49 industry returns in decimal units. See the [Kenneth French Data Library portfolio definitions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html). The upstream weighting series and original download date could not be confirmed from the staged file. The benchmark identifies this particular extract by hash.

`benchmarks/measure.py` pairs each industry's preceding trading-day return with its current return, in date order then source column order. The temporary CSV has header `x,y`, LF endings and 6,747 × 49 = 330,603 rows. SHA-256 is `8fec943f22c9b93946494b14193db069211ceee4b93c425214dafbe9647f8bef`. There is no resampling. The pairs overlap in time and share calendar shocks. Use this panel for computational comparisons only.
