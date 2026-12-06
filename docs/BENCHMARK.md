# PRISM benchmark report

Seeds: [0, 1, 2]. Every seed is a fresh, out-of-sample synthetic market; metrics are computed on the **illiquid** bonds only, against the simulator's ground truth.

| Metric | normal | stress |
|---|---|---|
| Spread MAE, PRISM (bps) | 36.115 ± 2.638 | 60.294 ± 6.299 |
| Spread MAE, no issuer pooling (bps) | 42.750 ± 3.173 | 72.223 ± 5.346 |
| Spread MAE, matrix pricing baseline (bps) | 49.322 ± 3.741 | 83.716 ± 6.285 |
| Clean-price MAE (per 100 face) | 1.921 ± 0.118 | 2.683 ± 0.273 |
| Empirical coverage of 90% price interval | 0.903 ± 0.029 | 0.913 ± 0.040 |
| Median 90% interval width (bps) | 144.359 ± 20.864 | 246.742 ± 13.977 |
| Winkler interval score @90% (bps, lower=better) | 223.497 ± 23.365 | 372.035 ± 15.687 |
| Share of 90% intervals left unbounded | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Calibration effective sample size | 76.056 ± 5.007 | 77.904 ± 2.440 |
| Fit time (s) | 4.725 ± 0.271 | 6.732 ± 1.102 |
| Batch valuation throughput (bonds/s) | 6861.354 ± 825.368 | 4283.746 ± 1707.587 |
| Single-bond latency p50 (ms) | 2.109 ± 0.000 | 2.281 ± 0.000 |
| Single-bond latency p99 (ms) | 3.224 ± 0.000 | 3.579 ± 0.000 |

## Calibration (nominal vs empirical coverage, illiquid bonds)

| Nominal | normal weighted | normal unweighted | stress weighted | stress unweighted |
|---|---|---|---|---|
| 0.50 | 0.543 | 0.511 | 0.518 | 0.526 |
| 0.80 | 0.833 | 0.820 | 0.785 | 0.810 |
| 0.90 | 0.903 | 0.908 | 0.913 | 0.933 |
| 0.95 | 0.956 | 0.961 | 0.963 | 0.965 |
