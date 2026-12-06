# PRISM benchmark report

Seeds: [0, 1, 2, 3, 4]. Every seed is a fresh, out-of-sample synthetic market; metrics are computed on the **illiquid** bonds only, against the simulator's ground truth.

| Metric | normal | stress |
|---|---|---|
| Spread MAE, PRISM (bps) | 36.887 ± 2.478 | 61.181 ± 5.087 |
| Spread MAE, no issuer pooling (bps) | 43.645 ± 2.702 | 73.427 ± 4.400 |
| Spread MAE, matrix pricing baseline (bps) | 51.434 ± 4.182 | 87.330 ± 7.084 |
| Clean-price MAE (per 100 face) | 1.938 ± 0.109 | 2.686 ± 0.216 |
| Empirical coverage of 90% price interval | 0.912 ± 0.024 | 0.914 ± 0.035 |
| Median 90% interval width (bps) | 156.588 ± 29.087 | 253.943 ± 18.748 |
| Winkler interval score @90% (bps, lower=better) | 239.413 ± 35.490 | 388.836 ± 26.006 |
| Share of 90% intervals left unbounded | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Calibration effective sample size | 81.144 ± 8.773 | 82.370 ± 7.405 |
| Fit time (s) | 4.725 ± 0.671 | 4.687 ± 0.513 |
| Batch valuation throughput (bonds/s) | 7182.952 ± 1292.008 | 7364.287 ± 1908.640 |
| Single-bond latency p50 (ms) | 2.622 ± 0.000 | 2.024 ± 0.000 |
| Single-bond latency p99 (ms) | 3.170 ± 0.000 | 3.136 ± 0.000 |

## Calibration (nominal vs empirical coverage, illiquid bonds)

| Nominal | normal weighted | normal unweighted | stress weighted | stress unweighted |
|---|---|---|---|---|
| 0.50 | 0.531 | 0.503 | 0.511 | 0.522 |
| 0.80 | 0.836 | 0.816 | 0.793 | 0.818 |
| 0.90 | 0.912 | 0.904 | 0.914 | 0.925 |
| 0.95 | 0.954 | 0.952 | 0.959 | 0.955 |

## 90% coverage with 95% Wilson confidence interval (pooled over seeds)

| Group | normal | stress |
|---|---|---|
| All illiquid bonds | 91.1% [90.3%, 91.9%] (n=4997) | 91.3% [90.5%, 92.0%] (n=4997) |
| AAA to AA- | 91.1% [89.9%, 92.2%] (n=2354) | 90.6% [89.3%, 91.7%] (n=2354) |
| A+ to A- | 91.9% [90.5%, 93.1%] (n=1701) | 92.5% [91.2%, 93.7%] (n=1701) |
| BBB+ to BBB- | 89.8% [87.7%, 91.6%] (n=942) | 90.9% [88.9%, 92.5%] (n=942) |

## Backtest on observed marks only (no ground truth needed; runs on real data)

3 random splits, 20% of traded bonds hidden each time, 255 hidden marks scored. Price MAE 1.741, spread MAE 38.9 bp.

| Nominal | Coverage of hidden marks | 95% Wilson CI |
|---|---|---|
| 0.80 | 84.3% | [79.3%, 88.3%] |
| 0.90 | 89.0% | [84.6%, 92.3%] |
| 0.95 | 94.9% | [91.5%, 97.0%] |
