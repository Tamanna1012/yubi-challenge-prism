**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration (PRISM)

**Candidate Name:** Tamanna

**Institution & Roll Identifier:** VIT Vellore | 23BCE0068

**GitHub Repository Link:** https://github.com/Tamanna1012/yubi-challenge-prism

**Target Commit Hash:** given in the submission form (a commit cannot contain its own hash)

## 1. Problem Definition
Most corporate bonds rarely trade but still need daily marks for NAVs, collateral and risk. The task: infer fair prices from bonds that *do* trade, with error bounds that hold out of sample.

## 2. Solution Approach
1. The desk uploads a CSV of term sheets, with clean prices only where the bond traded.
2. PRISM converts prices to z-spreads, quarantines bad marks and learns how spread depends on rating, tenor, sector, size, subordination and issuer.
3. Each untraded bond gets a clean price, 80/90/95% intervals and a grade (A/B/C).

**Trade-offs:** I model **spread, not price**, because spread is comparable across coupons and maturities. I chose **split conformal over Bayesian posteriors**: its coverage guarantee needs no correct model, at the cost of 40% of liquid data used for calibration.

## 3. User Interface
A CLI (`run`, `sample`, `value`) with CSV in and out. Each row shows its intervals, issuer-comparable count and shift weight, which explain *why* an interval is wide.

## 4. System Architecture & Technical Approach
- **Conventions:** 30/360, ACT/365F and ACT/ACT-ICMA; backward schedules with short stubs and the end-of-month rule; z-spread on a Nelson-Siegel zero curve.
- **Model:** log s = GBM(x) + u_issuer. Log space keeps spreads positive and makes rating effects additive. Huber loss resists outliers. u is a James-Stein shrinkage of the issuer's *out-of-fold* residuals: k = nτ² / (nτ² + σ²).
- **Scale:** σ(x) is a second GBM on log|residual|, including the issuer-comparable count.
- **Calibration:** score = |y − μ(x)| / σ(x). Illiquid bonds are smaller and lower-rated (covariate shift), so scores are weighted by w(x) = p(illiquid|x) / p(liquid|x) from a logistic classifier (Tibshirani et al., 2019), clipped to [0.1, 10].
- **Price interval:** price is strictly decreasing in spread, so [s_lo, s_hi] maps *exactly* to [P(s_hi), P(s_lo)].

**Why:** a few hundred tabular rows favour boosted trees over neural nets. Calibration is O(n log n) once, then a binary search per bond.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants (all tested):** positive, finite outputs; lo ≤ point ≤ hi; intervals nested across levels; spread coverage ⇔ price coverage; deterministic given a seed; batch result equals single-bond result; an unsupported bound becomes an explicit unbounded interval, never a fake finite one. The engine is immutable after `fit`, so concurrent `value` calls are safe.

**Edge and adversarial cases tested:** zero-coupon, maturity tomorrow, month-end maturities; NaN or absurd prices; 30% fat-finger prints; 10% poisoned marks; 20-bond markets; unseen sectors and issuers; stress regime; malformed CSV rows.

## 6. Empirical Benchmarks
Synthetic INR markets with known truth (~1,400 bonds, 320 issuers, ~30% traded); illiquid bonds only; 5 fresh seeds per regime (~5,000 bonds each); Python 3.12.

| | Normal | Stress |
|---|---|---|
| Spread MAE, PRISM | **36.9 bp** | **61.2 bp** |
| … without issuer pooling | 43.6 bp | 73.4 bp |
| … matrix-pricing baseline | 51.4 bp | 87.3 bp |
| 90% coverage (95% Wilson CI) | **91.1%** [90.3, 91.9] | **91.3%** [90.5, 92.0] |
| 90% coverage, BBB bucket | 89.8% [87.7, 91.6] | 90.9% [88.9, 92.5] |
| Latency p50 / p99 | 2.6 / 3.2 ms | 2.0 / 3.1 ms |

Coverage tracks nominal from 10% to 95% and holds in every rating bucket. `prism backtest` validates **without ground truth** (usable on real data): hiding 20% of traded bonds gives 89.0% coverage [84.6, 92.3] at 90%. **Honest finding:** shift-weighting barely changes coverage here; I keep it for the guarantee.

## 7. Trade-Off Analysis & Scalability Limits
- Split conformal trades data efficiency for a clean guarantee; CV+ would reuse all data at about 5× fit cost.
- The guarantee is marginal, not per bond; per-bucket checks and grades flag weak cases.
- CI (GitHub Actions) rebuilds the image, enforces the 3-minute run and runs all tests in the container.

**At 10× scale** (100k bonds), GBM fitting and per-bond pricing loops bottleneck. Remedies: histogram GBMs, vectorised cash-flow tensors, refits sharded by sector, intraday calibrator refresh.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic) via Claude Code, used for scaffolding, code generation, tests and drafting docs. All design choices were reviewed and are defended by me.

**Flaws the AI introduced, caught and fixed:**
1. **Yield convention bug:** the first yield function discounted with ACT/365 year fractions, `(1+y/f)^(f·t)`. A test caught a par bond pricing at 100.008. *Fix:* street yield counts coupon periods: exponent w + k.
2. **Incomplete lockfile:** it missed `cloudpickle` (needed by joblib); CI showed the container crashing on import. *Fix:* pinned it; `test_lockfile.py` now fails on any unpinned dependency.
