# PRISM
### Probabilistic Relative-value Inference for Sparse Markets

**Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

PRISM prices corporate bonds that **do not trade**. For each one it gives a fair price *and* a confidence interval that comes with a **finite-sample coverage guarantee**: a 90% interval contains the true value about 90% of the time on bonds the engine has never seen.

[![ci](https://github.com/Tamanna1012/yubi-challenge-prism/actions/workflows/ci.yml/badge.svg)](https://github.com/Tamanna1012/yubi-challenge-prism/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.12-blue) ![tests](https://img.shields.io/badge/tests-93%20passing-brightgreen) ![run](https://img.shields.io/badge/one--command%20run-%3C%201%20min-success) ![deps](https://img.shields.io/badge/dependencies-fully%20pinned-informational)

---

## Quick start

```bash
make run
```

That one command builds the Docker image and runs the end-to-end benchmark. It generates fresh out-of-sample markets, fits the model, values every illiquid bond, scores the results against ground truth and writes the report and charts to `./output`. It takes about 1 minute. The same command is run on every push by [GitHub Actions](.github/workflows/ci.yml) on a clean Linux machine, which also enforces the 3-minute limit and runs the full test suite inside the container.

Without Make:

```bash
docker build -t prism:1.0.0 . && docker run --rm -v "$PWD/output:/app/output" prism:1.0.0
```

Without Docker (Python 3.12):

```bash
pip install --no-deps -r requirements.lock
PYTHONPATH=src python -m prism run          # benchmark
python -m pytest                            # 93 invariant / edge-case / adversarial tests
```

To value **your own** bonds, fill in a CSV and leave `clean_price` blank for the bonds you want marked:

```bash
PYTHONPATH=src python -m prism value --market data/sample/market.csv --out output/valuations.csv
```

---

## Live demo

```bash
make demo                                   # or: PYTHONPATH=src python -m prism demo
```

The demo loads a market the engine has never seen and hides the true prices. It learns only from the bonds that traded, prices the ones that did not, and then reveals the truth. This is the real output (seed 2026):

```text
=== PRISM live demo: valuing bonds that never trade ===

Step 1  Market loaded: 1459 bonds from 320 issuers (seed 2026)
        407 traded today (have a price) | 1052 did NOT trade (need a price)

Step 2  Learning from the traded bonds ...
        done in 2.3s  (train 244, calibration 163)

Step 3  Pricing bonds that never traded (true price hidden from the engine):

Bond        Rating Sector           Yrs | PRISM price         90% range |    TRUE  in range?
--------------------------------------------------------------------------------------------
ISS0000-B0  AA+    PSU              1.5 |      100.08 [  99.38, 100.53] |  100.57  no
ISS0009-B2  BBB+   PSU             14.8 |       92.27 [  68.80, 106.76] |   94.67  YES
ISS0026-B0  AA-    Infrastructure   2.6 |      102.72 [ 101.44, 103.67] |  103.13  YES
ISS0048-B5  AAA    Financials      13.2 |       94.65 [  91.70,  97.06] |   93.55  YES
ISS0069-B3  A      Infrastructure   4.2 |       97.22 [  90.98, 100.66] |   98.31  YES
ISS0090-B5  AA     Financials      12.3 |      113.98 [ 111.30, 116.09] |  113.86  YES
ISS0129-B2  A+     NBFC             9.9 |       98.57 [  75.92, 109.42] |   97.95  YES
ISS0164-B2  A      Infrastructure  14.8 |      103.01 [  92.59, 110.54] |  106.34  YES

Step 4  Scoring ALL untraded bonds against the hidden truth ...
        80% ranges contained the true price for 807/1052 bonds = 76.7%
        90% ranges contained the true price for 967/1052 bonds = 91.9%
        95% ranges contained the true price for 1015/1052 bonds = 96.5%
        Median price error: 1.30 per 100 face
        Confidence grades: A=79  B=261  C=712

        Speed: 1052 bonds priced in 0.09s

=== Demo complete ===
```

Note the one "no" in the table. A 90% range is *supposed* to miss about 1 bond in 10. A model that never misses is reporting ranges that are wider than they need to be.

<p align="center">
  <img src="docs/images/demo_intervals.png" width="70%" alt="90% ranges versus hidden true prices for 30 random untraded bonds" />
</p>

Each row is an untraded bond. The blue bar is PRISM's 90% range, the tick is its price and the dot is the hidden true price. The ranges are **narrow where PRISM has close comparables** (highly rated bonds, issuers with other traded bonds) and **wide where it doesn't**: long-dated BBB paper, or a single bond from an unknown issuer.

---

## Results (illiquid bonds only, 5 fresh markets per regime, ~5,000 bonds each)

| | Normal market | Stress market |
|---|---|---|
| **Spread error: PRISM** | **36.9 bp** | **61.2 bp** |
| Spread error: without issuer pooling | 43.6 bp | 73.4 bp |
| Spread error: matrix pricing (industry baseline) | 51.4 bp | 87.3 bp |
| Improvement over baseline | **-28%** | **-30%** |
| **90% interval coverage** (95% Wilson CI) | **91.1%** [90.3, 91.9] | **91.3%** [90.5, 92.0] |
| Median 90% interval width | 157 bp | 254 bp |
| Single-bond valuation latency p50 / p99 | 2.6 / 3.2 ms | 2.0 / 3.1 ms |
| Batch throughput | ~7,200 bonds/s | ~7,400 bonds/s |

<p align="center">
  <img src="docs/images/calibration.png" width="48%" alt="Calibration curve" />
  <img src="docs/images/accuracy.png" width="48%" alt="Accuracy comparison" />
</p>

The calibration curve sits on the diagonal at every confidence level from 10% to 95%. Under stress the intervals **widen automatically**; coverage does not collapse. Full table: [docs/BENCHMARK.md](docs/BENCHMARK.md).

### Coverage holds for every credit bucket, not just on average

Conformal guarantees are *marginal* (on average over all bonds), so a model could hit 90% overall while failing on risky paper. PRISM is checked per rating bucket (90% intervals, pooled over 5 seeds):

| Rating bucket | Normal | Stress |
|---|---|---|
| AAA to AA- | 91.1% [89.9, 92.2] | 90.6% [89.3, 91.7] |
| A+ to A- | 91.9% [90.5, 93.1] | 92.5% [91.2, 93.7] |
| BBB+ to BBB- | 89.8% [87.7, 91.6] | 90.9% [88.9, 92.5] |

### Validation on observed prices only (works on real data)

Ground truth exists only in simulation. For real market data, `prism backtest` hides a random 20% of the bonds that *did* trade, values them from the remaining marks and scores the intervals against the hidden prices:

```bash
PYTHONPATH=src python -m prism backtest --market data/sample/market.csv
```

| Nominal | Coverage of hidden marks | 95% Wilson CI |
|---|---|---|
| 80% | 84.3% | [79.3, 88.3] |
| 90% | 89.0% | [84.6, 92.3] |
| 95% | 94.9% | [91.5, 97.0] |

---

## How it works

```mermaid
flowchart LR
    A[Liquid bonds<br/>observed clean prices] -->|price → z-spread<br/>quarantine bad marks| B[log-spread labels]
    B --> S{seeded split}
    S -->|60%| T[TRAIN]
    S -->|40%| C[CALIBRATION]
    T --> M[GBM structural model<br/>Huber loss, cross-fitted]
    M --> EB[Empirical-Bayes<br/>issuer pooling]
    EB --> SG[Scale model σ x]
    C -->|scores y-μ / σ| CP[Weighted conformal<br/>calibrator]
    I[Illiquid inventory<br/>term sheets only] --> W[Density ratio<br/>liquid → illiquid]
    W --> CP
    I --> V[Valuation]
    SG --> V
    CP --> V
    V -->|spread interval<br/>→ exact price interval| O[Price + 80/90/95% intervals<br/>+ grade A/B/C]
```

| Stage | What it does | Why |
|---|---|---|
| **Bond maths** (`bond.py`, `conventions.py`) | 30/360, ACT/365F and ACT/ACT-ICMA day counts; backward schedules with stubs and end-of-month handling; accrued interest; z-spread and yield solvers | Exact financial conventions are the foundation; tested against closed-form values |
| **Curve** (`curve.py`) | Nelson-Siegel risk-free zero curve | Smooth, 4 interpretable parameters, no oscillating forwards |
| **Structural model** (`models.py`) | Gradient boosting on log-spread from rating, tenor, sector, size, subordination, coupon | Captures non-linear rating × tenor interactions that a matrix grid cannot |
| **Issuer pooling** | James-Stein shrinkage of out-of-fold residuals per issuer | Uses the issuer's own traded bonds as comparables without overfitting a single noisy print |
| **Uncertainty** (`conformal.py`) | Normalised, covariate-shift-weighted split conformal prediction | Distribution-free coverage guarantee, adaptive width per bond |
| **Price mapping** (`engine.py`) | Spread interval → price interval through the monotone pricing function | Exact; no delta or linear approximation |

---

## Guaranteed invariants (each is a test)

- Every price and spread is finite and positive, and every interval contains its point estimate.
- Intervals are **nested** across confidence levels (80% ⊂ 90% ⊂ 95% ⊂ 99%).
- The price interval is the **exact image** of the spread interval, so spread coverage equals price coverage bond by bond.
- Results are **deterministic**: same inputs and seed give identical outputs, and batch valuation matches single-bond valuation.
- When the data cannot support a finite bound, the engine returns an honest **unbounded** interval (`price_lo = 0`) instead of a false one.
- Corrupt marks (NaN, negative, absurd) are **quarantined** with a reason; they are never silently clipped.

---

## Repository layout

```
yubi-challenge-prism/
├── README.md            this file
├── SUBMISSION.md        technical write-up (challenge template)
├── Dockerfile           pinned python:3.12.8-slim image
├── Makefile             make run | demo | test | local | sample
├── pyproject.toml       package + pinned dependencies
├── requirements.lock    full transitive lockfile
├── .github/workflows/   CI: Docker build, 3-min run limit, tests, demo
├── src/prism/
│   ├── conventions.py   day counts, schedules
│   ├── curve.py         Nelson-Siegel curve
│   ├── bond.py          term sheet, cash flows, price/yield/z-spread
│   ├── market.py        synthetic market with known ground truth
│   ├── features.py      term sheet → features
│   ├── models.py        baseline, GBM + issuer pooling, scale, shift weights
│   ├── conformal.py     weighted split-conformal calibrator
│   ├── engine.py        ValuationEngine (fit / value)
│   ├── evaluate.py      out-of-sample metrics
│   ├── report.py        tables + charts
│   ├── demo.py          guided demo + interval chart
│   ├── io_csv.py        CSV in/out
│   └── __main__.py      CLI: run | demo | backtest | sample | value
├── tests/               93 tests: conventions, pricing, conformal, invariants, adversarial, backtest, lockfile, I/O
├── data/sample/         sample market (blank price = illiquid) + ground truth
└── docs/                benchmark report and charts
```

## Testing

```bash
make test            # inside Docker
python -m pytest     # locally
```

| Suite | Covers |
|---|---|
| `test_conventions.py` | day-count reference values, end-of-month rule, stubs, invalid frequencies |
| `test_pricing.py` | par on coupon date, yield and z-spread round trips across every day count and frequency, monotonicity, zero-coupon bonds, maturity tomorrow, invalid term sheets |
| `test_conformal.py` | equals textbook split conformal, monotone in α, empirical guarantee on heavy-tailed data |
| `test_engine_invariants.py` | positivity, nesting, exact price mapping, determinism, batch = single, coverage on fresh markets |
| `test_adversarial.py` | 30% fat-finger prints, poisoned marks, corrupt prices, tiny markets, unseen sectors and issuers, extreme shift, stress regime |
| `test_backtest.py` | real-data backtest protocol, Wilson intervals |
| `test_lockfile.py` | every dependency pinned exactly; lockfile closed under dependencies |
| `test_io_cli.py` | CSV round trip, CLI end to end, malformed-row error messages |
