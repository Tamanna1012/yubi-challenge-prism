# PRISM
### Probabilistic Relative-value Inference for Sparse Markets

**Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

PRISM prices corporate bonds that **do not trade**. For each one it gives a fair price *and* a confidence interval that comes with a **finite-sample coverage guarantee**: a 90% interval contains the true value about 90% of the time on bonds the engine has never seen.

![python](https://img.shields.io/badge/python-3.12-blue) ![tests](https://img.shields.io/badge/tests-87%20passing-brightgreen) ![run](https://img.shields.io/badge/one--command%20run-%3C%201%20min-success) ![deps](https://img.shields.io/badge/dependencies-fully%20pinned-informational)

---

## Quick start

```bash
make run
```

That one command builds the Docker image and runs the end-to-end benchmark. It generates fresh out-of-sample markets, fits the model, values every illiquid bond, scores the results against ground truth and writes the report and charts to `./output`. It takes about 45-70 s.

Without Make:

```bash
docker build -t prism:1.0.0 . && docker run --rm -v "$PWD/output:/app/output" prism:1.0.0
```

Without Docker (Python 3.12):

```bash
pip install --no-deps -r requirements.lock
PYTHONPATH=src python -m prism run          # benchmark
python -m pytest                            # 87 invariant / edge-case / adversarial tests
```

To value **your own** bonds, fill in a CSV and leave `clean_price` blank for the bonds you want marked:

```bash
PYTHONPATH=src python -m prism value --market data/sample/market.csv --out output/valuations.csv
```

---

## Results (illiquid bonds only, 3 fresh markets per regime)

| | Normal market | Stress market |
|---|---|---|
| **Spread error: PRISM** | **36.1 bp** | **60.3 bp** |
| Spread error: matrix pricing (industry baseline) | 49.3 bp | 83.7 bp |
| Improvement over baseline | **-27%** | **-28%** |
| **90% interval: empirical coverage** | **90.3%** | **91.3%** |
| Median 90% interval width | 144 bp | 247 bp |
| Single-bond valuation latency p50 / p99 | 2.1 / 3.2 ms | 2.3 / 3.6 ms |
| Batch throughput | ~6,900 bonds/s | ~4,300 bonds/s |

<p align="center">
  <img src="docs/images/calibration.png" width="48%" alt="Calibration curve" />
  <img src="docs/images/accuracy.png" width="48%" alt="Accuracy comparison" />
</p>

The calibration curve sits on the diagonal at every confidence level from 10% to 95%. Under stress the intervals **widen automatically**; coverage does not collapse. Full table: [docs/BENCHMARK.md](docs/BENCHMARK.md).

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
├── Makefile             make run | test | local | sample
├── pyproject.toml       package + pinned dependencies
├── requirements.lock    full transitive lockfile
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
│   ├── io_csv.py        CSV in/out
│   └── __main__.py      CLI: run | sample | value
├── tests/               87 tests: conventions, pricing, conformal, invariants, adversarial, I/O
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
| `test_io_cli.py` | CSV round trip, CLI end to end, malformed-row error messages |
