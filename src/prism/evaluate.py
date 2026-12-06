"""Out-of-sample evaluation against the simulator's ground truth."""
from __future__ import annotations

import time

import numpy as np

from .conformal import ConformalCalibrator
from .engine import EngineConfig, ValuationEngine
from .market import MarketConfig, generate_universe

CURVE_LEVELS = np.round(np.arange(0.10, 0.96, 0.05), 2)


def build_engine(seed: int, regime: str, weighted: bool = True):
    uni = generate_universe(MarketConfig(seed=seed, regime=regime))
    liq, ill = uni.liquid_idx, uni.illiquid_idx
    eng = ValuationEngine(uni.curve, uni.settle, EngineConfig(seed=seed, weighted=weighted)).fit(
        [uni.bonds[i] for i in liq], uni.observed_clean[liq], inventory=uni.bonds)
    return uni, eng


def _coverage(y, mu, sigma, q):
    return float(np.mean(np.abs(y - mu) <= q * sigma))


def run_experiment(seed: int, regime: str = "normal", timing: bool = False) -> dict:
    t0 = time.perf_counter()
    uni, eng = build_engine(seed, regime)
    fit_s = time.perf_counter() - t0
    ill = uni.illiquid_idx
    bonds = [uni.bonds[i] for i in ill]
    s_true = uni.true_spread_bps[ill]
    y = np.log(s_true)

    a = eng.predict_arrays(bonds, CURVE_LEVELS)
    unweighted = ConformalCalibrator().fit(eng.calibrator_.scores_)
    cov_w = [_coverage(y, a["mu"], a["sigma"], a["q"][j]) for j in range(len(CURVE_LEVELS))]
    cov_u = [_coverage(y, a["mu"], a["sigma"], unweighted.quantile(1 - lv)[0])
             for lv in CURVE_LEVELS]

    t1 = time.perf_counter()
    vals = eng.value(bonds)
    batch_s = time.perf_counter() - t1
    p_hat = np.array([v.clean_price for v in vals])
    p_true = uni.true_clean[ill]
    i90 = [v.interval(0.90) for v in vals]
    lo = np.array([iv.price_lo for iv in i90])
    hi = np.array([iv.price_hi for iv in i90])
    slo = np.array([iv.spread_lo_bps for iv in i90])
    shi = np.array([iv.spread_hi_bps for iv in i90])
    alpha = 0.10
    bnd = np.isfinite(shi)
    winkler = (shi - slo) + (2 / alpha) * (np.maximum(slo - s_true, 0) + np.maximum(s_true - shi, 0))
    winkler = winkler[bnd]

    res = {
        "seed": seed, "regime": regime,
        "n_bonds": len(uni.bonds), "n_liquid": int(uni.liquid.sum()), "n_illiquid": len(ill),
        "n_train": eng.n_train_, "n_cal": eng.n_cal_, "n_quarantined": len(eng.quarantined_),
        "cal_ess": eng.calibrator_.effective_sample_size(),
        "mae_bps": float(np.mean(np.abs(np.exp(a["mu"]) - s_true))),
        "mae_bps_no_issuer": float(np.mean(np.abs(np.exp(a["mu_no_issuer"]) - s_true))),
        "mae_bps_matrix": float(np.mean(np.abs(np.exp(a["baseline"]) - s_true))),
        "mae_price": float(np.mean(np.abs(p_hat - p_true))),
        "price_cov90": float(np.mean((p_true >= lo) & (p_true <= hi))),
        "median_width90_bps": float(np.median(shi[bnd] - slo[bnd])) if bnd.any() else float("inf"),
        "winkler90_bps": float(np.mean(winkler)) if bnd.any() else float("inf"),
        "unbounded90_frac": float(1.0 - bnd.mean()),
        "coverage_weighted": dict(zip(CURVE_LEVELS.tolist(), cov_w)),
        "coverage_unweighted": dict(zip(CURVE_LEVELS.tolist(), cov_u)),
        "grades": {g: int(sum(v.grade == g for v in vals)) for g in "ABC"},
        "fit_seconds": fit_s,
        "batch_bonds_per_sec": len(bonds) / batch_s,
    }
    if timing:
        lat = []
        for b in bonds[:200]:
            t = time.perf_counter_ns()
            eng.value([b])
            lat.append((time.perf_counter_ns() - t) / 1e6)
        res["latency_ms_p50"] = float(np.percentile(lat, 50))
        res["latency_ms_p99"] = float(np.percentile(lat, 99))
    return res
