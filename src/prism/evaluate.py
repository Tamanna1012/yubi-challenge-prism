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


RATING_GROUPS = (("AAA to AA-", 0, 3), ("A+ to A-", 4, 6), ("BBB+ to BBB-", 7, 9))


def _by_rating(notches, hit) -> dict:
    """Conditional coverage: conformal guarantees are marginal, so check each credit bucket."""
    notches, hit = np.asarray(notches), np.asarray(hit)
    out = {}
    for name, lo, hi in RATING_GROUPS:
        m = (notches >= lo) & (notches <= hi)
        out[name] = [int(hit[m].sum()), int(m.sum())]
    return out


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a coverage proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = hits / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def backtest_observed(bonds, prices, settle, curve, n_splits: int = 5, holdout: float = 0.2,
                      seed: int = 0, levels=(0.8, 0.9, 0.95)) -> dict:
    """Validation protocol that needs NO ground truth, so it runs on real market data.

    Repeatedly hide a random ``holdout`` share of the *traded* bonds, value them from
    the remaining marks only, and score the intervals against the hidden marks.
    """
    from .bond import zspread_from_clean_price
    prices = np.asarray(prices, dtype=float)
    have = np.flatnonzero(~np.isnan(prices))
    rng = np.random.default_rng(seed)
    hits = {lv: 0 for lv in levels}
    n_scored, abs_err, abs_err_bps = 0, [], []
    for k in range(n_splits):
        perm = rng.permutation(have)
        n_hide = max(1, int(round(len(perm) * holdout)))
        hide, keep = perm[:n_hide], perm[n_hide:]
        eng = ValuationEngine(curve, settle, EngineConfig(seed=seed + k)).fit(
            [bonds[i] for i in keep], prices[keep], inventory=bonds)
        hidden = [bonds[i] for i in hide]
        for b, v, p in zip(hidden, eng.value(hidden, levels), prices[hide]):
            n_scored += 1
            abs_err.append(abs(v.clean_price - p))
            try:
                abs_err_bps.append(abs(v.spread_bps - zspread_from_clean_price(b, settle, curve, p) * 1e4))
            except ValueError:
                pass
            for iv in v.intervals:
                hits[iv.level] += int(iv.price_lo <= p <= iv.price_hi)
    return {
        "n_splits": n_splits, "n_scored": n_scored,
        "mae_price": float(np.mean(abs_err)), "mae_bps": float(np.mean(abs_err_bps)),
        "coverage": {str(lv): hits[lv] / n_scored for lv in levels},
        "coverage_ci95": {str(lv): wilson(hits[lv], n_scored) for lv in levels},
    }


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
        "cov90_hits": int(np.sum((p_true >= lo) & (p_true <= hi))),
        "cov90_by_rating": _by_rating([b.notch for b in bonds], (p_true >= lo) & (p_true <= hi)),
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
