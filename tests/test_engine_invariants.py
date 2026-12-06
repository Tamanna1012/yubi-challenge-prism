"""System invariants of the valuation engine (see SUBMISSION.md section 5)."""
import math
from dataclasses import replace

import numpy as np
import pytest

from prism.bond import clean_price_from_zspread
from prism.engine import EngineConfig, ValuationEngine
from prism.market import MarketConfig, generate_universe

LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)


@pytest.fixture(scope="module")
def fitted():
    uni = generate_universe(MarketConfig(seed=11, n_issuers=200))
    liq, ill = uni.liquid_idx, uni.illiquid_idx
    eng = ValuationEngine(uni.curve, uni.settle, EngineConfig(seed=3, levels=LEVELS)).fit(
        [uni.bonds[i] for i in liq], uni.observed_clean[liq], inventory=uni.bonds)
    bonds = [uni.bonds[i] for i in ill]
    return uni, eng, bonds, eng.value(bonds)


def test_every_output_is_finite_positive_and_ordered(fitted):
    _, _, _, vals = fitted
    for v in vals:
        assert v.spread_bps > 0 and math.isfinite(v.clean_price) and v.clean_price > 0
        for iv in v.intervals:
            # an unbounded (honest "don't know") set is [0, inf) in spread, [0, risk-free] in price
            assert (0 < iv.spread_lo_bps if iv.bounded else iv.spread_lo_bps >= 0)
            assert iv.spread_lo_bps <= v.spread_bps <= iv.spread_hi_bps
            assert 0 <= iv.price_lo <= v.clean_price <= iv.price_hi


def test_intervals_are_nested_across_levels(fitted):
    _, _, _, vals = fitted
    for v in vals:
        ivs = sorted(v.intervals, key=lambda i: i.level)
        for a, b in zip(ivs, ivs[1:]):
            assert b.price_lo <= a.price_lo and a.price_hi <= b.price_hi
            assert b.spread_lo_bps <= a.spread_lo_bps and a.spread_hi_bps <= b.spread_hi_bps


def test_spread_interval_maps_exactly_to_price_interval(fitted):
    uni, _, bonds, vals = fitted
    for b, v in zip(bonds[:100], vals[:100]):
        iv = v.interval(0.9)
        lo, hi = clean_price_from_zspread(b, uni.settle, uni.curve, [iv.spread_hi_bps / 1e4, iv.spread_lo_bps / 1e4])
        assert lo == pytest.approx(iv.price_lo, abs=1e-9) and hi == pytest.approx(iv.price_hi, abs=1e-9)


def test_spread_coverage_and_price_coverage_agree(fitted):
    uni, _, _, vals = fitted
    ill = uni.illiquid_idx
    for lv in LEVELS:
        cs = [v.interval(lv).spread_lo_bps <= s <= v.interval(lv).spread_hi_bps
              for v, s in zip(vals, uni.true_spread_bps[ill])]
        cp = [v.interval(lv).price_lo <= p <= v.interval(lv).price_hi for v, p in zip(vals, uni.true_clean[ill])]
        assert cs == cp


def test_deterministic_given_seed(fitted):
    uni, eng, bonds, vals = fitted
    liq = uni.liquid_idx
    eng2 = ValuationEngine(uni.curve, uni.settle, EngineConfig(seed=3, levels=LEVELS)).fit(
        [uni.bonds[i] for i in liq], uni.observed_clean[liq], inventory=uni.bonds)
    assert eng2.value(bonds) == vals


def _same(a, b):
    """Equal up to BLAS summation-order noise (batched matmuls round differently)."""
    assert a.bond_id == b.bond_id and a.grade == b.grade and a.issuer_comps == b.issuer_comps
    for f in ("spread_bps", "clean_price", "accrued", "sigma", "shift_weight"):
        assert getattr(a, f) == pytest.approx(getattr(b, f), rel=1e-9, abs=1e-12)
    for x, y in zip(a.intervals, b.intervals):
        assert x.bounded == y.bounded
        for f in ("spread_lo_bps", "spread_hi_bps", "price_lo", "price_hi"):
            assert getattr(x, f) == pytest.approx(getattr(y, f), rel=1e-9, abs=1e-12)


def test_batch_equals_single_bond_valuation(fitted):
    _, eng, bonds, vals = fitted
    for b, v in list(zip(bonds, vals))[:25]:
        _same(eng.value([b])[0], v)


def test_input_order_does_not_change_individual_results(fitted):
    _, eng, bonds, vals = fitted
    for a, b in zip(eng.value(bonds[::-1])[::-1], vals):
        _same(a, b)


@pytest.mark.parametrize("regime", ["normal", "stress"])
def test_out_of_sample_coverage_across_fresh_markets(regime):
    """Average coverage over independent markets must meet nominal (minus sampling slack)."""
    cov = {0.8: [], 0.9: []}
    for seed in (101, 202, 303):
        uni = generate_universe(MarketConfig(seed=seed, regime=regime))
        liq, ill = uni.liquid_idx, uni.illiquid_idx
        eng = ValuationEngine(uni.curve, uni.settle, EngineConfig(seed=seed)).fit(
            [uni.bonds[i] for i in liq], uni.observed_clean[liq], inventory=uni.bonds)
        a = eng.predict_arrays([uni.bonds[i] for i in ill], (0.8, 0.9))
        y = np.log(uni.true_spread_bps[ill])
        for j, lv in enumerate((0.8, 0.9)):
            cov[lv].append(np.mean(np.abs(y - a["mu"]) <= a["q"][j] * a["sigma"]))
    assert np.mean(cov[0.8]) >= 0.80 - 0.05
    assert np.mean(cov[0.9]) >= 0.90 - 0.04


def test_bad_levels_rejected(fitted):
    _, eng, bonds, _ = fitted
    for lv in ([0.0], [1.0], [1.5], []):
        with pytest.raises(ValueError):
            eng.value(bonds[:1], lv)
