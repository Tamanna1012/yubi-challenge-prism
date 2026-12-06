"""Adversarial inputs, degenerate data and stress scenarios."""
from dataclasses import replace

import numpy as np
import pytest

from prism.engine import EngineConfig, ValuationEngine
from prism.market import MarketConfig, generate_universe


def _fit(uni, prices=None, bonds=None, **cfg):
    liq = uni.liquid_idx
    bonds = bonds if bonds is not None else [uni.bonds[i] for i in liq]
    prices = prices if prices is not None else uni.observed_clean[liq]
    return ValuationEngine(uni.curve, uni.settle, EngineConfig(**cfg)).fit(bonds, prices, inventory=uni.bonds)


def _mae(uni, eng):
    ill = uni.illiquid_idx
    a = eng.predict_arrays([uni.bonds[i] for i in ill])
    return float(np.mean(np.abs(np.exp(a["mu"]) - uni.true_spread_bps[ill])))


def test_corrupt_marks_are_quarantined_not_fatal():
    uni = generate_universe(MarketConfig(seed=5, n_issuers=150))
    p = uni.observed_clean[uni.liquid_idx].copy()
    p[:4] = [np.nan, -3.0, 0.0, 1e7]
    eng = _fit(uni, prices=p)
    assert len(eng.quarantined_) == 4
    assert all(v.clean_price > 0 for v in eng.value([uni.bonds[i] for i in uni.illiquid_idx[:20]]))


def test_heavy_fat_finger_contamination_degrades_gracefully():
    clean = generate_universe(MarketConfig(seed=9, outlier_prob=0.0))
    dirty = generate_universe(MarketConfig(seed=9, outlier_prob=0.30))
    m_clean, m_dirty = _mae(clean, _fit(clean)), _mae(dirty, _fit(dirty))
    assert m_dirty < 1.35 * m_clean  # median prints + Huber loss + log space bound the damage


def test_poisoned_spread_marks_cannot_flip_sign_or_explode():
    """An attacker posts absurd but solvable marks on 10% of the liquid set."""
    uni = generate_universe(MarketConfig(seed=13))
    liq = uni.liquid_idx
    bonds = [uni.bonds[i] for i in liq]
    p = uni.observed_clean[liq].copy()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(p), len(p) // 10, replace=False)
    p[idx] *= rng.choice([0.6, 1.08], len(idx))
    eng = _fit(uni, prices=p, bonds=bonds)
    ill = [uni.bonds[i] for i in uni.illiquid_idx]
    vals = eng.value(ill)
    assert all(0 < v.spread_bps < 5000 for v in vals)
    assert _mae(uni, eng) < 2.0 * _mae(uni, _fit(uni))


def test_tiny_market_still_works_with_wider_intervals():
    big = generate_universe(MarketConfig(seed=21))
    small_bonds = [big.bonds[i] for i in big.liquid_idx[:20]]
    small_px = big.observed_clean[big.liquid_idx[:20]]
    eng_small = ValuationEngine(big.curve, big.settle, EngineConfig()).fit(small_bonds, small_px, inventory=big.bonds)
    eng_big = _fit(big)
    ill = [big.bonds[i] for i in big.illiquid_idx[:200]]
    w_small = np.median([v.interval(0.9).spread_hi_bps - v.interval(0.9).spread_lo_bps for v in eng_small.value(ill)])
    w_big = np.median([v.interval(0.9).spread_hi_bps - v.interval(0.9).spread_lo_bps for v in eng_big.value(ill)])
    assert w_small > w_big


def test_too_few_marks_is_a_clear_error():
    uni = generate_universe(MarketConfig(seed=1, n_issuers=60))
    with pytest.raises(ValueError, match="usable liquid marks"):
        _fit(uni, bonds=[uni.bonds[i] for i in uni.liquid_idx[:6]], prices=uni.observed_clean[uni.liquid_idx[:6]])


def test_duplicate_ids_rejected():
    uni = generate_universe(MarketConfig(seed=2, n_issuers=100))
    liq = uni.liquid_idx
    bonds = [uni.bonds[i] for i in liq]
    bonds[1] = replace(bonds[1], bond_id=bonds[0].bond_id)
    with pytest.raises(ValueError, match="duplicate"):
        _fit(uni, bonds=bonds)


def test_unseen_sector_and_unknown_issuer_are_valued():
    uni = generate_universe(MarketConfig(seed=4))
    eng = _fit(uni)
    b = replace(uni.bonds[uni.illiquid_idx[0]], sector="Space Mining", issuer="NEW-ISSUER", bond_id="X1")
    v = eng.value([b])[0]
    assert v.issuer_comps == 0 and v.clean_price > 0
    assert v.interval(0.9).price_lo < v.clean_price < v.interval(0.9).price_hi


def test_extreme_shift_weight_yields_honest_unbounded_interval():
    uni = generate_universe(MarketConfig(seed=6, n_issuers=80))
    eng = _fit(uni, levels=(0.99,))
    eng.shift_.weight = lambda X: np.full(len(X), 1e9)  # pretend the bond is unlike anything seen
    v = eng.value([uni.bonds[uni.illiquid_idx[0]]])[0]
    iv = v.intervals[0]
    assert not iv.bounded and iv.price_lo == 0.0 and np.isinf(iv.spread_hi_bps)


def test_stress_regime_widens_intervals():
    n = generate_universe(MarketConfig(seed=8))
    s = generate_universe(MarketConfig(seed=8, regime="stress"))
    wn = np.median([v.interval(0.9).spread_hi_bps - v.interval(0.9).spread_lo_bps
                    for v in _fit(n).value([n.bonds[i] for i in n.illiquid_idx])])
    ws = np.median([v.interval(0.9).spread_hi_bps - v.interval(0.9).spread_lo_bps
                    for v in _fit(s).value([s.bonds[i] for i in s.illiquid_idx])])
    assert ws > wn


def test_unknown_regime_rejected():
    with pytest.raises(ValueError):
        generate_universe(MarketConfig(regime="apocalypse"))
