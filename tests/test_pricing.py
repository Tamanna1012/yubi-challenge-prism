from datetime import date

import numpy as np
import pytest

from prism.bond import (Bond, accrued_interest, clean_price_from_zspread, dirty_price_from_yield,
                        spread_duration, yield_from_clean_price, zspread_from_clean_price)
from prism.conventions import DayCount
from prism.curve import NelsonSiegel

CURVE = NelsonSiegel()
SETTLE = date(2026, 12, 4)


def make(**kw):
    base = dict(bond_id="T", issuer="I", sector="NBFC", rating="AA", coupon=0.08,
                issue_date=date(2024, 3, 1), maturity=date(2031, 3, 1), freq=2,
                day_count=DayCount.THIRTY_360)
    base.update(kw)
    return Bond(**base)


def test_par_bond_prices_at_par_on_coupon_date():
    b = make(day_count=DayCount.THIRTY_360)
    settle = date(2026, 9, 1)  # coupon date -> zero accrued
    assert accrued_interest(b, settle) == pytest.approx(0.0)
    assert dirty_price_from_yield(b, settle, 0.08) == pytest.approx(100.0, abs=1e-9)


def test_accrued_interest_30_360_half_period():
    b = make()
    assert accrued_interest(b, date(2026, 12, 1)) == pytest.approx(100 * 0.08 * 90 / 360)


@pytest.mark.parametrize("dc", list(DayCount))
@pytest.mark.parametrize("freq", [1, 2, 4])
def test_yield_round_trip(dc, freq):
    b = make(day_count=dc, freq=freq)
    for y in (0.01, 0.075, 0.18):
        clean = dirty_price_from_yield(b, SETTLE, y) - accrued_interest(b, SETTLE)
        assert yield_from_clean_price(b, SETTLE, clean) == pytest.approx(y, abs=1e-10)


@pytest.mark.parametrize("z_bps", [-20, 0, 85, 450, 2500])
def test_zspread_round_trip(z_bps):
    b = make()
    clean = clean_price_from_zspread(b, SETTLE, CURVE, z_bps / 1e4)[0]
    assert zspread_from_clean_price(b, SETTLE, CURVE, clean) * 1e4 == pytest.approx(z_bps, abs=1e-6)


def test_price_strictly_decreasing_in_spread():
    rng = np.random.default_rng(0)
    for _ in range(50):
        b = make(coupon=float(rng.uniform(0, 0.15)), freq=int(rng.choice([1, 2, 4])),
                 maturity=date(2027 + int(rng.integers(0, 20)), 3, 1))
        z = np.sort(rng.uniform(-0.01, 0.3, 40))
        p = clean_price_from_zspread(b, SETTLE, CURVE, z)
        assert np.all(np.diff(p) < 0)


def test_zero_coupon_bond():
    b = make(coupon=0.0)
    assert accrued_interest(b, SETTLE) == 0.0
    p = clean_price_from_zspread(b, SETTLE, CURVE, 0.01)[0]
    t = (b.maturity - SETTLE).days / 365
    assert p == pytest.approx(100 * np.exp(-(CURVE.zero(t) + 0.01) * t))


def test_bond_maturing_tomorrow():
    b = make(maturity=date(2026, 12, 5))
    p = clean_price_from_zspread(b, SETTLE, CURVE, 0.02)[0]
    assert 99.9 < p + accrued_interest(b, SETTLE) <= 100 + 100 * 0.08 / 2 + 1e-9


def test_spread_duration_positive_and_close_to_tenor_scale():
    b = make()
    d = spread_duration(b, SETTLE, CURVE, 0.015)
    assert 0 < d < (b.maturity - SETTLE).days / 365


@pytest.mark.parametrize("bad", [dict(coupon=-0.01), dict(coupon=float("nan")), dict(rating="ZZZ"),
                                 dict(face=0.0), dict(issue_size_cr=-5.0), dict(freq=3),
                                 dict(maturity=date(2020, 1, 1))])
def test_invalid_term_sheets_rejected(bad):
    with pytest.raises(ValueError):
        make(**bad)


def test_settlement_outside_life_rejected():
    b = make()
    with pytest.raises(ValueError):
        accrued_interest(b, date(2031, 3, 1))
    with pytest.raises(ValueError):
        accrued_interest(b, date(2023, 1, 1))


@pytest.mark.parametrize("price", [0.0, -5.0, float("inf"), float("nan"), 1e6])
def test_absurd_prices_rejected(price):
    with pytest.raises(ValueError):
        zspread_from_clean_price(make(), SETTLE, CURVE, price)
