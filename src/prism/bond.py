"""Fixed-coupon bond term sheet, cash flows and price <-> spread/yield maths."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from .conventions import DayCount, accrual_fraction, act_365f, add_months, coupon_schedule
from .curve import NelsonSiegel

RATINGS: tuple[str, ...] = ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-")
RATING_NOTCH = {r: i for i, r in enumerate(RATINGS)}

# z-spread search bracket (decimal). -5% .. +60% covers anything a real
# fixed-income desk would quote; outside it we refuse rather than guess.
Z_LO, Z_HI = -0.05, 0.60


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issuer: str
    sector: str
    rating: str
    coupon: float                 # annual coupon rate, decimal (0.0825 = 8.25%)
    issue_date: date
    maturity: date
    freq: int = 1
    day_count: DayCount = DayCount.ACT_365F
    face: float = 100.0
    issue_size_cr: float = 500.0  # issue size, INR crore
    subordinated: bool = False
    schedule: tuple[date, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.coupon) and 0.0 <= self.coupon < 1.0):
            raise ValueError(f"{self.bond_id}: coupon must be a decimal rate in [0, 1)")
        if self.rating not in RATING_NOTCH:
            raise ValueError(f"{self.bond_id}: unknown rating {self.rating!r}")
        if not (math.isfinite(self.face) and self.face > 0):
            raise ValueError(f"{self.bond_id}: face must be positive")
        if not (math.isfinite(self.issue_size_cr) and self.issue_size_cr > 0):
            raise ValueError(f"{self.bond_id}: issue size must be positive")
        object.__setattr__(self, "day_count", DayCount(self.day_count))
        object.__setattr__(self, "schedule", coupon_schedule(self.issue_date, self.maturity, self.freq))

    @property
    def notch(self) -> int:
        return RATING_NOTCH[self.rating]


def _check_settle(bond: Bond, settle: date) -> None:
    if settle < bond.issue_date:
        raise ValueError(f"{bond.bond_id}: settlement {settle} before issue {bond.issue_date}")
    if settle >= bond.maturity:
        raise ValueError(f"{bond.bond_id}: settlement {settle} on/after maturity {bond.maturity}")


def _period_start(bond: Bond, i: int) -> date:
    return bond.issue_date if i == 0 else bond.schedule[i - 1]


@lru_cache(maxsize=65536)
def cashflows(bond: Bond, settle: date) -> tuple[np.ndarray, np.ndarray]:
    """Future cash flows strictly after ``settle``: (times in ACT/365F years, amounts)."""
    _check_settle(bond, settle)
    times, amts = [], []
    for i, d in enumerate(bond.schedule):
        if d <= settle:
            continue
        frac = accrual_fraction(bond.day_count, _period_start(bond, i), d, d, bond.freq)
        amt = bond.face * bond.coupon * frac
        if d == bond.maturity:
            amt += bond.face
        times.append(act_365f(settle, d))
        amts.append(amt)
    t = np.array(times)
    a = np.array(amts)
    t.setflags(write=False)
    a.setflags(write=False)
    return t, a


def accrued_interest(bond: Bond, settle: date) -> float:
    _check_settle(bond, settle)
    for i, d in enumerate(bond.schedule):
        if d > settle:
            start = _period_start(bond, i)
            return bond.face * bond.coupon * accrual_fraction(bond.day_count, start, settle, d, bond.freq)
    raise AssertionError("unreachable: settle < maturity guarantees a future coupon")


def dirty_price_from_zspread(bond: Bond, settle: date, curve: NelsonSiegel, z) -> np.ndarray:
    """Dirty price for one or many z-spreads (decimal), continuous compounding.

    Strictly decreasing in z because every cash flow is positive -- this is the
    property that lets a spread interval map *exactly* onto a price interval.
    """
    t, a = cashflows(bond, settle)
    z = np.atleast_1d(np.asarray(z, dtype=float))
    r = curve.zero(t)
    disc = np.exp(-np.outer(z, t) - (r * t)[None, :])
    return disc @ a


def clean_price_from_zspread(bond: Bond, settle: date, curve: NelsonSiegel, z) -> np.ndarray:
    return dirty_price_from_zspread(bond, settle, curve, z) - accrued_interest(bond, settle)


def zspread_from_clean_price(bond: Bond, settle: date, curve: NelsonSiegel, clean: float) -> float:
    if not (math.isfinite(clean) and clean > 0):
        raise ValueError(f"{bond.bond_id}: clean price must be positive and finite")
    f = lambda z: float(clean_price_from_zspread(bond, settle, curve, z)[0]) - clean
    lo, hi = f(Z_LO), f(Z_HI)
    if lo < 0 or hi > 0:
        raise ValueError(f"{bond.bond_id}: price {clean:.4f} implies z-spread outside [{Z_LO}, {Z_HI}]")
    return brentq(f, Z_LO, Z_HI, xtol=1e-12, rtol=1e-12, maxiter=200)


def dirty_price_from_yield(bond: Bond, settle: date, y: float) -> float:
    """Street-convention yield: P = sum CF_k / (1 + y/f)^(w + k).

    Time is counted in coupon *periods*, not calendar years: w is the fraction
    of the current (notional) period still to run. Discounting with ACT/365
    year fractions instead would make a par bond price != 100 on a coupon date.
    """
    _, a = cashflows(bond, settle)
    i = next(k for k, d in enumerate(bond.schedule) if d > settle)
    nxt = bond.schedule[i]
    is_month_end = (nxt + timedelta(days=1)).month != nxt.month
    notional_start = add_months(nxt, -12 // bond.freq, eom=is_month_end)
    w = (nxt - settle).days / (nxt - notional_start).days
    return float(np.sum(a / (1.0 + y / bond.freq) ** (w + np.arange(len(a)))))


def yield_from_clean_price(bond: Bond, settle: date, clean: float) -> float:
    dirty = clean + accrued_interest(bond, settle)
    return brentq(lambda y: dirty_price_from_yield(bond, settle, y) - dirty, -0.5, 2.0, xtol=1e-13)


def spread_duration(bond: Bond, settle: date, curve: NelsonSiegel, z: float, h: float = 1e-5) -> float:
    """-(1/P) dP/dz, central difference. Converts bps errors into price % errors."""
    up, dn = dirty_price_from_zspread(bond, settle, curve, [z + h, z - h])
    mid = dirty_price_from_zspread(bond, settle, curve, z)[0]
    return float(-(up - dn) / (2 * h) / mid)
