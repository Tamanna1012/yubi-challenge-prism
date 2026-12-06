"""Day-count conventions and coupon schedule generation.

All dates are unadjusted (no business-day roll). This is a deliberate scope
decision: valuation of illiquid paper is dominated by spread uncertainty
(tens of bps), while holiday adjustment moves accrued interest by <0.01 of a
price point. The calendar hook is isolated here so it can be added later.
"""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    THIRTY_360 = "30/360"        # US bond basis (ISDA 30/360)
    ACT_365F = "ACT/365F"        # Indian corporate bond market default
    ACT_ACT_ICMA = "ACT/ACT-ICMA"  # Euro / sovereign style


def _is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift a date by whole months, clamping to the last valid day.

    If ``eom`` is set and ``d`` is a month end, the result is a month end too
    (end-of-month rule used for bonds maturing on the last day of a month).
    """
    total = d.year * 12 + (d.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    last = calendar.monthrange(y, m)[1]
    day = last if (eom and _is_month_end(d)) else min(d.day, last)
    return date(y, m, day)


def thirty_360(d1: date, d2: date) -> float:
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and dd1 == 30:
        dd2 = 30
    days = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)
    return days / 360.0


def act_365f(d1: date, d2: date) -> float:
    return (d2 - d1).days / 365.0


def accrual_fraction(dc: DayCount, start: date, end: date, period_end: date, freq: int) -> float:
    """Year fraction of [start, end] inside the coupon period ending ``period_end``.

    For ACT/ACT-ICMA the denominator is the *notional regular* period that ends
    on ``period_end``, which makes short/long first stubs come out correctly.
    """
    if end < start:
        raise ValueError(f"accrual end {end} before start {start}")
    if dc is DayCount.THIRTY_360:
        return thirty_360(start, end)
    if dc is DayCount.ACT_365F:
        return act_365f(start, end)
    if dc is DayCount.ACT_ACT_ICMA:
        step = 12 // freq
        notional_start = add_months(period_end, -step, eom=_is_month_end(period_end))
        period_days = (period_end - notional_start).days
        return (end - start).days / (period_days * freq)
    raise ValueError(f"unsupported day count {dc}")


def coupon_schedule(issue: date, maturity: date, freq: int) -> tuple[date, ...]:
    """Coupon dates strictly after ``issue``, generated backward from maturity.

    Each date is derived directly from maturity (not by repeated stepping) so
    month-end clamping can never drift (e.g. 31-Aug -> 28-Feb -> 28-Aug bug).
    Any irregular period becomes a short first stub, the market convention.
    """
    if freq not in (1, 2, 4, 12):
        raise ValueError(f"coupon frequency must be 1, 2, 4 or 12, got {freq}")
    if maturity <= issue:
        raise ValueError("maturity must be after issue date")
    step = 12 // freq
    eom = _is_month_end(maturity)
    dates = []
    k = 0
    while True:
        d = add_months(maturity, -k * step, eom=eom)
        if d <= issue:
            break
        dates.append(d)
        k += 1
    return tuple(reversed(dates))
