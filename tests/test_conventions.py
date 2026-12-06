from datetime import date

import pytest

from prism.conventions import DayCount, accrual_fraction, add_months, coupon_schedule, thirty_360


def test_thirty_360_known_values():
    assert thirty_360(date(2026, 1, 31), date(2026, 2, 28)) == pytest.approx(28 / 360)
    assert thirty_360(date(2026, 1, 30), date(2026, 3, 31)) == pytest.approx(60 / 360)  # d2=31 -> 30
    assert thirty_360(date(2026, 1, 1), date(2027, 1, 1)) == pytest.approx(1.0)


def test_act_365f():
    assert accrual_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2025, 1, 1), date(2025, 1, 1), 1) == pytest.approx(366 / 365)


def test_icma_full_period_is_exactly_one_coupon():
    for freq in (1, 2, 4, 12):
        end = date(2027, 6, 30)
        start = add_months(end, -12 // freq, eom=True)
        assert accrual_fraction(DayCount.ACT_ACT_ICMA, start, end, end, freq) * freq == pytest.approx(1.0)


def test_add_months_clamps_and_eom():
    assert add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2026, 2, 28), 1, eom=True) == date(2026, 3, 31)
    assert add_months(date(2026, 2, 28), 1, eom=False) == date(2026, 3, 28)


def test_schedule_ends_on_maturity_sorted_and_no_drift():
    s = coupon_schedule(date(2020, 3, 15), date(2030, 8, 31), 2)
    assert s[-1] == date(2030, 8, 31)
    assert list(s) == sorted(s) and len(set(s)) == len(s)
    # end-of-month maturity: every coupon must stay on a month end (no 31->28->28 drift)
    assert all(add_months(d, 0) == d and d.day >= 28 for d in s)
    assert date(2029, 8, 31) in s and date(2030, 2, 28) in s


def test_short_first_stub():
    s = coupon_schedule(date(2026, 5, 1), date(2028, 1, 15), 1)
    assert s == (date(2027, 1, 15), date(2028, 1, 15))


@pytest.mark.parametrize("freq", [0, 3, 5, 6])
def test_bad_frequency_rejected(freq):
    with pytest.raises(ValueError):
        coupon_schedule(date(2020, 1, 1), date(2030, 1, 1), freq)


def test_maturity_before_issue_rejected():
    with pytest.raises(ValueError):
        coupon_schedule(date(2030, 1, 1), date(2020, 1, 1), 2)
