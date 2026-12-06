import math

import numpy as np

from prism.__main__ import main
from prism.evaluate import backtest_observed, wilson
from prism.io_csv import write_market_csv
from prism.market import MarketConfig, generate_universe


def test_wilson_interval_contains_rate_and_is_bounded():
    lo, hi = wilson(90, 100)
    assert 0 <= lo < 0.9 < hi <= 1
    lo, hi = wilson(0, 10)
    assert lo == 0 or math.isclose(lo, 0, abs_tol=1e-12)
    assert math.isnan(wilson(0, 0)[0])


def test_backtest_uses_only_observed_marks():
    uni = generate_universe(MarketConfig(seed=31, n_issuers=200))
    prices = uni.observed_clean.copy()
    bt = backtest_observed(uni.bonds, prices, uni.settle, uni.curve, n_splits=2)
    n_traded = int((~np.isnan(prices)).sum())
    assert bt["n_scored"] == 2 * round(n_traded * 0.2)
    for lv, c in bt["coverage"].items():
        assert 0.0 <= c <= 1.0
        lo, hi = bt["coverage_ci95"][lv]
        assert lo <= c <= hi
    assert bt["coverage"]["0.95"] >= bt["coverage"]["0.8"]  # nested intervals


def test_cli_backtest(tmp_path, capsys):
    uni = generate_universe(MarketConfig(seed=32, n_issuers=150))
    write_market_csv(uni, tmp_path / "m.csv")
    assert main(["backtest", "--market", str(tmp_path / "m.csv"), "--splits", "2"]) == 0
    assert "interval covered" in capsys.readouterr().out
