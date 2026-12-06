import math

import numpy as np
import pytest

from prism.conformal import ConformalCalibrator


@pytest.mark.parametrize("n", [9, 50, 199])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2, 0.5])
def test_uniform_weights_equal_textbook_split_conformal(n, alpha):
    s = np.random.default_rng(n).exponential(size=n)
    k = math.ceil((n + 1) * (1 - alpha))
    expected = np.inf if k > n else np.sort(s)[k - 1]
    assert ConformalCalibrator().fit(s).quantile(alpha)[0] == expected


def test_quantile_monotone_in_alpha():
    c = ConformalCalibrator().fit(np.random.default_rng(1).normal(size=300) ** 2)
    qs = [c.quantile(a)[0] for a in (0.5, 0.3, 0.2, 0.1, 0.05, 0.01)]
    assert all(a <= b for a, b in zip(qs, qs[1:]))


def test_heavy_test_weight_gives_unbounded_set():
    c = ConformalCalibrator().fit(np.arange(1.0, 21.0))
    assert np.isinf(c.quantile(0.1, test_weights=[1000.0])[0])


def test_marginal_coverage_guarantee_holds_empirically():
    rng = np.random.default_rng(7)
    hits = []
    for _ in range(2000):
        s = np.abs(rng.standard_t(3, size=31))
        q = ConformalCalibrator().fit(s[:30]).quantile(0.1)[0]
        hits.append(s[30] <= q)
    # exact coverage is ceil(31*0.9)/31 = 0.903; 3-sigma binomial band
    assert np.mean(hits) >= 0.9 - 3 * math.sqrt(0.09 / 2000)


@pytest.mark.parametrize("bad", [[], [1.0, np.nan], [-1.0, 2.0], [1.0, np.inf]])
def test_bad_scores_rejected(bad):
    with pytest.raises(ValueError):
        ConformalCalibrator().fit(np.array(bad))


def test_bad_alpha_rejected():
    c = ConformalCalibrator().fit(np.ones(10))
    for a in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            c.quantile(a)
