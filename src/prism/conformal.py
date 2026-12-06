"""(Weighted) split-conformal calibration.

Guarantee (Vovk et al.; Tibshirani et al. 2019, "Conformal Prediction Under
Covariate Shift"): if calibration and test points are exchangeable after
re-weighting by the likelihood ratio w(x) = dP_test(x) / dP_cal(x), then

    P( |y - mu(x)| / sigma(x) <= q_alpha(x) ) >= 1 - alpha

in finite samples, with no assumption on the model being correct. With all
weights equal to one this reduces to ordinary split conformal, where
q = the ceil((n+1)(1-alpha))-th smallest calibration score.
"""
from __future__ import annotations

import numpy as np


class ConformalCalibrator:
    def __init__(self) -> None:
        self.scores_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self._cum: np.ndarray | None = None

    def fit(self, scores: np.ndarray, weights: np.ndarray | None = None) -> "ConformalCalibrator":
        scores = np.asarray(scores, dtype=float)
        if scores.ndim != 1 or len(scores) == 0:
            raise ValueError("need a non-empty 1-D array of calibration scores")
        if not np.all(np.isfinite(scores)) or np.any(scores < 0):
            raise ValueError("calibration scores must be finite and non-negative")
        w = np.ones_like(scores) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != scores.shape or np.any(~np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("weights must be positive, finite and match scores")
        order = np.argsort(scores, kind="stable")
        self.scores_ = scores[order]
        self.weights_ = w[order]
        self._cum = np.cumsum(self.weights_)
        return self

    @property
    def n(self) -> int:
        return 0 if self.scores_ is None else len(self.scores_)

    def effective_sample_size(self) -> float:
        w = self.weights_
        return float(w.sum() ** 2 / np.sum(w ** 2))

    def quantile(self, alpha: float, test_weights=None) -> np.ndarray:
        """Per-test-point score quantile. ``inf`` when the guarantee needs an unbounded set.

        The test point's own weight is placed on a +inf score (the conformal
        "worst case"), which is what makes the bound finite-sample valid.
        """
        if self.scores_ is None:
            raise RuntimeError("calibrator not fitted")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        tw = np.atleast_1d(np.ones(1) if test_weights is None else np.asarray(test_weights, dtype=float))
        total = self._cum[-1] + tw
        threshold = (1.0 - alpha) * total * (1.0 - 1e-12)  # tolerance for float summation
        idx = np.searchsorted(self._cum, threshold, side="left")
        out = np.full(tw.shape, np.inf)
        ok = idx < self.n
        out[ok] = self.scores_[idx[ok]]
        return out
