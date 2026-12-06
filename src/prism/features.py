"""Term-sheet -> numeric feature matrix."""
from __future__ import annotations

from datetime import date

import numpy as np

from .bond import Bond

BASE_FEATURES = ("notch", "tenor", "log1p_tenor", "coupon_pct", "log_size", "subordinated", "age", "freq")


class FeatureBuilder:
    """Stateless numeric features + sector one-hot learned at fit time.

    A sector never seen in training maps to an all-zero one-hot row: the model
    then falls back to the rating/tenor structure instead of crashing, and the
    shift-weight model sees that bond as unusual and widens its interval.
    """

    def __init__(self, settle: date):
        self.settle = settle
        self.sectors_: tuple[str, ...] = ()

    def fit(self, bonds: list[Bond]) -> "FeatureBuilder":
        self.sectors_ = tuple(sorted({b.sector for b in bonds}))
        return self

    @property
    def names(self) -> tuple[str, ...]:
        return BASE_FEATURES + tuple(f"sector={s}" for s in self.sectors_)

    def transform(self, bonds: list[Bond]) -> np.ndarray:
        idx = {s: i for i, s in enumerate(self.sectors_)}
        X = np.zeros((len(bonds), len(BASE_FEATURES) + len(self.sectors_)))
        for r, b in enumerate(bonds):
            tenor = (b.maturity - self.settle).days / 365.0
            X[r, :8] = (
                b.notch, tenor, np.log1p(tenor), b.coupon * 100.0, np.log(b.issue_size_cr),
                float(b.subordinated), (self.settle - b.issue_date).days / 365.0, b.freq,
            )
            j = idx.get(b.sector)
            if j is not None:
                X[r, 8 + j] = 1.0
        return X
