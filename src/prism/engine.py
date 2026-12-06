"""PRISM valuation engine: observed liquid marks in, calibrated marks for illiquid bonds out.

Pipeline
  1. price -> z-spread for every liquid mark (quarantining unusable inputs)
  2. split liquid bonds into TRAIN / CALIBRATION (disjoint, seeded)
  3. TRAIN:  fit log-spread model mu(x) + issuer pooling + scale sigma(x)
  4. CAL:    nonconformity scores  |y - mu(x)| / sigma(x)
  5. SHIFT:  density ratio liquid -> inventory to be marked, weights on CAL
  6. VALUE:  per bond and level: q = weighted conformal quantile,
             log-spread interval mu +/- q sigma  -> spread interval -> price interval
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .bond import Bond, accrued_interest, clean_price_from_zspread, zspread_from_clean_price
from .conformal import ConformalCalibrator
from .curve import NelsonSiegel
from .features import FeatureBuilder
from .models import MatrixPricer, ShiftWeights, SpreadModel, SpreadModelConfig

MIN_SPREAD_BPS = 1.0  # log-model domain; marks at/under this are quarantined, not clipped


@dataclass
class EngineConfig:
    cal_fraction: float = 0.4
    levels: tuple[float, ...] = (0.80, 0.90, 0.95)
    weighted: bool = True
    seed: int = 0
    min_train: int = 10
    min_cal: int = 8
    model: SpreadModelConfig = field(default_factory=SpreadModelConfig)


@dataclass(frozen=True)
class Interval:
    level: float
    spread_lo_bps: float
    spread_hi_bps: float
    price_lo: float
    price_hi: float
    bounded: bool


@dataclass(frozen=True)
class Valuation:
    bond_id: str
    spread_bps: float
    clean_price: float
    accrued: float
    sigma: float
    issuer_comps: int
    shift_weight: float
    grade: str
    intervals: tuple[Interval, ...]

    def interval(self, level: float) -> Interval:
        for iv in self.intervals:
            if math.isclose(iv.level, level):
                return iv
        raise KeyError(level)


class ValuationEngine:
    def __init__(self, curve: NelsonSiegel, settle: date, config: EngineConfig | None = None):
        self.curve = curve
        self.settle = settle
        self.cfg = config or EngineConfig()
        self.quarantined_: list[tuple[str, str]] = []

    # ------------------------------------------------------------------ fit
    def fit(self, bonds: list[Bond], clean_prices, inventory: list[Bond] | None = None) -> "ValuationEngine":
        """``bonds``/``clean_prices``: liquid marks. ``inventory``: bonds that will be
        valued (used only through their term sheets, to estimate covariate shift)."""
        prices = np.asarray(clean_prices, dtype=float)
        if len(bonds) != len(prices):
            raise ValueError("bonds and clean_prices must have equal length")
        if len({b.bond_id for b in bonds}) != len(bonds):
            raise ValueError("duplicate bond_id in market data")
        self.quarantined_ = []
        keep, ys = [], []
        for b, p in zip(bonds, prices):
            try:
                z = zspread_from_clean_price(b, self.settle, self.curve, float(p))
            except ValueError as exc:
                self.quarantined_.append((b.bond_id, str(exc)))
                continue
            if z * 1e4 <= MIN_SPREAD_BPS:
                self.quarantined_.append((b.bond_id, f"spread {z * 1e4:.1f}bp below model floor"))
                continue
            keep.append(b)
            ys.append(math.log(z * 1e4))
        n = len(keep)
        n_cal = int(round(n * self.cfg.cal_fraction))
        if n - n_cal < self.cfg.min_train or n_cal < self.cfg.min_cal:
            raise ValueError(f"only {n} usable liquid marks; need >= {self.cfg.min_train + self.cfg.min_cal}")
        y = np.array(ys)
        perm = np.random.default_rng(self.cfg.seed).permutation(n)
        cal_i, tr_i = np.sort(perm[:n_cal]), np.sort(perm[n_cal:])

        self.features_ = FeatureBuilder(self.settle).fit([keep[i] for i in tr_i])
        X = self.features_.transform(keep)
        issuers = [b.issuer for b in keep]
        self.model_ = SpreadModel(self.cfg.model).fit(X[tr_i], y[tr_i], [issuers[i] for i in tr_i])
        mu, sig, _ = self.model_.predict(X[cal_i], [issuers[i] for i in cal_i])
        scores = np.abs(y[cal_i] - mu) / sig

        self.shift_ = ShiftWeights(seed=self.cfg.seed)
        if self.cfg.weighted and inventory:
            known = {b.bond_id for b in keep}
            target = [b for b in inventory if b.bond_id not in known]
            if target:
                self.shift_.fit(X, self.features_.transform(target))
        self.calibrator_ = ConformalCalibrator().fit(scores, self.shift_.weight(X[cal_i]))

        tenor = X[:, 1]
        self.baseline_ = MatrixPricer().fit(X[:, 0], tenor, y)  # baseline gets ALL liquid data
        self.n_train_, self.n_cal_ = len(tr_i), n_cal
        return self

    # ---------------------------------------------------------------- value
    def predict_arrays(self, bonds: list[Bond], levels=None) -> dict[str, np.ndarray]:
        """Vectorised core: log-spread centre, scale and per-level quantiles."""
        levels = tuple(float(v) for v in (self.cfg.levels if levels is None else levels))
        if not levels or any(not 0.0 < v < 1.0 for v in levels):
            raise ValueError("confidence levels must be in (0, 1)")
        X = self.features_.transform(bonds)
        mu, sigma, comps = self.model_.predict(X, [b.issuer for b in bonds])
        w = self.shift_.weight(X)
        q = np.vstack([self.calibrator_.quantile(1.0 - lv, w) for lv in levels])
        return {"mu": mu, "sigma": sigma, "comps": comps, "w": w, "q": q,
                "levels": np.array(levels), "baseline": self.baseline_.predict(X[:, 0], X[:, 1]),
                "mu_no_issuer": self.model_.gbm_.predict(X)}

    def value(self, bonds: list[Bond], levels=None) -> list[Valuation]:
        a = self.predict_arrays(bonds, levels)
        out = []
        for k, b in enumerate(bonds):
            mu, sg = a["mu"][k], a["sigma"][k]
            lo_s = np.exp(mu - a["q"][:, k] * sg)          # bps; q=inf -> 0
            hi_s = np.exp(mu + a["q"][:, k] * sg)          # bps; q=inf -> inf
            pt_s = float(np.exp(mu))
            zs = np.r_[pt_s, lo_s, np.where(np.isfinite(hi_s), hi_s, 0.0)] / 1e4
            prices = clean_price_from_zspread(b, self.settle, self.curve, zs)
            ai = accrued_interest(b, self.settle)
            m = len(a["levels"])
            ivs = []
            for j, lv in enumerate(a["levels"]):
                bounded = bool(np.isfinite(hi_s[j]))
                ivs.append(Interval(
                    level=float(lv), spread_lo_bps=float(lo_s[j]), spread_hi_bps=float(hi_s[j]),
                    price_lo=float(prices[1 + m + j]) if bounded else 0.0,   # +inf spread -> worthless
                    price_hi=float(prices[1 + j]), bounded=bounded,
                ))
            p = float(prices[0])
            ref = next((iv for iv in ivs if math.isclose(iv.level, 0.90)), ivs[-1])
            rel = (ref.price_hi - ref.price_lo) / (2 * p) if ref.bounded else math.inf
            grade = "A" if rel < 0.01 else "B" if rel < 0.03 else "C"
            out.append(Valuation(b.bond_id, pt_s, p, ai, float(sg), int(a["comps"][k]),
                                 float(a["w"][k]), grade, tuple(ivs)))
        return out
