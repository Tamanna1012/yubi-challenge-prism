"""Spread models: desk baseline, gradient-boosted structural model with
empirical-Bayes issuer pooling, a heteroscedastic scale model, and the
covariate-shift (liquid -> illiquid) density-ratio model."""
from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeWarning
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

TENOR_BUCKETS = np.array([0.0, 1.0, 3.0, 5.0, 10.0, np.inf])


class MatrixPricer:
    """Industry baseline ("matrix pricing"): median log-spread per (rating, tenor bucket).

    Falls back to the rating median, then the global median, when a cell is empty.
    """

    def fit(self, notch: np.ndarray, tenor: np.ndarray, y: np.ndarray) -> "MatrixPricer":
        b = np.searchsorted(TENOR_BUCKETS, tenor, side="right") - 1
        cells, by_notch = defaultdict(list), defaultdict(list)
        for n_, b_, y_ in zip(notch, b, y):
            cells[(int(n_), int(b_))].append(y_)
            by_notch[int(n_)].append(y_)
        self.cell_ = {k: float(np.median(v)) for k, v in cells.items()}
        self.notch_ = {k: float(np.median(v)) for k, v in by_notch.items()}
        self.global_ = float(np.median(y))
        return self

    def predict(self, notch: np.ndarray, tenor: np.ndarray) -> np.ndarray:
        b = np.searchsorted(TENOR_BUCKETS, tenor, side="right") - 1
        out = np.empty(len(notch))
        for i, (n_, b_) in enumerate(zip(notch, b)):
            out[i] = self.cell_.get((int(n_), int(b_)), self.notch_.get(int(n_), self.global_))
        return out


class EmpiricalBayesIssuer:
    """Partial pooling of residuals by issuer (random-effects / James-Stein shrinkage).

    u_issuer = k * mean_resid,  k = n tau^2 / (n tau^2 + sigma^2)

    sigma^2: within-issuer residual variance, tau^2: between-issuer variance
    (method of moments). An issuer with one noisy comparable is barely moved;
    one with many consistent comparables gets nearly its full mean residual.
    """

    def fit(self, r: np.ndarray, issuers: list[str]) -> "EmpiricalBayesIssuer":
        groups = defaultdict(list)
        for v, g in zip(r, issuers):
            groups[g].append(v)
        within = [np.var(v, ddof=1) * (len(v) - 1) for v in groups.values() if len(v) > 1]
        dof = sum(len(v) - 1 for v in groups.values() if len(v) > 1)
        self.sigma2_ = float(np.sum(within) / dof) if dof > 0 else float(np.var(r))
        means = np.array([np.mean(v) for v in groups.values()])
        ns = np.array([len(v) for v in groups.values()])
        self.tau2_ = float(max(0.0, np.var(means) - np.mean(self.sigma2_ / ns))) if len(means) > 1 else 0.0
        self.sum_ = {g: float(np.sum(v)) for g, v in groups.items()}
        self.cnt_ = {g: len(v) for g, v in groups.items()}
        return self

    def _shrink(self, s: np.ndarray, n: np.ndarray) -> np.ndarray:
        n = n.astype(float)
        k = n * self.tau2_ / (n * self.tau2_ + self.sigma2_ + 1e-12)
        return np.where(n > 0, k * s / np.maximum(n, 1.0), 0.0)

    def effects(self, issuers: list[str]) -> tuple[np.ndarray, np.ndarray]:
        s = np.array([self.sum_.get(g, 0.0) for g in issuers])
        n = np.array([self.cnt_.get(g, 0) for g in issuers])
        return self._shrink(s, n), n

    def loo_effects(self, r: np.ndarray, issuers: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Leave-one-out effects, so a bond never 'sees' its own residual."""
        s = np.array([self.sum_[g] for g in issuers]) - r
        n = np.array([self.cnt_[g] for g in issuers]) - 1
        return self._shrink(s, n), n


@dataclass
class SpreadModelConfig:
    n_estimators: int = 150
    learning_rate: float = 0.08
    max_depth: int = 3
    subsample: float = 0.8
    n_folds: int = 5
    seed: int = 0


class SpreadModel:
    """log-spread  ~  GBM(term sheet)  +  EB issuer effect,  with scale sigma(x).

    Modelling log-spread (not spread) makes every output spread strictly
    positive and turns the multiplicative issuer/rating structure additive.
    Huber loss keeps residual fat-finger marks from dragging the fit.
    The issuer effect is learned from *out-of-fold* residuals (cross-fitting):
    in-sample GBM residuals are shrunk toward zero by overfitting and would
    make the issuer effects -- and the scale model -- look better than they are.
    """

    def __init__(self, cfg: SpreadModelConfig | None = None):
        self.cfg = cfg or SpreadModelConfig()

    def _gbm(self) -> GradientBoostingRegressor:
        c = self.cfg
        return GradientBoostingRegressor(
            loss="huber", n_estimators=c.n_estimators, learning_rate=c.learning_rate,
            max_depth=c.max_depth, subsample=c.subsample, random_state=c.seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, issuers: list[str]) -> "SpreadModel":
        n = len(y)
        if n < 10:
            raise ValueError(f"need at least 10 training bonds, got {n}")
        oof = np.empty(n)
        kf = KFold(n_splits=min(self.cfg.n_folds, n), shuffle=True, random_state=self.cfg.seed)
        for tr, te in kf.split(X):
            oof[te] = self._gbm().fit(X[tr], y[tr]).predict(X[te])
        r = y - oof
        self.eb_ = EmpiricalBayesIssuer().fit(r, issuers)
        loo_u, loo_n = self.eb_.loo_effects(r, issuers)
        e = r - loo_u
        Z = np.column_stack([X, np.log1p(loo_n)])
        self.scale_ = GradientBoostingRegressor(
            loss="squared_error", n_estimators=80, learning_rate=0.08, max_depth=2,
            subsample=0.8, random_state=self.cfg.seed,
        ).fit(Z, np.log(np.abs(e) + 1e-3))
        self.sigma_floor_ = float(np.quantile(np.exp(self.scale_.predict(Z)), 0.05))
        self.gbm_ = self._gbm().fit(X, y)
        return self

    def predict(self, X: np.ndarray, issuers: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (mu log-spread, sigma scale, number of issuer comparables)."""
        u, n = self.eb_.effects(issuers)
        mu = self.gbm_.predict(X) + u
        sigma = np.maximum(np.exp(self.scale_.predict(np.column_stack([X, np.log1p(n)]))), self.sigma_floor_)
        return mu, sigma, n


class ShiftWeights:
    """Density ratio w(x) = p(illiquid|x) / p(liquid|x) via a probabilistic classifier.

    Clipped to [w_min, w_max]: unclipped ratios from a near-separable classifier
    explode, collapsing the effective calibration sample to a handful of points.
    """

    def __init__(self, w_min: float = 0.1, w_max: float = 10.0, seed: int = 0):
        self.w_min, self.w_max, self.seed = w_min, w_max, seed
        self.uniform_ = True

    def fit(self, X_liquid: np.ndarray, X_target: np.ndarray) -> "ShiftWeights":
        if len(X_liquid) < 5 or len(X_target) < 5:
            self.uniform_ = True
            return self
        X = np.vstack([X_liquid, X_target])
        lab = np.r_[np.zeros(len(X_liquid)), np.ones(len(X_target))]
        self.scaler_ = StandardScaler().fit(X)
        with warnings.catch_warnings():
            # sklearn 1.5.2 passes a deprecated 'iprint' option to newer SciPy; harmless.
            warnings.simplefilter("ignore", category=OptimizeWarning)
            self.clf_ = LogisticRegression(C=1.0, max_iter=2000, random_state=self.seed).fit(
                self.scaler_.transform(X), lab)
        self.prior_ = len(X_liquid) / len(X_target)  # undo class-size imbalance
        self.uniform_ = False
        return self

    def weight(self, X: np.ndarray) -> np.ndarray:
        if self.uniform_:
            return np.ones(len(X))
        p = self.clf_.predict_proba(self.scaler_.transform(X))[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.clip(p / (1 - p) * self.prior_, self.w_min, self.w_max)
