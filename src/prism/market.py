"""Synthetic Indian corporate-bond market with a *known* ground truth.

Real illiquid bonds have no true price to score against, so the engine is
evaluated on a simulated market whose data-generating process mimics the
structure seen in INR corporate credit:

* spread level grows exponentially with rating notch;
* credit-curve slope depends on rating (upward for AAA, flat/inverted for BBB);
* sector premia, subordination premium, small-issue liquidity premium;
* a latent multiplicative *issuer* effect shared by all bonds of an issuer
  (this is what "comparables" exploit);
* liquidity is NOT random: large, highly rated, short bonds trade more, so the
  illiquid set is covariate-shifted relative to the liquid training set;
* trade prints are noisy and occasionally fat-fingered (outliers).

The generator is driven entirely by a seed, so every benchmark is reproducible
and new seeds give genuinely out-of-sample universes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from .bond import RATINGS, Bond, clean_price_from_zspread
from .conventions import DayCount, add_months
from .curve import NelsonSiegel

SECTOR_PREMIUM_BPS = {
    "PSU": -15.0,
    "Financials": 0.0,
    "NBFC": 40.0,
    "Infrastructure": 20.0,
    "Manufacturing": 10.0,
    "Real Estate": 65.0,
}
RATING_WEIGHTS = np.array([0.14, 0.10, 0.14, 0.12, 0.12, 0.11, 0.09, 0.07, 0.06, 0.05])
REGIMES = {
    "normal": {"level": 1.0, "noise": 1.0, "curve_shift_bps": 0.0},
    "stress": {"level": 1.7, "noise": 1.6, "curve_shift_bps": 75.0},
}


@dataclass
class MarketConfig:
    seed: int = 7
    n_issuers: int = 320
    max_bonds_per_issuer: int = 8
    regime: str = "normal"
    settle: date = date(2026, 12, 4)
    obs_noise_bps: float = 6.0       # bid/ask + print noise, per trade
    outlier_prob: float = 0.05       # probability a single print is a fat-finger
    issuer_effect_sd: float = 0.20   # log-scale issuer dispersion
    idio_sd: float = 0.05            # log-scale bond-level noise not explained by anything


@dataclass
class Universe:
    bonds: list[Bond]
    true_spread_bps: np.ndarray
    liquid: np.ndarray                # bool mask: bond has trade prints
    observed_clean: np.ndarray        # NaN where illiquid
    true_clean: np.ndarray
    curve: NelsonSiegel
    settle: date
    config: MarketConfig = field(repr=False)

    @property
    def liquid_idx(self) -> np.ndarray:
        return np.flatnonzero(self.liquid)

    @property
    def illiquid_idx(self) -> np.ndarray:
        return np.flatnonzero(~self.liquid)


def structural_spread_bps(notch, tenor, sector_prem, subordinated, size_cr, coupon_gap, level):
    """Deterministic part of the spread (bps), before issuer and idio effects."""
    base = 45.0 * np.exp(0.28 * notch)
    slope = 30.0 - 6.5 * notch                     # credit-curve slope per log-year
    liq = 35.0 * np.clip(np.log(2000.0 / size_cr) / np.log(40.0), 0.0, 1.0)
    sub = np.where(subordinated, 0.35 * base, 0.0)
    cpn = 2.0 * np.abs(coupon_gap) * 100.0         # off-par coupons trade slightly wider
    s = base + slope * np.log1p(tenor) + sector_prem + liq + sub + cpn
    return level * np.maximum(s, 8.0)


def generate_universe(cfg: MarketConfig | None = None) -> Universe:
    cfg = cfg or MarketConfig()
    if cfg.regime not in REGIMES:
        raise ValueError(f"unknown regime {cfg.regime!r}")
    reg = REGIMES[cfg.regime]
    rng = np.random.default_rng(cfg.seed)
    curve = NelsonSiegel().shifted(reg["curve_shift_bps"])
    settle = cfg.settle
    sectors = list(SECTOR_PREMIUM_BPS)

    bonds: list[Bond] = []
    true_s: list[float] = []
    for k in range(cfg.n_issuers):
        notch = int(rng.choice(len(RATINGS), p=RATING_WEIGHTS))
        sector = sectors[int(rng.integers(len(sectors)))]
        issuer_eff = rng.normal(0.0, cfg.issuer_effect_sd)
        issuer = f"ISS{k:04d}"
        n_b = int(rng.integers(1, cfg.max_bonds_per_issuer + 1))
        for j in range(n_b):
            remaining_m = int(rng.integers(4, 15 * 12))          # 4 months .. 15 years
            orig_extra_m = int(rng.integers(0, 8 * 12))
            maturity = add_months(settle, remaining_m)
            if rng.random() < 0.2:  # month-end maturities exercise the end-of-month rule
                maturity = add_months(date(maturity.year, maturity.month, 1), 1) - timedelta(days=1)
            issue = add_months(maturity, -(remaining_m + orig_extra_m))
            if issue >= settle:
                issue = add_months(settle, -1)
            freq = int(rng.choice([1, 2, 4], p=[0.6, 0.3, 0.1]))
            # index into the enum: rng.choice(list(DayCount)) stringifies members to
            # 'DayCount.ACT_365F' (the name), which is not a valid DayCount value.
            dc = list(DayCount)[int(rng.choice(3, p=[0.15, 0.7, 0.15]))]
            size = float(np.exp(rng.normal(np.log(300.0), 1.0)))
            size = float(np.clip(size, 10.0, 10000.0))
            sub = bool(rng.random() < (0.25 if sector in ("Financials", "NBFC") else 0.05))
            tenor = (maturity - settle).days / 365.0
            fair_cpn = float(curve.zero(max(tenor, 0.25))) + 0.01 * (1.0 + 0.4 * notch)
            coupon = round(max(0.0, fair_cpn + rng.normal(0.0, 0.008)) * 400) / 400  # 0.25% grid
            s = structural_spread_bps(notch, tenor, SECTOR_PREMIUM_BPS[sector], sub, size,
                                      coupon - fair_cpn, reg["level"])
            s = float(s * np.exp(issuer_eff + rng.normal(0.0, cfg.idio_sd)))
            bonds.append(Bond(
                bond_id=f"{issuer}-B{j}", issuer=issuer, sector=sector, rating=RATINGS[notch],
                coupon=coupon, issue_date=issue, maturity=maturity, freq=freq,
                day_count=DayCount(dc), issue_size_cr=round(size, 1), subordinated=sub,
            ))
            true_s.append(s)

    true_s_arr = np.array(true_s)
    n = len(bonds)
    notch = np.array([b.notch for b in bonds])
    tenor = np.array([(b.maturity - settle).days / 365.0 for b in bonds])
    size = np.array([b.issue_size_cr for b in bonds])
    logit = -0.6 + 0.9 * np.log(size / 300.0) + 0.5 * (notch <= 3) - 0.08 * tenor
    liquid = rng.random(n) < 1.0 / (1.0 + np.exp(-logit))

    true_clean = np.array([
        clean_price_from_zspread(b, settle, curve, s / 1e4)[0] for b, s in zip(bonds, true_s_arr)
    ])
    observed = np.full(n, np.nan)
    noise_bps = cfg.obs_noise_bps * reg["noise"]
    for i in np.flatnonzero(liquid):
        n_trades = 1 + int(rng.poisson(3))
        prints = true_s_arr[i] + rng.normal(0.0, noise_bps, n_trades)
        bad = rng.random(n_trades) < cfg.outlier_prob
        prints[bad] += rng.choice([-1.0, 1.0], bad.sum()) * rng.uniform(60, 200, bad.sum())
        mark_bps = float(np.median(prints))  # desk convention: median print, robust to fat-fingers
        observed[i] = clean_price_from_zspread(bonds[i], settle, curve, mark_bps / 1e4)[0]

    return Universe(bonds, true_s_arr, liquid, observed, true_clean, curve, settle, cfg)
