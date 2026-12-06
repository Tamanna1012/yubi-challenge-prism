"""Risk-free zero curve (Nelson-Siegel, continuously compounded)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NelsonSiegel:
    """z(t) = b0 + b1 * f(t) + b2 * (f(t) - e^{-t/tau}),  f(t) = (1 - e^{-t/tau}) / (t/tau).

    Defaults approximate an INR G-Sec curve (~6.0% short end, ~6.9% long end).
    Nelson-Siegel is used instead of a bootstrapped spline because it is smooth,
    has 4 interpretable parameters (level/slope/curvature/decay) and cannot
    produce the oscillating forwards a sparse bootstrap gives.
    """

    beta0: float = 0.070
    beta1: float = -0.010
    beta2: float = 0.004
    tau: float = 2.0

    def __post_init__(self) -> None:
        if self.tau <= 0:
            raise ValueError("tau must be positive")

    def zero(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        x = np.maximum(t, 1e-10) / self.tau
        e = np.exp(-x)
        f = (1.0 - e) / x  # -> 1 as t -> 0, so z(0) = b0 + b1 (finite)
        return self.beta0 + self.beta1 * f + self.beta2 * (f - e)

    def shifted(self, bps: float) -> "NelsonSiegel":
        return NelsonSiegel(self.beta0 + bps / 1e4, self.beta1, self.beta2, self.tau)
