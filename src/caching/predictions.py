"""Next-arrival predictions and the two directions of error.

For each request time ``t``, ``y_t`` is the true next time the same page
appears (``n`` if it never returns; see ``next_occurrence``). A predictor
outputs ``h_t``. The two directions are not the same mistake:

* ``η+ = Σ max(h_t - y_t, 0)`` — predicted *later* than the truth. The page
  looks useless, so an algorithm may evict it too soon.
* ``η- = Σ max(y_t - h_t, 0)`` — predicted *sooner* than the truth. The page
  looks valuable, so an algorithm may keep it and evict something it needs.

Lykouris and Vassilvitskii's bound uses the sum ``η = η+ + η- = Σ |h_t - y_t|``,
not either side alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from caching.utils import next_occurrence


@dataclass(frozen=True)
class ArrivalError:
    """One-sided and total absolute error of a next-arrival predictor."""

    eta_plus: float
    eta_minus: float

    @property
    def eta(self) -> float:
        """Absolute error ``η = η+ + η-``."""
        return self.eta_plus + self.eta_minus


def arrival_error(true_next: np.ndarray, predicted_next: np.ndarray) -> ArrivalError:
    """``η+`` and ``η-`` between a true next-arrival array and a prediction."""
    truth = np.asarray(true_next, dtype=np.float64)
    pred = np.asarray(predicted_next, dtype=np.float64)
    if truth.shape != pred.shape:
        raise ValueError(
            f"true next-arrival shape {truth.shape} != predicted shape {pred.shape}"
        )
    delta = pred - truth
    return ArrivalError(
        eta_plus=float(np.maximum(delta, 0.0).sum()),
        eta_minus=float(np.maximum(-delta, 0.0).sum()),
    )


DIRECTIONS = ("late", "early", "both")


def noisy_arrivals(trace, sigma: float, direction: str = "both", rng=None) -> np.ndarray:
    """True next-arrival times plus independent noise of scale ``sigma`` per request.

    ``"late"`` adds ``|N(0, σ)|`` (only ``η+``). ``"early"`` subtracts it (only
    ``η-``). ``"both"`` adds ``N(0, σ)``. A prediction is never earlier than
    the request after it.

    Each request gets its own noise. Shifting every prediction by the same
    amount would raise ``η`` without changing which page looks furthest, so
    it would not affect any of these algorithms.
    """
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    rng = rng if rng is not None else np.random.default_rng()
    y = next_occurrence(trace).astype(np.float64)
    noise = rng.normal(0.0, sigma, size=len(y)) if sigma > 0 else np.zeros(len(y))
    if direction == "late":
        noise = np.abs(noise)
    elif direction == "early":
        noise = -np.abs(noise)
    t = np.arange(len(y))
    return np.maximum(y + noise, t + 1)


def reversed_predictions(trace) -> np.ndarray:
    """Flip the order of the true next-arrival times.

    The page that truly returns soonest is predicted to return furthest, and
    the other way around. Useful as a consistently wrong oracle.
    """
    y = next_occurrence(trace).astype(np.float64)
    return (y.max() + y.min()) - y
