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


def predict_arrivals(trace, *, late: int = 0, early: int = 0) -> np.ndarray:
    """True next-arrival times, shifted in one direction.

    ``late`` adds that many steps to every prediction (pure ``η+``).
    ``early`` subtracts that many, but never predicts a time at or before the
    request itself (pure ``η-``, clipped). Pass only one of the two.
    """
    if late < 0 or early < 0:
        raise ValueError("late and early must be >= 0")
    if late and early:
        raise ValueError("shift in one direction, or pass a custom prediction array")
    y = next_occurrence(trace).astype(np.float64)
    if late:
        return y + late
    if early:
        t = np.arange(len(y))
        return np.maximum(y - early, t + 1)
    return y


def reversed_predictions(trace) -> np.ndarray:
    """Flip the order of the true next-arrival times.

    The page that truly returns soonest is predicted to return furthest, and
    the other way around. Useful as a consistently wrong oracle.
    """
    y = next_occurrence(trace).astype(np.float64)
    return (y.max() + y.min()) - y
