"""Shared helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def next_occurrence(trace: Sequence, never: int | None = None) -> np.ndarray:
    """``nxt[t]`` = smallest t' > t with trace[t'] == trace[t], else ``never``.

    ``never`` defaults to ``len(trace)`` (i.e. "after the end"). This is the
    true next-arrival time y_t used by Belady and by next-arrival predictors.
    O(n) time.
    """
    n = len(trace)
    if never is None:
        never = n
    nxt = np.full(n, never, dtype=np.int64)
    seen: dict = {}
    for t in range(n - 1, -1, -1):
        p = trace[t]
        nxt[t] = seen.get(p, never)
        seen[p] = t
    return nxt


def harmonic(k: int) -> float:
    """H_k = 1 + 1/2 + ... + 1/k."""
    return float(np.sum(1.0 / np.arange(1, k + 1)))
