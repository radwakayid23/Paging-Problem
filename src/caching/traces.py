"""Generated request sequences for the experiments.

Every generator returns a list of ints in ``range(n_pages)``.
"""

from __future__ import annotations

import numpy as np


def uniform(n: int, n_pages: int, rng) -> list:
    """Each request is an independent uniform page: no locality at all."""
    return rng.integers(0, n_pages, size=n).tolist()


def zipf(n: int, n_pages: int, rng, a: float = 1.0) -> list:
    """Page ``i`` is requested with probability proportional to ``1 / (i + 1)^a``."""
    weights = 1.0 / np.arange(1, n_pages + 1) ** a
    return rng.choice(n_pages, size=n, p=weights / weights.sum()).tolist()


def cyclic(n: int, n_pages: int) -> list:
    """``0, 1, ..., n_pages - 1`` repeated. With ``n_pages = k + 1`` LRU misses every request."""
    return [i % n_pages for i in range(n)]


def working_set(n: int, n_pages: int, rng, set_size: int, phase_len: int) -> list:
    """Locality: each phase draws a working set and requests uniformly inside it."""
    if set_size > n_pages:
        raise ValueError("set_size cannot exceed n_pages")
    out: list = []
    while len(out) < n:
        pages = rng.choice(n_pages, size=set_size, replace=False)
        out.extend(rng.choice(pages, size=phase_len).tolist())
    return out[:n]


def repeat_each(trace: list, times: int) -> list:
    """Repeat every request ``times`` times: the adversary against weak lookahead."""
    return [p for p in trace for _ in range(times)]
