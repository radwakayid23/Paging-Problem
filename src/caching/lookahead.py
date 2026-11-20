"""Weak and strong lookahead.

Weak lookahead of size ℓ is the next ℓ requests. It does not improve the
worst-case competitive ratio: an adversary repeats every request ℓ times and
the window shows nothing new. Strong lookahead (Albers) stops only once ℓ
*distinct* pages have been seen, so repeats do not use up the window.

Definition (Albers, Algorithmica 1997). While serving request ``trace[t]``,
the algorithm sees ``trace[t+1], ..., trace[t']``, where ``t'`` is the
smallest index ``s > t`` such that ``{trace[t], ..., trace[s]}`` contains
``ℓ + 1`` distinct pages. If the trace ends first, the window is the rest
of the trace.
"""

from __future__ import annotations

from typing import Sequence

from caching.simulator import as_page_list


def strong_lookahead(trace: Sequence, t: int, ell: int) -> list:
    """Future requests visible under strong lookahead of size ``ell`` at time ``t``.

    The returned list does not include the request being served. ``ell == 0``
    is an empty window (no future information).
    """
    pages = _checked(trace, t, ell)
    n = len(pages)
    if ell == 0:
        return []
    distinct = {pages[t]}
    target = ell + 1
    window: list = []
    for s in range(t + 1, n):
        window.append(pages[s])
        distinct.add(pages[s])
        if len(distinct) >= target:
            break
    return window


def weak_lookahead(trace: Sequence, t: int, ell: int) -> list:
    """The next ``ell`` requests after time ``t``, repeats included."""
    pages = _checked(trace, t, ell)
    return pages[t + 1 : t + 1 + ell]


def _checked(trace: Sequence, t: int, ell: int) -> list:
    if ell < 0:
        raise ValueError("lookahead ell must be >= 0")
    # Called once per request: copying the trace here would make a run quadratic.
    pages = trace if isinstance(trace, list) else as_page_list(trace)
    if t < 0 or t >= len(pages):
        raise IndexError(f"request time {t} outside trace of length {len(pages)}")
    return pages
