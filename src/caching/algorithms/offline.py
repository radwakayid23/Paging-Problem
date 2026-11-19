"""Offline optimum for uniform paging: Belady's furthest-in-future rule.

On a fault with a full cache, evict the cached page whose next request lies
furthest in the future (pages never requested again first). Belady (1966);
optimality proof by exchange argument (e.g. Borodin & El-Yaniv, Thm 3.1).
Demand paging loses nothing, so this gives OPT(σ) exactly.

Implementation: precompute next occurrences in O(n), keep a max-heap keyed by
each cached page's next request time with lazy invalidation -> O(n log k).
"""

from __future__ import annotations

import heapq
from typing import Sequence

from caching.algorithms.base import CachePolicy
from caching.utils import next_occurrence


class Belady(CachePolicy):
    """Offline optimal policy (needs the full trace in ``reset``)."""

    name = "OPT"
    offline = True

    def _reset_state(self, trace):
        if trace is None:
            raise ValueError("Belady is offline and needs the trace in reset()")
        n = len(trace)
        self.nxt = next_occurrence(trace, never=n).tolist()
        self.next_use: dict = {}
        self.heap: list = []  # (-next_use, page), lazily invalidated

    def _update(self, t, page):
        nu = self.nxt[t]
        self.next_use[page] = nu
        heapq.heappush(self.heap, (-nu, t, page))  # t breaks ties deterministically
        if len(self.heap) > 8 * self.k + 64:  # compact stale entries
            self.heap = [(-nu, i, p) for i, (p, nu) in enumerate(self.next_use.items())]
            heapq.heapify(self.heap)

    def _on_hit(self, t, page, ctx):
        self._update(t, page)

    def _on_insert(self, t, page, ctx):
        self._update(t, page)

    def _choose_victims(self, t, page, ctx):
        while True:
            neg_nu, _, p = heapq.heappop(self.heap)
            if p in self.cache and self.next_use[p] == -neg_nu:
                return [p]

    def _on_evict(self, page):
        del self.next_use[page]


def opt_faults(trace: Sequence, k: int) -> int:
    """Number of faults of the offline optimum (convenience wrapper)."""
    from caching.simulator import simulate

    return simulate(Belady(), trace, k, check=False).faults
