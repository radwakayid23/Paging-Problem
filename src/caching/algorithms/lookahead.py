"""LRU with Albers' strong lookahead.

Algorithm LRU(ℓ) (Albers, Algorithmica 1997). On a fault, among the cached
pages that do *not* appear in the strong-lookahead window, evict the one
whose last request is oldest.

For ``0 ≤ ℓ ≤ k - 2`` this is ``(k - ℓ)``-competitive, and that ratio is
optimal for deterministic paging with strong lookahead of size ℓ. The window
must be the one from ``caching.lookahead.strong_lookahead``: the future up
through ℓ distinct pages different from the current request, not the next ℓ
requests. Pass it in ``ctx.lookahead``. An empty window is ordinary LRU.
"""

from __future__ import annotations

from caching.algorithms.base import CachePolicy


class LRULookahead(CachePolicy):
    """Albers' LRU(ℓ). ``ell`` is recorded in the name; the window comes from ``ctx``."""

    def __init__(self, ell: int = 1):
        super().__init__()
        if ell < 0:
            raise ValueError("lookahead ell must be >= 0")
        self.ell = ell
        self.name = f"LRU-LA({ell})"

    def _reset_state(self, trace):
        self.last: dict = {}

    def _touch(self, t, page):
        self.last[page] = t

    def _on_hit(self, t, page, ctx):
        self._touch(t, page)

    def _on_insert(self, t, page, ctx):
        self._touch(t, page)

    def _choose_victims(self, t, page, ctx):
        window = set(ctx.lookahead) if ctx is not None and ctx.lookahead else set()
        candidates = [p for p in self.cache if p not in window]
        if candidates:
            return [min(candidates, key=lambda p: self.last[p])]
        # Only when the window covers every cached page (ℓ close to k).
        # Evict the cached page that shows up furthest inside the window.
        order = list(ctx.lookahead) if ctx is not None and ctx.lookahead else []

        def next_in_window(p):
            for i, q in enumerate(order):
                if q == p:
                    return i
            return len(order)

        return [max(self.cache, key=lambda p: (next_in_window(p), -self.last[p]))]

    def _on_evict(self, page):
        del self.last[page]
