"""Caching with next-arrival predictions (Lykouris and Vassilvitskii, ICML 2018).

Each request carries a predicted next-arrival time (``ctx.prediction``). The
algorithm stores the latest prediction of every cached page.

Blind oracle. Evict the cached page with the largest predicted next-arrival
time. This is Belady's rule on the predictions: with a perfect predictor it
matches OPT (consistency 1). It is not robust. A predictor that is wrong on
only a few requests can make the competitive ratio unbounded.

Predictive Marker. Same phases and marks as Fiat et al.'s Marker. Evict only
unmarked pages. Blame for those evictions is a set of chains, one per clean
page (a page that was not in the cache at the start of the phase):

* a clean miss starts a chain of length 1 and evicts the unmarked page with
  the furthest predicted arrival;
* when that evicted page returns, the chain grows by one. While its length
  is at most ``H_k``, keep trusting the predictor. After that, evict a
  uniformly random unmarked page.

With absolute error ``η = η+ + η-`` the competitive ratio is at most

    min(2 + 2 * sqrt(4 * η / OPT + 1), 4 * H_k)

(Corollary 1). Perfect predictions give ratio 2: a stale page is never
evicted before it returns. Arbitrary predictions stay within ``4 H_k``,
because the chain cap falls back to Marker's random eviction.

Hybrid. Predictive Marker, plus a strong-lookahead window. A page that
appears in ``ctx.lookahead`` is not evicted while some other unmarked page
is outside the window. With an empty window this is Predictive Marker. No
tighter guarantee is claimed: the window can only protect pages it shows.
"""

from __future__ import annotations

import math

from caching.algorithms.base import CachePolicy
from caching.algorithms.classic import Marker
from caching.utils import harmonic


class BlindOracle(CachePolicy):
    """Belady's rule on predicted next-arrival times. Consistent, not robust."""

    name = "BlindOracle"

    def _reset_state(self, trace):
        self.predicted: dict = {}
        self.last: dict = {}

    def _remember(self, t, page, ctx):
        self.last[page] = t
        if ctx is not None and ctx.prediction is not None:
            self.predicted[page] = float(ctx.prediction)
        else:
            self.predicted[page] = math.inf

    def _on_hit(self, t, page, ctx):
        self._remember(t, page, ctx)

    def _on_insert(self, t, page, ctx):
        self._remember(t, page, ctx)

    def _choose_victims(self, t, page, ctx):
        # Furthest predicted return; oldest last request breaks ties.
        return [max(self.cache, key=lambda p: (self.predicted[p], -self.last[p]))]

    def _on_evict(self, page):
        del self.last[page]


class PredictiveMarker(Marker):
    """Marker that follows next-arrival predictions until a blame chain exceeds ``H_k``."""

    name = "PredictiveMarker"
    use_lookahead = False

    def _reset_state(self, trace):
        super()._reset_state(trace)
        self.predicted: dict = {}
        self.last: dict = {}
        self.stale: set = set()
        self.chain_of: dict = {}
        self.chain_len: dict = {}
        self.n_clean = 0
        self.stale_misses = 0

    def _start_phase(self, t):
        # The cache is exactly the set of pages requested in the previous phase.
        self.stale = set(self.cache)
        self.chain_of = {}
        self.chain_len = {}
        self.n_clean = 0
        super()._start_phase(t)

    def _remember(self, t, page, ctx):
        self.last[page] = t
        if ctx is not None and ctx.prediction is not None:
            self.predicted[page] = float(ctx.prediction)
        else:
            self.predicted[page] = math.inf

    def _on_hit(self, t, page, ctx):
        super()._on_hit(t, page, ctx)
        self._remember(t, page, ctx)

    def _on_insert(self, t, page, ctx):
        super()._on_insert(t, page, ctx)
        self._remember(t, page, ctx)

    def _pool(self, ctx) -> list:
        pages = list(self.unmarked.items)
        if self.use_lookahead and ctx is not None and ctx.lookahead:
            kept = [p for p in pages if p not in set(ctx.lookahead)]
            if kept:
                return kept
        return pages

    def _pick(self, ctx, randomize: bool):
        pool = self._pool(ctx)
        if not pool:
            raise RuntimeError(f"{self.name}: no unmarked page to evict")
        if randomize:
            return pool[int(self.rng.integers(len(pool)))]
        return max(pool, key=lambda p: (self.predicted.get(p, math.inf), -self.last.get(p, -1)))

    def _choose_victims(self, t, page, ctx):
        if len(self.unmarked) == 0:
            self._start_phase(t)
        if page in self.stale:
            self.stale_misses += 1
            c = self.chain_of.get(page)
            if c is None:
                raise RuntimeError(f"{self.name}: stale page {page!r} has no blame chain")
            self.chain_len[c] += 1
            trust = self.chain_len[c] <= harmonic(self.k)
        else:
            self.n_clean += 1
            c = self.n_clean
            self.chain_len[c] = 1
            trust = True
        victim = self._pick(ctx, randomize=not trust)
        #: "prediction" or "random", for explaining a single eviction
        self.last_rule = "prediction" if trust else "random"
        self.chain_of[victim] = c
        return [victim]


class HybridMarker(PredictiveMarker):
    """Predictive Marker that also refuses to evict a page inside a strong-lookahead window."""

    def __init__(self, ell: int = 1):
        super().__init__()
        if ell < 0:
            raise ValueError("lookahead ell must be >= 0")
        self.ell = ell
        self.use_lookahead = True
        self.name = f"Hybrid({ell})"
