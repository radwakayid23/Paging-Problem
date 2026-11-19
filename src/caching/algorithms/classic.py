"""Classic online paging policies (no future information).

Competitive ratios (uniform paging, cache size k):

=================  ============  ==========================================
Policy             Ratio         Reference
=================  ============  ==========================================
LRU                k             Sleator & Tarjan 1985 (marking algorithm)
FIFO               k             Sleator & Tarjan 1985 (conservative)
FWF                k             marking algorithm
LFU                unbounded     (counts can pin stale pages forever)
Random (RAND)      k             vs. oblivious adversary (Raghavan-Snir 89)
Randomized Marker  2·H_k         Fiat et al. 1991; lower bound H_k
=================  ============  ==========================================

All operations are O(1) or O(log k) amortised, so traces of 10^5-10^6 requests
run in seconds.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict

from caching.algorithms.base import CachePolicy


class _IndexedSet:
    """Set with O(1) add / remove / uniform random choice."""

    __slots__ = ("items", "pos")

    def __init__(self, items=()):
        self.items: list = []
        self.pos: dict = {}
        for x in items:
            self.add(x)

    def add(self, x) -> None:
        if x not in self.pos:
            self.pos[x] = len(self.items)
            self.items.append(x)

    def remove(self, x) -> None:
        i = self.pos.pop(x)
        last = self.items.pop()
        if i < len(self.items):
            self.items[i] = last
            self.pos[last] = i

    def discard(self, x) -> None:
        if x in self.pos:
            self.remove(x)

    def choice(self, rng):
        return self.items[int(rng.integers(len(self.items)))]

    def __len__(self) -> int:
        return len(self.items)

    def __contains__(self, x) -> bool:
        return x in self.pos


# --------------------------------------------------------------------- LRU
class LRU(CachePolicy):
    """Least-Recently-Used: evict the page whose last request is oldest."""

    name = "LRU"

    def _reset_state(self, trace):
        self.order: OrderedDict = OrderedDict()  # oldest first

    def _on_hit(self, t, page, ctx):
        self.order.move_to_end(page)

    def _choose_victims(self, t, page, ctx):
        return [next(iter(self.order))]

    def _on_insert(self, t, page, ctx):
        self.order[page] = None

    def _on_evict(self, page):
        del self.order[page]


# -------------------------------------------------------------------- FIFO
class FIFO(CachePolicy):
    """First-In-First-Out: evict the page that has been cached longest.

    Hits do not change the order. Exhibits Belady's anomaly.
    """

    name = "FIFO"

    def _reset_state(self, trace):
        self.order: OrderedDict = OrderedDict()

    def _choose_victims(self, t, page, ctx):
        return [next(iter(self.order))]

    def _on_insert(self, t, page, ctx):
        self.order[page] = None

    def _on_evict(self, page):
        del self.order[page]


# --------------------------------------------------------------------- LFU
class LFU(CachePolicy):
    """Least-Frequently-Used, ties broken by LRU.

    ``persistent=False`` (default): a page's count is reset when it is evicted
    (in-cache LFU). ``persistent=True``: counts accumulate over the whole
    history ("perfect" LFU).
    """

    name = "LFU"

    def __init__(self, persistent: bool = False):
        super().__init__()
        self.persistent = persistent
        if persistent:
            self.name = "LFU-perfect"

    def _reset_state(self, trace):
        self.count: dict = {}
        self.last: dict = {}
        self.heap: list = []  # (count, last_access, page), lazily invalidated

    def _touch(self, t, page):
        self.count[page] = self.count.get(page, 0) + 1
        self.last[page] = t
        heapq.heappush(self.heap, (self.count[page], t, page))
        if len(self.heap) > 8 * self.k + 64:  # compact stale entries
            self.heap = [(self.count[p], self.last[p], p) for p in self.cache | {page}]
            heapq.heapify(self.heap)

    def _on_hit(self, t, page, ctx):
        self._touch(t, page)

    def _on_insert(self, t, page, ctx):
        self._touch(t, page)

    def _choose_victims(self, t, page, ctx):
        while True:
            c, last, p = heapq.heappop(self.heap)
            if p in self.cache and self.count[p] == c and self.last[p] == last:
                return [p]

    def _on_evict(self, page):
        if not self.persistent:
            del self.count[page]
        del self.last[page]


# ------------------------------------------------------------------ Random
class RandomEvict(CachePolicy):
    """RAND: evict a uniformly random cached page."""

    name = "Random"
    randomized = True

    def _reset_state(self, trace):
        self.pages = _IndexedSet()

    def _choose_victims(self, t, page, ctx):
        return [self.pages.choice(self.rng)]

    def _on_insert(self, t, page, ctx):
        self.pages.add(page)

    def _on_evict(self, page):
        self.pages.remove(page)


# --------------------------------------------------------------------- FWF
class FWF(CachePolicy):
    """Flush-When-Full: on a fault with a full cache, evict *every* page.

    The simplest marking algorithm; k-competitive but usually poor in practice.
    """

    name = "FWF"

    def _choose_victims(self, t, page, ctx):
        return list(self.cache)


# ------------------------------------------------------- Randomized Marker
class Marker(CachePolicy):
    """Randomized Marking algorithm (Fiat et al. 1991), 2·H_k-competitive.

    Requests are split into phases. A requested page is marked. On a fault
    with a full cache, if every cached page is marked a new phase starts and
    all marks are cleared; then a uniformly random *unmarked* page is evicted.

    ``self.phase`` counts phases; ``self.phase_starts`` records the time each
    phase began (useful later for marking-based learning-augmented algorithms).
    """

    name = "Marker"
    randomized = True

    def _reset_state(self, trace):
        self.unmarked = _IndexedSet()
        self.marked: set = set()
        self.phase = 0
        self.phase_starts: list = []

    def _mark(self, page):
        self.unmarked.discard(page)
        self.marked.add(page)

    def _start_phase(self, t):
        self.phase += 1
        self.phase_starts.append(t)
        self.unmarked = _IndexedSet(self.marked)
        self.marked = set()

    def _on_hit(self, t, page, ctx):
        self._mark(page)

    def _choose_victims(self, t, page, ctx):
        if len(self.unmarked) == 0:
            self._start_phase(t)
        return [self.unmarked.choice(self.rng)]

    def _on_insert(self, t, page, ctx):
        if self.phase == 0:  # the first phase starts with the first request
            self.phase = 1
            self.phase_starts.append(t)
        self._mark(page)

    def _on_evict(self, page):
        self.unmarked.discard(page)
        self.marked.discard(page)
