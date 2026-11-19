"""Common interface for all paging / caching policies.

Model (see PLAN.md §2): uniform-cost paging, unit-size pages, cache capacity k,
cost = number of faults. Policies are *demand paging*: they only load the
requested page on a fault and evict only when the cache is full.

A policy manages its own cache contents through the template method
``request``; subclasses implement the hooks:

* ``_on_hit(t, page, ctx)``        bookkeeping on a hit
* ``_choose_victims(t, page, ctx)`` pages to evict on a fault with a full cache
                                    (normally one page; FWF evicts all)
* ``_on_insert(t, page, ctx)``     bookkeeping after the page is loaded
* ``_on_evict(page)``              bookkeeping after a page is evicted

``ctx`` (a ``RequestContext``) carries any extra information available to the
algorithm at time t: the lookahead window, a prediction, ... Classic online
policies ignore it. Offline policies (Belady) receive the full trace in
``reset`` and are the only ones allowed to look at it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Hashable, Iterable, Optional, Sequence

import numpy as np

Page = Hashable


@dataclass
class RequestContext:
    """Side information available to a policy when serving request t."""

    lookahead: Optional[Sequence[Page]] = None  # exact future requests (window)
    prediction: Any = None  # e.g. predicted next-arrival time or a 1-bit hint


class CachePolicy(ABC):
    """Abstract demand-paging policy."""

    #: short identifier used in result tables / plots
    name: str = "base"
    #: True if the policy uses randomness (results then depend on the seed)
    randomized: bool = False
    #: True if the policy needs the whole trace in ``reset`` (offline)
    offline: bool = False

    def __init__(self) -> None:
        self.k: int = 0
        self.cache: set = set()
        self.rng: np.random.Generator = np.random.default_rng()

    # ------------------------------------------------------------------ API
    def reset(
        self,
        k: int,
        trace: Optional[Sequence[Page]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """Empty the cache and prepare for a new run.

        ``trace`` is only used by offline policies; online policies must not
        read it.
        """
        if k < 1:
            raise ValueError("cache size k must be >= 1")
        self.k = k
        self.cache = set()
        self.rng = rng if rng is not None else np.random.default_rng()
        self._reset_state(trace)

    def request(self, t: int, page: Page, ctx: Optional[RequestContext] = None) -> tuple[bool, list]:
        """Serve request ``page`` at time ``t``.

        Returns ``(fault, evicted_pages)``.
        """
        if page in self.cache:
            self._on_hit(t, page, ctx)
            return False, []

        evicted: list = []
        if len(self.cache) >= self.k:
            victims = self._choose_victims(t, page, ctx)
            for v in victims:
                if v not in self.cache:
                    raise RuntimeError(f"{self.name}: tried to evict {v!r} which is not cached")
                self.cache.remove(v)
                self._on_evict(v)
                evicted.append(v)
            if not evicted:
                raise RuntimeError(f"{self.name}: full cache but no victim chosen")
        self.cache.add(page)
        self._on_insert(t, page, ctx)
        return True, evicted

    # ---------------------------------------------------------------- hooks
    def _reset_state(self, trace: Optional[Sequence[Page]]) -> None:
        """Reset policy-specific state."""

    def _on_hit(self, t: int, page: Page, ctx: Optional[RequestContext]) -> None:
        """Bookkeeping on a cache hit."""

    @abstractmethod
    def _choose_victims(self, t: int, page: Page, ctx: Optional[RequestContext]) -> Iterable[Page]:
        """Return the page(s) to evict to make room for ``page``."""

    def _on_insert(self, t: int, page: Page, ctx: Optional[RequestContext]) -> None:
        """Bookkeeping after ``page`` is loaded."""

    def _on_evict(self, page: Page) -> None:
        """Bookkeeping after ``page`` is evicted."""

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(k={self.k})"
