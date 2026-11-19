"""Run a caching policy on a request trace and count faults."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from caching.algorithms.base import CachePolicy, Page, RequestContext

ContextFn = Callable[[int], Optional[RequestContext]]


@dataclass
class SimResult:
    policy: str
    k: int
    n: int
    faults: int
    runtime_s: float
    seed: Optional[int] = None
    #: per-step log, only if ``record=True``: (t, page, fault, evicted_pages)
    log: list = field(default_factory=list, repr=False)

    @property
    def hits(self) -> int:
        return self.n - self.faults

    @property
    def fault_rate(self) -> float:
        return self.faults / self.n if self.n else 0.0


def as_page_list(trace: Sequence[Page]) -> list:
    """Convert a trace (e.g. a numpy array) to a list of plain Python values.

    Plain ints hash much faster than numpy scalars inside sets/dicts.
    """
    if isinstance(trace, np.ndarray):
        return trace.tolist()
    return list(trace)


def simulate(
    policy: CachePolicy,
    trace: Sequence[Page],
    k: int,
    seed: Optional[int] = None,
    context_fn: Optional[ContextFn] = None,
    record: bool = False,
    check: bool = True,
) -> SimResult:
    """Simulate ``policy`` with cache size ``k`` on ``trace``.

    Parameters
    ----------
    seed:       seed for the policy's RNG (matters for randomized policies).
    context_fn: ``t -> RequestContext`` supplying lookahead / predictions.
    record:     keep a per-request log of faults and evictions.
    check:      verify the cache-size invariant after every request.
    """
    trace = as_page_list(trace)
    rng = np.random.default_rng(seed)
    policy.reset(k, trace=trace if policy.offline else None, rng=rng)

    faults = 0
    log: list = []
    start = time.perf_counter()
    for t, page in enumerate(trace):
        ctx = context_fn(t) if context_fn is not None else None
        fault, evicted = policy.request(t, page, ctx)
        faults += fault
        if check:
            if len(policy.cache) > k:
                raise AssertionError(f"{policy.name}: cache size {len(policy.cache)} > k={k} at t={t}")
            if page not in policy.cache:
                raise AssertionError(f"{policy.name}: requested page {page!r} not cached after t={t}")
        if record:
            log.append((t, page, fault, evicted))
    runtime = time.perf_counter() - start
    return SimResult(policy.name, k, len(trace), faults, runtime, seed, log)


def compare(
    policies: Sequence[CachePolicy],
    trace: Sequence[Page],
    k: int,
    seed: Optional[int] = None,
    **kwargs,
) -> dict[str, SimResult]:
    """Run several policies on the same trace; returns ``{name: result}``."""
    trace = as_page_list(trace)
    return {p.name: simulate(p, trace, k, seed=seed, **kwargs) for p in policies}
