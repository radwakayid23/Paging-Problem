from functools import lru_cache

import numpy as np
import pytest

from caching.algorithms import REGISTRY, Belady, make_policy, opt_faults
from caching.simulator import simulate
from caching.utils import next_occurrence

ANOMALY = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]


def brute_force_opt(trace, k):
    """Exhaustive minimum number of faults over all demand-paging schedules."""
    trace = tuple(trace)

    @lru_cache(maxsize=None)
    def best(t, cache):
        if t == len(trace):
            return 0
        p = trace[t]
        if p in cache:
            return best(t + 1, cache)
        if len(cache) < k:
            return 1 + best(t + 1, cache | {p})
        return 1 + min(best(t + 1, (cache - {v}) | {p}) for v in cache)

    return best(0, frozenset())


def test_next_occurrence():
    assert next_occurrence([1, 2, 1, 3, 2]).tolist() == [2, 4, 5, 5, 5]
    assert next_occurrence([7, 7, 7], never=-1).tolist() == [1, 2, -1]


@pytest.mark.parametrize("k, expected", [(3, 7), (4, 6)])
def test_opt_hand_checked(k, expected):
    assert opt_faults(ANOMALY, k) == expected


def test_opt_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(300):
        k = int(rng.integers(1, 4))
        N = int(rng.integers(k + 1, 6))
        n = int(rng.integers(1, 11))
        trace = rng.integers(0, N, size=n).tolist()
        assert opt_faults(trace, k) == brute_force_opt(trace, k), (trace, k)


def test_opt_lower_bounds_every_policy():
    rng = np.random.default_rng(1)
    for _ in range(30):
        k = int(rng.integers(2, 20))
        N = int(rng.integers(k + 1, 4 * k))
        trace = rng.integers(0, N, size=2000).tolist()
        opt = opt_faults(trace, k)
        for name in REGISTRY:
            assert simulate(make_policy(name), trace, k, seed=3).faults >= opt


def test_opt_cyclic_trace():
    # cycle over k+1 pages: OPT faults about once every k requests
    k, n = 5, 600
    trace = [i % (k + 1) for i in range(n)]
    opt = opt_faults(trace, k)
    assert opt <= k + 1 + n // k


def test_opt_fits_without_eviction():
    trace = [0, 1, 2, 0, 1, 2]
    assert opt_faults(trace, 3) == 3  # only compulsory misses


def naive_belady(trace, k):
    """Straightforward O(n^2) furthest-in-future, no heap."""
    cache, faults = set(), 0
    for t, p in enumerate(trace):
        if p in cache:
            continue
        faults += 1
        if len(cache) >= k:
            def nxt(q):
                for s in range(t + 1, len(trace)):
                    if trace[s] == q:
                        return s
                return len(trace)
            cache.remove(max(cache, key=nxt))
        cache.add(p)
    return faults


@pytest.mark.parametrize("N, k", [(6, 3), (30, 10), (200, 50)])
def test_belady_matches_naive_on_long_traces(N, k):
    # long traces exercise the lazy-heap compaction path
    rng = np.random.default_rng(N)
    trace = rng.integers(0, N, size=3000).tolist()
    assert simulate(Belady(), trace, k).faults == naive_belady(trace, k)
