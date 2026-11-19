import numpy as np
import pytest

from caching.algorithms import FIFO, FWF, LFU, LRU, REGISTRY, Marker, RandomEvict, make_policy, opt_faults
from caching.simulator import simulate
from caching.utils import harmonic

ANOMALY = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
ONLINE = [n for n in REGISTRY if n != "OPT"]


@pytest.mark.parametrize("k, expected", [(3, 10), (4, 8)])
def test_lru_hand_checked(k, expected):
    assert simulate(LRU(), ANOMALY, k).faults == expected


def test_fifo_belady_anomaly():
    # FIFO faults *increase* with a bigger cache on this classic sequence
    assert simulate(FIFO(), ANOMALY, 3).faults == 9
    assert simulate(FIFO(), ANOMALY, 4).faults == 10


def test_lru_eviction_order():
    r = simulate(LRU(), [1, 2, 3, 1, 4], 3, record=True)
    assert r.log[-1][3] == [2]  # 1 was touched, so 2 is least recent


def test_fifo_ignores_hits():
    r = simulate(FIFO(), [1, 2, 3, 1, 4], 3, record=True)
    assert r.log[-1][3] == [1]


def test_lfu_evicts_least_frequent_with_lru_tiebreak():
    r = simulate(LFU(), [1, 1, 2, 2, 3, 4], 3, record=True)
    assert r.log[-1][3] == [3]  # 3 has count 1
    r = simulate(LFU(), [1, 2, 3, 4], 3, record=True)
    assert r.log[-1][3] == [1]  # all count 1 -> least recent


def test_lfu_persistent_counts():
    # page 1 gets count 3, is evicted, then returns. In-cache LFU restarts its
    # count at 1 (evicts it next); persistent LFU remembers 3+1=4 and instead
    # evicts page 2 (count 4, older last access).
    trace = [1, 1, 1, 2, 2, 2, 2, 3, 1, 4]
    assert simulate(LFU(), trace, 2, record=True).log[-1][3] == [1]
    assert simulate(LFU(persistent=True), trace, 2, record=True).log[-1][3] == [2]


def test_fwf_flushes_whole_cache():
    r = simulate(FWF(), [1, 2, 3, 4], 3, record=True)
    assert sorted(r.log[-1][3]) == [1, 2, 3]


def test_marker_phases():
    k = 3
    trace = [1, 2, 3, 4, 5, 6, 7]
    m = Marker()
    simulate(m, trace, k, seed=0)
    # phases start at requests 0, 3 (page 4), 6 (page 7): k distinct pages each
    assert m.phase_starts == [0, 3, 6]


def test_marker_never_evicts_marked_page():
    rng = np.random.default_rng(5)
    trace = rng.integers(0, 8, size=500).tolist()
    m = Marker()
    m.reset(4, rng=np.random.default_rng(0))
    for t, p in enumerate(trace):
        marked_before = set(m.marked)
        phase_before = m.phase
        _, evicted = m.request(t, p)
        if evicted and m.phase == phase_before:
            assert not set(evicted) & marked_before


@pytest.mark.parametrize("name", ONLINE)
def test_cache_invariant_and_determinism(name):
    rng = np.random.default_rng(7)
    trace = rng.integers(0, 50, size=3000)  # numpy input is accepted
    a = simulate(make_policy(name), trace, 10, seed=11)
    b = simulate(make_policy(name), trace, 10, seed=11)
    assert a.faults == b.faults  # same seed -> same result
    assert 10 <= a.faults <= 3000


def test_cyclic_worst_case_for_lru_fifo():
    # k+1 pages in a loop: LRU and FIFO fault on every request (ratio ~ k)
    k, n = 10, 1100
    trace = [i % (k + 1) for i in range(n)]
    assert simulate(LRU(), trace, k).faults == n
    assert simulate(FIFO(), trace, k).faults == n
    opt = opt_faults(trace, k)
    assert n / opt > k / 2


@pytest.mark.parametrize("cls", [LRU, FIFO, FWF])
def test_deterministic_k_competitive(cls):
    rng = np.random.default_rng(3)
    for _ in range(20):
        k = int(rng.integers(2, 15))
        trace = rng.integers(0, int(rng.integers(k + 1, 3 * k)), size=1500).tolist()
        assert simulate(cls(), trace, k).faults <= k * opt_faults(trace, k) + k


def test_randomized_algorithms_bounds():
    k = 10
    trace = [i % (k + 1) for i in range(2200)]
    opt = opt_faults(trace, k)
    marker = np.mean([simulate(Marker(), trace, k, seed=s).faults for s in range(20)])
    rand = np.mean([simulate(RandomEvict(), trace, k, seed=s).faults for s in range(20)])
    assert marker <= 2 * harmonic(k) * opt + k
    assert rand <= k * opt + k
    # on the cyclic adversary, randomization beats LRU by a wide margin
    assert marker < 0.5 * simulate(LRU(), trace, k).faults
