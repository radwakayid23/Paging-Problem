import numpy as np
import pytest

from caching.algorithms import LRU, LRULookahead, BlindOracle, HybridMarker, PredictiveMarker, opt_faults
from caching.context import online_context
from caching.lookahead import strong_lookahead, weak_lookahead
from caching.predictions import arrival_error, noisy_arrivals, reversed_predictions
from caching import traces
from caching.simulator import simulate
from caching.utils import harmonic, next_occurrence


def test_strong_lookahead_counts_distinct_pages_not_requests():
    # repeats of the current page do not fill the window
    trace = [1, 1, 2, 2, 3]
    assert strong_lookahead(trace, 0, 0) == []
    assert strong_lookahead(trace, 0, 1) == [1, 2]
    assert strong_lookahead(trace, 0, 2) == [1, 2, 2, 3]
    # trace ends before ell + 1 distinct pages: return the remainder
    assert strong_lookahead(trace, 3, 5) == [3]
    assert weak_lookahead(trace, 0, 2) == [1, 2]


def test_weak_lookahead_is_useless_when_each_request_repeats():
    # Repeat every request ell + 1 times. On a miss the weak window shows only
    # copies of the current page, so LRU-LA is plain LRU. The strong window still helps.
    k, ell = 6, 3
    trace = traces.repeat_each(traces.cyclic(400, k + 1), ell + 1)
    lru = simulate(LRU(), trace, k).faults
    weak = simulate(
        LRULookahead(ell), trace, k, context_fn=online_context(trace, ell=ell, lookahead="weak")
    ).faults
    strong = simulate(LRULookahead(ell), trace, k, context_fn=online_context(trace, ell=ell)).faults
    assert weak == lru
    assert strong < lru


def test_arrival_error_splits_the_two_directions():
    truth = [2, 4, 5, 5, 5]
    pred = [3, 4, 5, 6, 4]  # +1, 0, 0, +1, -1
    err = arrival_error(truth, pred)
    assert err.eta_plus == 2
    assert err.eta_minus == 1
    assert err.eta == 3

    rng = np.random.default_rng(0)
    trace = rng.integers(0, 10, size=300).tolist()
    y = next_occurrence(trace)
    late = arrival_error(y, noisy_arrivals(trace, 20, "late", rng=np.random.default_rng(1)))
    early = arrival_error(y, noisy_arrivals(trace, 20, "early", rng=np.random.default_rng(1)))
    assert late.eta_minus == 0 and late.eta_plus > 0
    assert early.eta_plus == 0 and early.eta_minus > 0
    assert arrival_error(y, noisy_arrivals(trace, 0)).eta == 0


def test_noisy_predictions_never_point_at_the_past():
    trace = traces.uniform(500, 20, np.random.default_rng(2))
    for direction in ("late", "early", "both"):
        preds = noisy_arrivals(trace, 1000, direction, rng=np.random.default_rng(3))
        assert (preds >= np.arange(len(trace)) + 1).all()


def test_noise_that_reorders_predictions_hurts_the_blind_oracle():
    # a constant shift would leave the order (and the faults) unchanged
    trace = traces.zipf(3000, 40, np.random.default_rng(4))
    k = 10
    opt = opt_faults(trace, k)
    preds = noisy_arrivals(trace, 1000, "both", rng=np.random.default_rng(5))
    blind = simulate(BlindOracle(), trace, k, context_fn=online_context(trace, predictions=preds)).faults
    assert blind > opt


def test_lru_la_zero_matches_lru():
    rng = np.random.default_rng(0)
    trace = rng.integers(0, 30, size=500).tolist()
    plain = simulate(LRU(), trace, 5).faults
    la = simulate(LRULookahead(0), trace, 5, context_fn=online_context(trace, ell=0)).faults
    assert la == plain


def test_lru_la_spares_the_page_the_window_shows():
    # cache {1, 2, 3}, request 4, strong lookahead 1 shows page 1.
    # LRU would evict 1. LRU-LA must evict the older page that is *not* in the window.
    trace = [1, 2, 3, 4, 1]
    r = simulate(LRULookahead(1), trace, 3, context_fn=online_context(trace, ell=1), record=True)
    assert r.log[3][3] == [2]
    assert r.log[4][2] is False  # page 1 was kept, so this is a hit
    lru = simulate(LRU(), trace, 3, record=True)
    assert lru.log[3][3] == [1]
    assert lru.faults == r.faults + 1


def test_lru_la_does_not_evict_a_visible_page_when_it_has_a_choice():
    rng = np.random.default_rng(1)
    k, ell = 6, 2
    trace = rng.integers(0, 15, size=400).tolist()
    policy = LRULookahead(ell)
    policy.reset(k, rng=np.random.default_rng(0))
    ctx_at = online_context(trace, ell=ell)
    for t, page in enumerate(trace):
        ctx = ctx_at(t)
        window = set(ctx.lookahead or [])
        outside = policy.cache - window
        _, evicted = policy.request(t, page, ctx)
        if evicted and outside:
            assert set(evicted).isdisjoint(window)


@pytest.mark.parametrize("trial", range(12))
def test_lru_la_competitive_ratio(trial):
    rng = np.random.default_rng(10 + trial)
    k = int(rng.integers(3, 11))
    ell = int(rng.integers(0, k - 1))  # 0 .. k-2, the range of Albers' theorem
    trace = rng.integers(0, int(rng.integers(k + 1, 3 * k)), size=600).tolist()
    faults = simulate(
        LRULookahead(ell), trace, k, context_fn=online_context(trace, ell=ell)
    ).faults
    opt = opt_faults(trace, k)
    assert faults <= (k - ell) * opt + k


def test_blind_oracle_matches_opt_when_predictions_are_perfect():
    rng = np.random.default_rng(2)
    for _ in range(15):
        k = int(rng.integers(1, 8))
        trace = rng.integers(0, 12, size=180).tolist()
        preds = next_occurrence(trace)
        got = simulate(
            BlindOracle(), trace, k, context_fn=online_context(trace, predictions=preds)
        ).faults
        assert got == opt_faults(trace, k)


def test_perfect_predictions_cause_no_stale_misses_and_ratio_2():
    rng = np.random.default_rng(4)
    for _ in range(12):
        k = int(rng.integers(2, 8))
        trace = rng.integers(0, int(rng.integers(k + 1, 3 * k)), size=250).tolist()
        preds = next_occurrence(trace)
        pm = PredictiveMarker()
        faults = simulate(
            pm, trace, k, seed=1, context_fn=online_context(trace, predictions=preds)
        ).faults
        assert pm.stale_misses == 0
        assert faults <= 2 * opt_faults(trace, k)


def test_long_blame_chain_switches_to_random_eviction():
    # H_3 ≈ 1.833, so the first stale return (chain length 2) is a random eviction.
    # Predictions would always evict page 2 (predicted further than 3). Random does not.
    trace = [1, 2, 3, 4, 1]
    preds = [100, 5, 1, 0, 0]
    evicted = set()
    for seed in range(30):
        r = simulate(
            PredictiveMarker(),
            trace,
            3,
            seed=seed,
            context_fn=online_context(trace, predictions=preds),
            record=True,
        )
        evicted.add(r.log[-1][3][0])
    assert evicted == {2, 3}


def test_predictive_marker_never_evicts_a_marked_page():
    rng = np.random.default_rng(5)
    trace = rng.integers(0, 8, size=400).tolist()
    bad = reversed_predictions(trace)
    m = PredictiveMarker()
    m.reset(4, rng=np.random.default_rng(0))
    ctx_at = online_context(trace, predictions=bad)
    for t, p in enumerate(trace):
        marked_before = set(m.marked)
        phase_before = m.phase
        _, evicted = m.request(t, p, ctx_at(t))
        if evicted and m.phase == phase_before:
            assert not set(evicted) & marked_before


def test_bad_predictions_stay_within_the_robust_cap():
    k = 8
    trace = [i % (k + 1) for i in range(1600)]
    bad = reversed_predictions(trace)
    opt = opt_faults(trace, k)
    faults = np.mean(
        [
            simulate(
                PredictiveMarker(),
                trace,
                k,
                seed=s,
                context_fn=online_context(trace, predictions=bad),
            ).faults
            for s in range(8)
        ]
    )
    lru = simulate(LRU(), trace, k).faults
    assert faults < 0.75 * lru
    assert faults <= 4 * harmonic(k) * opt + k


def test_hybrid_keeps_a_page_the_window_shows_and_the_predictor_would_drop():
    trace = [1, 2, 3, 4, 1]
    preds = [100, 1, 1, 0, 0]
    pm = simulate(
        PredictiveMarker(),
        trace,
        3,
        seed=0,
        context_fn=online_context(trace, predictions=preds),
        record=True,
    )
    hybrid = simulate(
        HybridMarker(1),
        trace,
        3,
        seed=0,
        context_fn=online_context(trace, ell=1, predictions=preds),
        record=True,
    )
    assert pm.log[3][3] == [1]
    assert pm.log[4][2] is True
    assert hybrid.log[3][3] == [2]
    assert hybrid.log[4][2] is False


def test_empty_window_hybrid_matches_predictive_marker():
    rng = np.random.default_rng(9)
    trace = rng.integers(0, 20, size=300).tolist()
    preds = reversed_predictions(trace)
    a = simulate(
        PredictiveMarker(), trace, 5, seed=3, context_fn=online_context(trace, predictions=preds)
    )
    b = simulate(
        HybridMarker(0),
        trace,
        5,
        seed=3,
        context_fn=online_context(trace, ell=0, predictions=preds),
    )
    assert a.faults == b.faults
