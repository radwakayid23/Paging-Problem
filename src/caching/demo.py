"""Five requests that show what each kind of future information does.

    python -m caching.demo

Cache size 3, requests 1 2 3 4 1. At request 4 the cache is full {1, 2, 3}
and something must go. Page 1 comes back next, so the right choice is to
keep it. The predictor is wrong about page 1: it says page 1 returns at
t=100. It is right about every other request: they do not come back before
the trace ends (t=5).
"""

from __future__ import annotations

from caching.algorithms import LRU, BlindOracle, HybridMarker, LRULookahead, PredictiveMarker, opt_faults
from caching.context import online_context
from caching.simulator import simulate

TRACE = [1, 2, 3, 4, 1]
K = 3
PREDICTIONS = [100, 5, 5, 5, 5]


def main() -> None:
    print(__doc__.split("\n\n", 2)[2].strip())
    print()
    print(f"requests: {TRACE}   cache size k = {K}   OPT faults = {opt_faults(TRACE, K)}")
    print()
    runs = [
        ("LRU", "past only", LRU(), None),
        ("LRU-LA(1)", "exact window", LRULookahead(1), online_context(TRACE, ell=1)),
        ("BlindOracle", "wrong prediction", BlindOracle(), online_context(TRACE, predictions=PREDICTIONS)),
        ("PredictiveMarker", "wrong prediction", PredictiveMarker(), online_context(TRACE, predictions=PREDICTIONS)),
        ("Hybrid(1)", "both", HybridMarker(1), online_context(TRACE, ell=1, predictions=PREDICTIONS)),
    ]
    print(f"{'algorithm':17s} {'sees':17s} {'evicts at request 4':20s} {'last request':13s} faults")
    for name, sees, policy, ctx in runs:
        r = simulate(policy, TRACE, K, seed=0, context_fn=ctx, record=True)
        last = "hit" if not r.log[-1][2] else "miss"
        print(f"{name:17s} {sees:17s} {str(r.log[3][3]):20s} {last:13s} {r.faults}")


if __name__ == "__main__":
    main()
