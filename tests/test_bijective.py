"""Values behind the bijective analysis section of the report.

Bijective analysis (Angelopoulos, Dorrigiv and Lopez-Ortiz 2007) compares two
algorithms on all inputs of one length: A is no worse than B if the inputs can
be matched one to one so that A never pays more on an input than B pays on its
match. This holds exactly when the sorted costs of A are pointwise at most the
sorted costs of B, so for a small instance it can be checked by enumeration.

    pytest tests/test_bijective.py        # check the values
    python tests/test_bijective.py        # print them

Two sets of values are produced:

1. All 4^10 sequences of length 10 over 4 pages, with k = 3.
2. LRU/OPT and FIFO/OPT on the Zipf trace with k = 16, where locality
   separates the two algorithms.
"""

import sys
from itertools import product
from math import perm
from pathlib import Path

import numpy as np
import pytest

if __name__ == "__main__":  # pytest takes this path from pyproject.toml
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from caching.algorithms import FIFO, LRU, LRULookahead, opt_faults
from caching.context import online_context
from caching.experiments import exp_cache_size
from caching.simulator import simulate

N_PAGES, K, N = 4, 3, 10


def with_window(ell, kind):
    def cost(seq, k):
        ctx = online_context(seq, ell=ell, lookahead=kind)
        return simulate(LRULookahead(ell), seq, k, context_fn=ctx).faults

    return cost


ALGORITHMS = {
    "LRU": lambda seq, k: simulate(LRU(), seq, k).faults,
    "FIFO": lambda seq, k: simulate(FIFO(), seq, k).faults,
    "LRU-LA strong 1": with_window(1, "strong"),
    "LRU-LA weak 2": with_window(2, "weak"),
    "LRU-LA strong 2": with_window(2, "strong"),
    "OPT": opt_faults,
}


def canonical_sequences(n, n_pages):
    """One sequence per class of sequences that differ only in page names.

    Yields ``(sequence, class size)``. In the chosen sequence new pages appear
    in the order 0, 1, 2, ... The cost of every algorithm here ignores page
    names, so one run per class is enough (43,947 runs instead of 1,048,576).
    """

    def extend(seq, used):
        if len(seq) == n:
            yield list(seq), perm(n_pages, used)
            return
        for page in range(min(used + 1, n_pages)):
            seq.append(page)
            yield from extend(seq, max(used, page + 1))
            seq.pop()

    yield from extend([], 0)


def cost_counts(n, n_pages, k):
    """``{algorithm: counts}`` where ``counts[c]`` sequences cost ``c`` faults."""
    counts = {name: np.zeros(n + 1, dtype=np.int64) for name in ALGORITHMS}
    for seq, size in canonical_sequences(n, n_pages):
        for name, cost in ALGORITHMS.items():
            counts[name][cost(seq, k)] += size
    return counts


def average(counts):
    return float(counts @ np.arange(len(counts)) / counts.sum())


def no_worse(a, b):
    """True if A is no worse than B under bijective analysis.

    The sorted costs of A are pointwise at most those of B exactly when, for
    every c, at least as many sequences cost A at most c as cost B at most c.
    """
    return bool(np.all(np.cumsum(a) >= np.cumsum(b)))


def strictly_better(a, b):
    return no_worse(a, b) and not no_worse(b, a)


def zipf_ratios():
    """The Zipf, k = 16 row of ``results/1_cache_size.csv`` (without Marker seeds)."""
    rows = exp_cache_size(n=10_000, ks=[16], seeds=[0])
    return next(row for row in rows if row["trace"] == "zipf")


@pytest.fixture(scope="module")
def counts():
    return cost_counts(N, N_PAGES, K)


def test_canonical_sequences_match_full_enumeration():
    n = 6
    full = {name: np.zeros(n + 1, dtype=np.int64) for name in ALGORITHMS}
    for seq in product(range(N_PAGES), repeat=n):
        for name, cost in ALGORITHMS.items():
            full[name][cost(list(seq), K)] += 1
    reduced = cost_counts(n, N_PAGES, K)
    for name in ALGORITHMS:
        assert full[name].tolist() == reduced[name].tolist()


def test_every_sequence_is_counted(counts):
    assert all(c.sum() == N_PAGES**N for c in counts.values())


@pytest.mark.parametrize(
    "name, expected",
    [
        ("LRU", 4.414),
        ("FIFO", 4.414),
        ("LRU-LA strong 1", 4.121),
        ("LRU-LA weak 2", 4.023),
        ("LRU-LA strong 2", 3.924),
        ("OPT", 3.924),
    ],
)
def test_average_faults(counts, name, expected):
    assert round(average(counts[name]), 3) == expected


def test_bijective_order(counts):
    assert counts["LRU"].tolist() == counts["FIFO"].tolist()
    assert strictly_better(counts["LRU-LA strong 1"], counts["LRU"])
    assert strictly_better(counts["LRU-LA weak 2"], counts["LRU-LA strong 1"])
    assert strictly_better(counts["LRU-LA strong 2"], counts["LRU-LA weak 2"])
    assert counts["LRU-LA strong 2"].tolist() == counts["OPT"].tolist()


def test_zipf_separates_lru_from_fifo():
    row = zipf_ratios()
    assert round(row["LRU"], 2) == 1.82
    assert round(row["FIFO"], 2) == 2.06


def main():
    counts = cost_counts(N, N_PAGES, K)
    print(f"All {N_PAGES**N:,} sequences of length {N} over {N_PAGES} pages, k = {K}\n")
    print(f"{'algorithm':<17}{'avg faults':>10}   sequences with 0, 1, ..., {N} faults")
    for name, c in counts.items():
        print(f"{name:<17}{average(c):>10.3f}   {c.tolist()}")

    print("\nBijective comparisons")
    names = list(counts)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if counts[a].tolist() == counts[b].tolist():
                print(f"  {a} equals {b}")
            elif strictly_better(counts[a], counts[b]):
                print(f"  {a} is strictly better than {b}")
            elif strictly_better(counts[b], counts[a]):
                print(f"  {b} is strictly better than {a}")
            else:
                print(f"  {a} and {b} are not comparable")

    row = zipf_ratios()
    print("\nZipf trace, 10,000 requests over 64 pages, k = 16")
    print(f"  LRU/OPT  = {row['LRU']:.4f}")
    print(f"  FIFO/OPT = {row['FIFO']:.4f}")


if __name__ == "__main__":
    main()
