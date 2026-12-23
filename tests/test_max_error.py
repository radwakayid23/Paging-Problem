"""Values behind the max error table of the report.

Four predictors get noise with the same average size (80 requests) but very
different maximum sizes. If the maximum error described a predictor well, the
one with the largest maximum would do worst. It does best.

    pytest tests/test_max_error.py        # check the values
    python tests/test_max_error.py        # print the table

Setup: k = 10, window length 3, 10,000 requests over 40 pages, 5 seeds. The
trace drifts: 95% of the requests are uniform over a working set of 12 pages,
6 of which are replaced every 500 requests, and the rest are uniform over all
pages. This is not the working-set trace of ``caching.traces``, which draws a
whole new set in each phase and never leaves it.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

if __name__ == "__main__":  # pytest takes this path from pyproject.toml
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from caching.algorithms import BlindOracle, HybridMarker, PredictiveMarker, opt_faults
from caching.context import online_context
from caching.simulator import simulate
from caching.utils import next_occurrence

N, N_PAGES, K, ELL = 10_000, 40, 10, 3
MEAN_ERROR = 80
SEEDS = range(5)

COLUMNS = ("avg err", "max err", "wrong %", "BO", "PredMarker", "Hybrid(3)")


def drifting_trace(rng):
    working_set = rng.choice(N_PAGES, 12, replace=False)
    out = []
    for t in range(N):
        if t and t % 500 == 0:
            outside = np.setdiff1d(np.arange(N_PAGES), working_set)
            working_set = np.concatenate([working_set[6:], rng.choice(outside, 6, replace=False)])
        if rng.random() < 0.95:
            out.append(int(working_set[rng.integers(12)]))
        else:
            out.append(int(rng.integers(N_PAGES)))
    return out


def sparse(rng, n, share):
    """A ``share`` of the predictions is off by ``MEAN_ERROR / share``, the rest are exact."""
    wrong = rng.random(n) < share
    return np.where(wrong, rng.choice([-1, 1], n) * (MEAN_ERROR / share), 0.0)


# Each shape has mean absolute value MEAN_ERROR.
NOISE = {
    "none": lambda rng, n: np.zeros(n),
    "uniform in +-160": lambda rng, n: rng.uniform(-2 * MEAN_ERROR, 2 * MEAN_ERROR, n),
    "Gaussian": lambda rng, n: rng.normal(0, MEAN_ERROR * math.sqrt(math.pi / 2), n),
    "10% off by +-800": lambda rng, n: sparse(rng, n, 0.10),
    "1% off by +-8000": lambda rng, n: sparse(rng, n, 0.01),
}


def table():
    """``{noise shape: {column: mean over seeds}}``."""
    rows = {shape: [] for shape in NOISE}
    for seed in SEEDS:
        trace = drifting_trace(np.random.default_rng(1000 + seed))
        opt = opt_faults(trace, K)
        truth = next_occurrence(trace).astype(float)
        for shape, noise in NOISE.items():
            rng = np.random.default_rng(seed * 7919 + MEAN_ERROR)
            # A prediction cannot point to the past. This clipping is why the
            # realized average error is below MEAN_ERROR.
            preds = np.maximum(truth + noise(rng, N), np.arange(N) + 1)
            error = np.abs(preds - truth)
            ctx = online_context(trace, ell=ELL, predictions=preds)
            ratios = [
                simulate(policy, trace, K, seed=seed, context_fn=ctx).faults / opt
                for policy in (BlindOracle(), PredictiveMarker(), HybridMarker(ELL))
            ]
            rows[shape].append([error.mean(), error.max(), 100 * np.mean(error > 0), *ratios])
    return {
        shape: dict(zip(COLUMNS, np.mean(values, axis=0).tolist())) for shape, values in rows.items()
    }


@pytest.fixture(scope="module")
def results():
    return table()


@pytest.mark.parametrize(
    "shape, expected",
    [
        ("none", (0, 0, 0, 1.00, 1.38, 1.38)),
        ("uniform in +-160", (47, 160, 96, 1.86, 2.06, 1.79)),
        ("Gaussian", (46, 388, 96, 1.85, 2.06, 1.79)),
        ("10% off by +-800", (41, 800, 9, 1.32, 1.55, 1.49)),
        ("1% off by +-8000", (40, 8000, 1, 1.06, 1.40, 1.39)),
    ],
)
def test_max_error_table(results, shape, expected):
    row = results[shape]
    got = [round(row[c], 0 if i < 3 else 2) for i, c in enumerate(COLUMNS)]
    assert got == list(expected)


def test_largest_max_error_gives_the_best_noisy_predictor(results):
    noisy = {shape: row for shape, row in results.items() if shape != "none"}
    largest = max(noisy, key=lambda shape: noisy[shape]["max err"])
    for algorithm in COLUMNS[3:]:
        assert min(noisy, key=lambda shape: noisy[shape][algorithm]) == largest


def main():
    print(f"{'noise':<18}" + "".join(f"{c:>12}" for c in COLUMNS))
    for shape, row in table().items():
        print(
            f"{shape:<18}"
            + "".join(f"{row[c]:>12.1f}" for c in COLUMNS[:3])
            + "".join(f"{row[c]:>12.4f}" for c in COLUMNS[3:])
        )


if __name__ == "__main__":
    main()
