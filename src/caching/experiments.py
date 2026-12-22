"""The proposal's comparison stage, on generated traces.

    python -m caching.experiments            # full run
    python -m caching.experiments --quick    # short traces, for a smoke test
    python -m caching.experiments --out results

Every number is (faults of the algorithm) / (faults of Belady's OPT) on the
same trace, averaged over seeds for randomized algorithms and noisy
predictions. Columns ending in " sd" are the sample standard deviation of that
ratio over the seeds. Each table has the proved bound next to the measured ratio.

1. Cache size: LRU, FIFO, and Marker as ``k`` changes.
2. Lookahead: LRU-LA(ℓ) for ``ℓ = 0 .. k-2``, and weak vs strong windows on
   the trace that defeats weak lookahead.
3. Prediction error: blind oracle and Predictive Marker as noise grows, with
   late-only noise (``η+``) and early-only noise (``η-``) run separately.
4. Hybrid: Predictive Marker, LRU-LA(ℓ), and Hybrid(ℓ) on the same traces.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Callable, Optional

import numpy as np

from caching import traces
from caching.algorithms import (
    FIFO,
    LRU,
    BlindOracle,
    HybridMarker,
    LRULookahead,
    Marker,
    PredictiveMarker,
    opt_faults,
)
from caching.context import online_context
from caching.predictions import arrival_error, noisy_arrivals
from caching.simulator import simulate
from caching.utils import harmonic, next_occurrence


def pm_bound(eta: float, opt: int, k: int) -> float:
    """Predictive Marker's absolute-loss bound (Lykouris and Vassilvitskii, Corollary 1)."""
    return min(2 + 2 * math.sqrt(4 * eta / opt + 1), 4 * harmonic(k))


def mean_faults(make, trace, k, seeds, context_fn=None) -> float:
    return float(np.mean([simulate(make(), trace, k, seed=s, context_fn=context_fn).faults for s in seeds]))


def sd(values) -> float:
    """Sample standard deviation over seeds (0 for a single value)."""
    values = list(values)
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def make_traces(n: int, k: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_pages = 4 * k
    return {
        "uniform": traces.uniform(n, n_pages, rng),
        "zipf": traces.zipf(n, n_pages, rng, a=1.0),
        "working-set": traces.working_set(n, n_pages, rng, set_size=k + k // 2, phase_len=20 * k),
        "cyclic(k+1)": traces.cyclic(n, k + 1),
    }


# ----------------------------------------------------------- 1. cache size
def exp_cache_size(n: int, ks, seeds) -> list:
    rows = []
    for k in ks:
        for name, trace in make_traces(n, k, seed=k).items():
            opt = opt_faults(trace, k)
            marker = [simulate(Marker(), trace, k, seed=s).faults for s in seeds]
            rows.append(
                {
                    "trace": name,
                    "k": k,
                    "OPT": opt,
                    "LRU": mean_faults(LRU, trace, k, [0]) / opt,
                    "FIFO": mean_faults(FIFO, trace, k, [0]) / opt,
                    "Marker": float(np.mean(marker)) / opt,
                    "Marker sd": sd(marker) / opt,
                    "bound LRU/FIFO": k,
                    "bound Marker": round(2 * harmonic(k), 2),
                }
            )
    return rows


# ------------------------------------------------------------ 2. lookahead
def exp_lookahead(n: int, k: int) -> list:
    rows = []
    for name, trace in make_traces(n, k, seed=100).items():
        opt = opt_faults(trace, k)
        for ell in range(0, k - 1):
            faults = simulate(LRULookahead(ell), trace, k, context_fn=online_context(trace, ell=ell)).faults
            rows.append(
                {
                    "trace": name,
                    "k": k,
                    "ell": ell,
                    "LRU-LA/OPT": faults / opt,
                    "bound k-ell": k - ell,
                    "within bound": faults <= (k - ell) * opt + k,
                }
            )
    return rows


def exp_weak_vs_strong(n: int, k: int) -> list:
    """Repeat each request ℓ+1 times: a weak window of ℓ then sees only the current page."""
    rows = []
    base = traces.cyclic(n // 4, k + 1)
    for ell in (1, 2, 4, k - 2):
        trace = traces.repeat_each(base, ell + 1)
        opt = opt_faults(trace, k)
        lru = simulate(LRU(), trace, k).faults
        weak = simulate(
            LRULookahead(ell), trace, k, context_fn=online_context(trace, ell=ell, lookahead="weak")
        ).faults
        strong = simulate(LRULookahead(ell), trace, k, context_fn=online_context(trace, ell=ell)).faults
        rows.append(
            {
                "k": k,
                "ell": ell,
                "LRU/OPT": lru / opt,
                "weak LRU-LA/OPT": weak / opt,
                "strong LRU-LA/OPT": strong / opt,
                "bound strong": k - ell,
            }
        )
    return rows


# ----------------------------------------------------- 3. prediction error
def exp_prediction_error(n: int, k: int, sigmas, seeds) -> list:
    rows = []
    for name in ("zipf", "working-set", "uniform"):
        trace = make_traces(n, k, seed=200)[name]
        opt = opt_faults(trace, k)
        y = next_occurrence(trace)
        lru = mean_faults(LRU, trace, k, [0]) / opt
        marker = mean_faults(Marker, trace, k, seeds) / opt
        for direction in ("late", "early"):
            for sigma in sigmas:
                blind, pm, eta_p, eta_m = [], [], [], []
                for s in seeds:
                    preds = noisy_arrivals(trace, sigma, direction, rng=np.random.default_rng(1000 + s))
                    err = arrival_error(y, preds)
                    eta_p.append(err.eta_plus)
                    eta_m.append(err.eta_minus)
                    ctx = online_context(trace, predictions=preds)
                    blind.append(simulate(BlindOracle(), trace, k, context_fn=ctx).faults)
                    pm.append(simulate(PredictiveMarker(), trace, k, seed=s, context_fn=ctx).faults)
                eta = float(np.mean(eta_p) + np.mean(eta_m))
                rows.append(
                    {
                        "trace": name,
                        "error": direction,
                        "sigma": sigma,
                        "eta+/OPT": float(np.mean(eta_p)) / opt,
                        "eta-/OPT": float(np.mean(eta_m)) / opt,
                        "BlindOracle": float(np.mean(blind)) / opt,
                        "BlindOracle sd": sd(blind) / opt,
                        "PredictiveMarker": float(np.mean(pm)) / opt,
                        "PredictiveMarker sd": sd(pm) / opt,
                        "Marker": marker,
                        "LRU": lru,
                        "PM bound": pm_bound(eta, opt, k),
                    }
                )
    return rows


# -------------------------------------------------------------- 4. hybrid
def exp_hybrid(n: int, k: int, ells, sigmas, seeds) -> list:
    rows = []
    for name in ("working-set", "zipf"):
        trace = make_traces(n, k, seed=300)[name]
        opt = opt_faults(trace, k)
        for ell in ells:
            la = simulate(LRULookahead(ell), trace, k, context_fn=online_context(trace, ell=ell)).faults
            for sigma in sigmas:
                pm, hy = [], []
                for s in seeds:
                    preds = noisy_arrivals(trace, sigma, "both", rng=np.random.default_rng(2000 + s))
                    pm.append(
                        simulate(
                            PredictiveMarker(), trace, k, seed=s, context_fn=online_context(trace, predictions=preds)
                        ).faults
                    )
                    hy.append(
                        simulate(
                            HybridMarker(ell),
                            trace,
                            k,
                            seed=s,
                            context_fn=online_context(trace, ell=ell, predictions=preds),
                        ).faults
                    )
                rows.append(
                    {
                        "trace": name,
                        "ell": ell,
                        "sigma": sigma,
                        "PredictiveMarker": float(np.mean(pm)) / opt,
                        "PredictiveMarker sd": sd(pm) / opt,
                        "LRU-LA": la / opt,
                        "Hybrid": float(np.mean(hy)) / opt,
                        "Hybrid sd": sd(hy) / opt,
                    }
                )
    return rows


# --------------------------------------------------------------- output
def print_table(title: str, rows: list) -> None:
    print(f"\n=== {title} ===")
    if not rows:
        return
    cols = list(rows[0])
    cells = [[_fmt(r[c]) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    print("  ".join(c.rjust(w) for c, w in zip(cols, widths)))
    for row in cells:
        print("  ".join(v.rjust(w) for v, w in zip(row, widths)))


def write_csv(path: str, rows: list) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def run(quick: bool = False, out: Optional[str] = None) -> dict:
    n = 2000 if quick else 10000
    seeds = range(2 if quick else 5)
    sigmas = (0, 10, 100, 1000) if quick else (0, 10, 50, 200, 1000, 5000)
    k = 10
    experiments: dict[str, Callable[[], list]] = {
        "1_cache_size": lambda: exp_cache_size(n, (4, 8, 16), seeds),
        "2_lookahead": lambda: exp_lookahead(n, k),
        "2b_weak_vs_strong": lambda: exp_weak_vs_strong(n, k),
        "3_prediction_error": lambda: exp_prediction_error(n, k, sigmas, seeds),
        "4_hybrid": lambda: exp_hybrid(n, k, (1, 3), sigmas, seeds),
    }
    results = {}
    for name, fn in experiments.items():
        rows = fn()
        results[name] = rows
        print_table(name, rows)
        if out:
            os.makedirs(out, exist_ok=True)
            write_csv(os.path.join(out, f"{name}.csv"), rows)
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="short traces and fewer seeds")
    parser.add_argument("--out", help="directory for one CSV per experiment")
    args = parser.parse_args(argv)
    run(quick=args.quick, out=args.out)


if __name__ == "__main__":
    main()
