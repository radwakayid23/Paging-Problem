# Online Caching with Lookahead and ML Predictions

Code for the EECS 6111 final report *Online Caching with Lookahead and ML
Predictions: A Survey*. It simulates online paging algorithms that use the
past only, an exact lookahead window, predicted next-arrival times, or both,
and compares each with Belady's offline optimum (FIF / OPT).

## Algorithms

| Class | File | Information used | Source |
| --- | --- | --- | --- |
| `LRU`, `FIFO` | `src/caching/algorithms/classic.py` | past requests | Sleator and Tarjan (1985) |
| `Marker` | `src/caching/algorithms/classic.py` | past requests, random eviction | Fiat et al. (1991) |
| `opt_faults` (FIF) | `src/caching/algorithms/offline.py` | the whole trace | Belady (1966) |
| `LRULookahead` | `src/caching/algorithms/lookahead.py` | strong lookahead of length ℓ | Albers (1997) |
| `BlindOracle` | `src/caching/algorithms/predictive.py` | predicted next arrivals | Lykouris and Vassilvitskii (2018) |
| `PredictiveMarker` | `src/caching/algorithms/predictive.py` | predicted next arrivals | Lykouris and Vassilvitskii (2018) |
| `HybridMarker` | `src/caching/algorithms/predictive.py` | predictions and a strong-lookahead window | this project |

`COMPARISON.md` lists the proved bounds for each algorithm. All code was
written for this project; no third-party code is included.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/radwakayid23/Paging-Problem.git
cd Paging-Problem
pip install numpy matplotlib pytest
```

Only `numpy` is needed to run the experiments, `matplotlib` to draw the
figures, and `pytest` to run the tests. `requirements.txt` lists a wider
development environment.

## Reproduce the results in the report

The CSV files and figures used in the report are committed in `results/` and
`figures/`. To regenerate them:

Run from the `src` directory:

```bash
cd src
python -m caching.experiments --out ../results   # about 15 s, writes 5 CSV files
python -m caching.plots --results ../results --out ../figures   # 3 PDF figures
```

`python -m caching.experiments --quick` runs a short version (a few seconds)
for a smoke test.

All randomness uses fixed seeds, so every run gives the same numbers. Each
value is the number of faults of an algorithm divided by the number of faults
of OPT on the same trace. Randomized algorithms and noisy predictions are
averaged over 5 seeds; columns ending in ` sd` give the sample standard
deviation over those seeds.

| Output | Report | Contents |
| --- | --- | --- |
| `1_cache_size.csv` | Sec. 6 (Experiments) | LRU, FIFO, Marker for k = 4, 8, 16 |
| `2_lookahead.csv` | Sec. 6, Fig. `fig_lookahead` (a) | LRU-LA(ℓ) for ℓ = 0..8 on four traces |
| `2b_weak_vs_strong.csv` | Sec. 6, Fig. `fig_lookahead` (b) | weak vs strong windows on the trace that repeats each request ℓ+1 times |
| `3_prediction_error.csv` | Sec. 6, Table 1, Fig. `fig_error` | blind oracle and Predictive Marker under early-only and late-only noise |
| `4_hybrid.csv` | Sec. 6, Fig. `fig_hybrid` | Predictive Marker, LRU-LA(ℓ), Hybrid(ℓ) under two-sided noise |

Tables 3 and 4 come from two test files, which print their values when run
directly. Run from the repository root:

```bash
python tests/test_max_error.py    # Table 3, a few seconds
python tests/test_bijective.py    # Table 4, about 12 s
```

| Script | Report | Contents |
| --- | --- | --- |
| `test_max_error.py` | Sec. 7.1, Table 3 | blind oracle, Predictive Marker and Hybrid(3) under noise of equal average size but different maximum error |
| `test_bijective.py` | Sec. 7.4, Table 4 | LRU, FIFO, LRU with lookahead and OPT on all 4^10 sequences of length 10 over 4 pages, k = 3 |

`test_max_error.py` uses its own drifting trace, described at the top of the
file, not the working-set trace below. `pytest` checks the values of both
tables.

### Setup

- Traces (`src/caching/traces.py`): 10,000 requests over 4k pages with
  k = 10 unless stated. Uniform, Zipf (exponent 1), working-set (1.5k pages,
  changing every 20k requests), and the cycle over k+1 pages.
- Noise (`src/caching/predictions.py`): the true next arrival plus independent
  noise of scale σ per request: |N(0, σ)| added (late only), subtracted
  (early only), or N(0, σ) (both). A prediction is never earlier than the next
  request.

## Tests

```bash
pytest          # from the repository root
```

The tests check each algorithm on small hand-made traces, compare OPT with a
brute-force search, and run the quick experiments to confirm that the
measured ratios respect the proved bounds.

## Other tools

- `python -m caching.demo` prints what each algorithm does on a five-request
  example.
- `python -m caching.stepper` writes an offline HTML page that steps through
  LRU, LRU-LA(ℓ), Predictive Marker and Hybrid(ℓ) one request at a time.

## Repository layout

```
src/caching/
  algorithms/      the paging algorithms
  simulator.py     runs one algorithm on one trace and counts faults
  context.py       builds the lookahead window and predictions for each step
  lookahead.py     weak and strong lookahead windows
  predictions.py   noisy next-arrival predictions and the errors η+, η-
  traces.py        trace generators
  experiments.py   the experiments in the report
  plots.py         the figures in the report
tests/             pytest tests
COMPARISON.md      bounds and a summary of the measured results
```
