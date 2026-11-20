from caching import experiments, traces

import numpy as np


def test_trace_generators():
    rng = np.random.default_rng(0)
    assert traces.cyclic(5, 3) == [0, 1, 2, 0, 1]
    assert traces.repeat_each([1, 2], 3) == [1, 1, 1, 2, 2, 2]
    ws = traces.working_set(400, 50, rng, set_size=5, phase_len=100)
    assert len(ws) == 400
    assert all(len(set(ws[i : i + 100])) <= 5 for i in range(0, 400, 100))
    z = traces.zipf(5000, 20, rng)
    assert z.count(0) > z.count(19)


def test_quick_run_matches_the_theory(tmp_path):
    results = experiments.run(quick=True, out=str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{name}.csv" for name in results)

    for row in results["2_lookahead"]:
        assert row["within bound"]

    for row in results["2b_weak_vs_strong"]:
        assert row["weak LRU-LA/OPT"] == row["LRU/OPT"]
        assert row["strong LRU-LA/OPT"] < row["LRU/OPT"]

    for row in results["3_prediction_error"]:
        if row["sigma"] == 0:
            assert row["BlindOracle"] == 1.0
            assert row["PredictiveMarker"] <= 2.0
        assert row["PredictiveMarker"] <= row["PM bound"]
