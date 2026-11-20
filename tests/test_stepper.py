import json

from caching import stepper
from caching.demo import K, PREDICTIONS, TRACE


def _column(data, prefix):
    return next(c for c in data["columns"] if c["name"].startswith(prefix))


def test_demo_steps_show_the_key_eviction():
    data = stepper.record(TRACE, K, 1, PREDICTIONS)
    assert data["opt"] == 4

    lru = _column(data, "LRU")["steps"]
    la = _column(data, "LRU-LA")["steps"]
    hybrid = _column(data, "Hybrid")["steps"]
    pm = _column(data, "Predictive")["steps"]

    assert lru[3]["evicted"] == [1] and lru[4]["fault"]
    assert la[3]["evicted"] == [2] and not la[4]["fault"]
    assert la[3]["window"] == [1]
    assert pm[3]["evicted"] == [1] and "t=100" in pm[3]["reason"]
    assert "1" not in pm[3]["predicted"]  # boxes show the cache after the eviction
    assert hybrid[3]["evicted"] == [2] and not hybrid[4]["fault"]
    assert [lru[-1]["faults"], la[-1]["faults"], pm[-1]["faults"], hybrid[-1]["faults"]] == [5, 4, 5, 4]


def test_slots_always_match_the_cache_size():
    trace = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
    data = stepper.record(trace, 3, 1, [float(len(trace))] * len(trace))
    for col in data["columns"]:
        for s in col["steps"]:
            assert len(s["slots"]) == 3
            assert s["page"] in s["slots"]
            assert not set(s["evicted"]) & set(s["slots"])


def test_html_page_embeds_the_recorded_steps(tmp_path):
    path = tmp_path / "stepper.html"
    stepper.main(["--out", str(path), "--no-open"])
    page = path.read_text()
    payload = page.split("const D = ", 1)[1].split(";\nlet step", 1)[0]
    assert json.loads(payload)["trace"] == TRACE
