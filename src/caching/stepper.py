"""Step through a trace request by request, in the browser.

    python -m caching.stepper                       # the five-request demo
    python -m caching.stepper --trace "1 2 3 4 1 2 3 4" --k 3 --ell 1
    python -m caching.stepper --trace "..." --predictions reversed

Runs LRU, LRU-LA(ℓ), Predictive Marker, and Hybrid(ℓ) through the simulator
one request at a time, records the cache and what each algorithm could see,
and writes a single offline HTML page. Use the arrow keys or space to step.

Without ``--trace`` the predictions are the demo's wrong ones (page 1 is
predicted to return far away). With ``--trace`` they are the true
next-arrival times (``perfect``) or those times in reverse order (``reversed``).
"""

from __future__ import annotations

import argparse
import json
import os
import webbrowser

import numpy as np

from caching.algorithms import LRU, HybridMarker, LRULookahead, PredictiveMarker, opt_faults
from caching.context import online_context
from caching.demo import K as DEMO_K
from caching.demo import PREDICTIONS as DEMO_PREDICTIONS
from caching.demo import TRACE as DEMO_TRACE
from caching.predictions import reversed_predictions
from caching.simulator import simulate
from caching.utils import next_occurrence


def _algorithms(ell: int):
    """(name, what it sees, factory, uses the window, uses predictions)."""
    return [
        ("LRU", "the past only", LRU, False, False),
        (f"LRU-LA({ell})", f"exact window: next {ell} distinct page(s)", lambda: LRULookahead(ell), True, False),
        ("Predictive Marker", "predicted return times", PredictiveMarker, False, True),
        (f"Hybrid({ell})", "window + predictions", lambda: HybridMarker(ell), True, True),
    ]


def _fmt_time(x) -> str:
    if x is None:
        return "?"
    x = float(x)
    return "never" if x == float("inf") else str(int(round(x)))


def _reason(name, policy, page, evicted, window, predicted, last) -> str:
    if not evicted:
        return f"miss: page {page} loaded (cache not full yet)"
    v = evicted[0]
    if isinstance(policy, PredictiveMarker):
        if policy.last_rule == "random":
            return f"miss: evicts {v} at random (blame chain longer than H_k)"
        when = _fmt_time(predicted.get(v))
        if window and v not in window and any(p in window for p in policy.cache | {v}):
            return f"miss: window {window} protects its pages; of the rest, evicts {v} (predicted t={when})"
        return f"miss: evicts {v}, predicted to return furthest (t={when})"
    if isinstance(policy, LRULookahead) and window:
        return f"miss: evicts {v}, least recently used among pages not in the window {window}"
    return f"miss: evicts {v}, least recently used (last seen t={last.get(v)})"


def record(trace, k: int, ell: int, predictions, seed: int = 0) -> dict:
    """Per-request snapshots for each algorithm, checked against ``simulate``."""
    columns = []
    for name, sees, make, uses_window, uses_pred in _algorithms(ell):
        ctx_at = online_context(
            trace, ell=ell if uses_window else 0, predictions=predictions if uses_pred else None
        )
        policy = make()
        policy.reset(k, rng=np.random.default_rng(seed))
        slots: list = [None] * k  # a page keeps its box until it is evicted
        predicted: dict = {}
        last: dict = {}
        steps, faults = [], 0
        for t, page in enumerate(trace):
            ctx = ctx_at(t)
            window = list(dict.fromkeys(ctx.lookahead)) if ctx is not None and ctx.lookahead else []
            fault, evicted = policy.request(t, page, ctx)
            faults += fault
            if fault:
                reason = _reason(name, policy, page, evicted, window, predicted, last)
            else:
                reason = f"hit: page {page} is already in the cache"
            for v in evicted:
                slots[slots.index(v)] = None
            if fault:
                slots[slots.index(None)] = page
            last[page] = t
            if uses_pred:
                predicted[page] = float(predictions[t])
            steps.append(
                {
                    "t": t,
                    "page": page,
                    "fault": bool(fault),
                    "evicted": list(evicted),
                    "slots": list(slots),
                    "window": window if uses_window else None,
                    "predicted": {str(p): _fmt_time(predicted.get(p)) for p in policy.cache} if uses_pred else None,
                    "marked": sorted(policy.marked) if uses_pred else [],
                    "reason": reason,
                    "faults": faults,
                }
            )
        expected = simulate(make(), trace, k, seed=seed, context_fn=ctx_at).faults
        if expected != faults:
            raise AssertionError(f"{name}: stepper counted {faults} faults, simulator {expected}")
        columns.append({"name": name, "sees": sees, "steps": steps})
    return {
        "trace": list(trace),
        "k": k,
        "ell": ell,
        "opt": opt_faults(trace, k),
        "predictions": [_fmt_time(p) for p in predictions],
        "columns": columns,
    }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Paging step by step</title>
<style>
  :root { --miss:#c0392b; --hit:#1e8449; --new:#d5f5e3; --gone:#fadbd8; --win:#fef5e7; --ink:#1b2631; }
  * { box-sizing:border-box; }
  body { font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif; color:var(--ink); margin:0; padding:28px 36px; background:#fbfcfc; }
  h1 { font-size:30px; margin:0 0 4px; }
  .sub { font-size:18px; color:#566573; margin-bottom:22px; }
  .reqs { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:8px; }
  .req { width:54px; height:54px; border-radius:10px; border:2px solid #aab7b8; display:flex; flex-direction:column; align-items:center; justify-content:center; font-size:24px; font-weight:600; background:#fff; }
  .req small { font-size:11px; font-weight:400; color:#7f8c8d; }
  .req.done { opacity:.45; }
  .req.now { border-color:#2e86c1; box-shadow:0 0 0 4px #aed6f1; opacity:1; }
  .preds { font-size:14px; color:#7f8c8d; margin:0 0 22px; }
  .grid { display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:18px; }
  .col { background:#fff; border:1px solid #d5dbdb; border-radius:14px; padding:16px 16px 14px; display:flex; flex-direction:column; }
  .head { min-height:96px; }
  .col h2 { font-size:22px; margin:0; }
  .sees { font-size:14px; color:#7f8c8d; margin:2px 0 12px; }
  .slots { display:flex; gap:10px; margin-bottom:10px; }
  .slot { flex:1; height:84px; border-radius:12px; border:2px solid #aab7b8; display:flex; flex-direction:column; align-items:center; justify-content:center; font-size:34px; font-weight:700; background:#fff; position:relative; }
  .slot.empty { border-style:dashed; color:#ccd1d1; font-weight:400; }
  .slot.new { background:var(--new); border-color:var(--hit); }
  .slot.hitnow { border-color:var(--hit); box-shadow:0 0 0 4px #abebc6; }
  .slot.inwin { background:var(--win); }
  .slot .p { font-size:12px; font-weight:400; color:#7f8c8d; white-space:nowrap; }
  .slot .m { position:absolute; top:4px; right:8px; font-size:15px; color:#b9770e; }
  .badge { display:inline-block; font-size:18px; font-weight:700; padding:3px 12px; border-radius:8px; color:#fff; }
  .badge.miss { background:var(--miss); } .badge.hit { background:var(--hit); }
  .gone { font-size:16px; color:var(--miss); margin-left:8px; }
  .reason { font-size:15px; min-height:66px; margin:8px 0 6px; }
  .status { min-height:34px; }
  .win { font-size:14px; color:#9c640c; min-height:18px; }
  .faults { font-size:18px; margin-top:6px; } .faults b { font-size:26px; }
  .bar { display:flex; align-items:center; flex-wrap:wrap; gap:12px; margin-top:22px; font-size:16px; color:#566573; }
  button { font-size:16px; padding:8px 16px; border-radius:8px; border:1px solid #aab7b8; background:#fff; cursor:pointer; white-space:nowrap; }
  .legend { white-space:nowrap; }
  .legend span { display:inline-block; width:14px; height:14px; border-radius:3px; vertical-align:-2px; margin:0 4px 0 12px; border:1px solid #aab7b8; }
</style></head><body>
<h1>Paging, one request at a time</h1>
<div class="sub" id="sub"></div>
<div class="reqs" id="reqs"></div>
<div class="preds" id="preds"></div>
<div class="grid" id="grid"></div>
<div class="bar">
  <button onclick="go(-1)">&larr; back</button><button onclick="go(1)">next &rarr;</button><button onclick="reset()">reset</button>
  <span id="pos"></span>
  <span class="legend"><span style="background:#d5f5e3"></span>just loaded<span style="background:#fef5e7"></span>in the window<span style="border:none;color:#b9770e;width:auto">&#9733;</span>marked</span>
</div>
<script>
const D = __DATA__;
let step = 0; // 0 = before any request
const N = D.trace.length;
document.getElementById('sub').textContent =
  `cache size k = ${D.k}  ·  window ℓ = ${D.ell}  ·  OPT (Belady, sees the whole future) = ${D.opt} faults`;
function render() {
  const reqs = document.getElementById('reqs'); reqs.innerHTML = '';
  D.trace.forEach((p, i) => {
    const d = document.createElement('div');
    d.className = 'req' + (i < step - 1 ? ' done' : '') + (i === step - 1 ? ' now' : '');
    d.innerHTML = `${p}<small>t=${i}</small>`; reqs.appendChild(d);
  });
  document.getElementById('preds').textContent =
    `predicted next return of each request (${N} or later = not again in this trace): ` +
    D.predictions.map((p, i) => `t${i}→${p}`).join('  ');
  const grid = document.getElementById('grid'); grid.innerHTML = '';
  D.columns.forEach(c => {
    const s = step > 0 ? c.steps[step - 1] : null;
    const col = document.createElement('div'); col.className = 'col';
    let h = `<div class="head"><h2>${c.name}</h2><div class="sees">sees: ${c.sees}</div></div>`;
    const slots = s ? s.slots : Array(D.k).fill(null);
    h += '<div class="slots">';
    slots.forEach(p => {
      if (p === null) { h += '<div class="slot empty">–</div>'; return; }
      let cls = 'slot';
      if (s && p === s.page && s.fault) cls += ' new';
      if (s && p === s.page && !s.fault) cls += ' hitnow';
      if (s && s.window && s.window.includes(p)) cls += ' inwin';
      const pr = s && s.predicted ? `<span class="p">next ≈ ${s.predicted[p] ?? '?'}</span>` : '';
      const mk = s && s.marked && s.marked.includes(p) ? '<span class="m">&#9733;</span>' : '';
      h += `<div class="${cls}">${mk}${p}${pr}</div>`;
    });
    h += '</div>';
    if (s) {
      h += `<div class="status"><span class="badge ${s.fault ? 'miss' : 'hit'}">${s.fault ? 'MISS' : 'HIT'}</span>`;
      if (s.evicted.length) h += `<span class="gone">evicted ${s.evicted.join(', ')}</span>`;
      h += `</div><div class="reason">${s.reason}</div>`;
      const win = !s.window ? '' : s.window.length ? 'window: [' + s.window.join(', ') + ']' : 'window: empty (no requests left)';
      h += `<div class="win">${win}</div>`;
    } else {
      h += '<div class="status"></div><div class="reason">press → to serve the first request</div><div class="win"></div>';
    }
    h += `<div class="faults">faults so far: <b>${s ? s.faults : 0}</b></div>`;
    col.innerHTML = h; grid.appendChild(col);
  });
  document.getElementById('pos').textContent = step === 0 ? 'start' : `request ${step} of ${N}`;
}
function go(d) { step = Math.max(0, Math.min(N, step + d)); render(); }
function reset() { step = 0; render(); }
document.addEventListener('keydown', e => {
  if (e.key === 'ArrowRight' || e.key === ' ') { e.preventDefault(); go(1); }
  if (e.key === 'ArrowLeft') go(-1);
  if (e.key === 'r' || e.key === 'R') reset();
});
render();
</script></body></html>
"""


def write_html(data: dict, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = json.dumps(data).replace("</", "<\\/")
    with open(path, "w") as f:
        f.write(PAGE.replace("__DATA__", payload))
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", help='requests separated by spaces, e.g. "1 2 3 4 1"')
    parser.add_argument("--k", type=int, help="cache size")
    parser.add_argument("--ell", type=int, default=1, help="window length (distinct pages)")
    parser.add_argument("--predictions", choices=("perfect", "reversed"), default="perfect")
    parser.add_argument("--out", default="results/stepper.html")
    parser.add_argument("--no-open", action="store_true", help="write the page without opening it")
    args = parser.parse_args(argv)

    if args.trace:
        trace = [int(x) for x in args.trace.split()]
        k = args.k or 3
        if args.predictions == "reversed":
            preds = reversed_predictions(trace).tolist()
        else:
            preds = next_occurrence(trace).astype(float).tolist()
    else:
        trace, k, preds = DEMO_TRACE, args.k or DEMO_K, DEMO_PREDICTIONS
    path = write_html(record(trace, k, args.ell, preds), args.out)
    print(f"wrote {path}")
    if not args.no_open:
        webbrowser.open("file://" + os.path.abspath(path))


if __name__ == "__main__":
    main()
