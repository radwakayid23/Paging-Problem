"""Build the side information passed to a policy at each request."""

from __future__ import annotations

from typing import Optional, Sequence

from caching.algorithms.base import RequestContext
from caching.lookahead import strong_lookahead, weak_lookahead
from caching.simulator import as_page_list

WINDOWS = {"strong": strong_lookahead, "weak": weak_lookahead}


def online_context(
    trace: Sequence,
    ell: int = 0,
    predictions: Optional[Sequence] = None,
    lookahead: str = "strong",
):
    """``t -> RequestContext`` for a lookahead window and/or next-arrival predictions.

    ``ell`` is the window length (0 means no window). ``lookahead`` is
    ``"strong"`` (next ℓ distinct pages) or ``"weak"`` (next ℓ requests).
    ``predictions[t]`` is the predicted next-arrival time of the page
    requested at time ``t``.
    """
    if lookahead not in WINDOWS:
        raise ValueError(f"lookahead must be one of {sorted(WINDOWS)}, got {lookahead!r}")
    window_at = WINDOWS[lookahead]
    pages = as_page_list(trace)
    preds = None if predictions is None else list(predictions)
    if preds is not None and len(preds) != len(pages):
        raise ValueError("predictions must have one entry per request")

    def context_fn(t: int) -> Optional[RequestContext]:
        window = window_at(pages, t, ell) if ell else None
        pred = None if preds is None else preds[t]
        if window is None and pred is None:
            return None
        return RequestContext(lookahead=window, prediction=pred)

    return context_fn
