"""Build the side information passed to a policy at each request."""

from __future__ import annotations

from typing import Optional, Sequence

from caching.algorithms.base import RequestContext
from caching.lookahead import strong_lookahead
from caching.simulator import as_page_list


def online_context(trace: Sequence, ell: int = 0, predictions: Optional[Sequence] = None):
    """``t -> RequestContext`` for strong lookahead and/or next-arrival predictions.

    ``ell`` is the strong-lookahead length (0 means no window). ``predictions[t]``
    is the predicted next-arrival time of the page requested at time ``t``.
    """
    pages = as_page_list(trace)
    preds = None if predictions is None else list(predictions)
    if preds is not None and len(preds) != len(pages):
        raise ValueError("predictions must have one entry per request")

    def context_fn(t: int) -> Optional[RequestContext]:
        window = strong_lookahead(pages, t, ell) if ell else None
        pred = None if preds is None else preds[t]
        if window is None and pred is None:
            return None
        return RequestContext(lookahead=window, prediction=pred)

    return context_fn
