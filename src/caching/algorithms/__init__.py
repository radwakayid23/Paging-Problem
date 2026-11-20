"""Caching policies and a name -> class registry."""

from caching.algorithms.base import CachePolicy, RequestContext
from caching.algorithms.classic import FIFO, FWF, LFU, LRU, Marker, RandomEvict
from caching.algorithms.lookahead import LRULookahead
from caching.algorithms.offline import Belady, opt_faults
from caching.algorithms.predictive import BlindOracle, HybridMarker, PredictiveMarker

REGISTRY: dict[str, type[CachePolicy]] = {
    "OPT": Belady,
    "LRU": LRU,
    "FIFO": FIFO,
    "LFU": LFU,
    "Random": RandomEvict,
    "FWF": FWF,
    "Marker": Marker,
    "LRU-LA": LRULookahead,
    "BlindOracle": BlindOracle,
    "PredictiveMarker": PredictiveMarker,
    "Hybrid": HybridMarker,
}

ALL_POLICIES: dict = {**REGISTRY}


def make_policy(name: str, **kwargs) -> CachePolicy:
    """Instantiate a policy by its registry name, e.g. ``make_policy("LRU")``."""
    if name not in ALL_POLICIES:
        raise KeyError(f"unknown policy {name!r}; known: {sorted(ALL_POLICIES)}")
    return ALL_POLICIES[name](**kwargs)


__all__ = [
    "CachePolicy",
    "RequestContext",
    "Belady",
    "opt_faults",
    "LRU",
    "FIFO",
    "LFU",
    "RandomEvict",
    "FWF",
    "Marker",
    "LRULookahead",
    "BlindOracle",
    "PredictiveMarker",
    "HybridMarker",
    "REGISTRY",
    "ALL_POLICIES",
    "make_policy",
]
