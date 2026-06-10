"""Liquidation-cluster detection ("V-Risk") for Hyperliquid perpetuals.

Given a set of estimated liquidation levels — each with a price and a notional
USD value at risk — this module finds *clusters*: price bands that concentrate
a large amount of forced-liquidation flow. When price reaches such a band, the
liquidations there fire roughly together and can accelerate the move. The
aggregate notional in a band is the "V-Risk" of that level.

Two complementary views are provided:

* :func:`notional_at_risk_within` — point query: how much notional sits within
  a tolerance band around a single reference price.
* :func:`detect_clusters` — sweep: group all levels into non-overlapping
  clusters and rank them by aggregate notional.

All functions are pure and depend only on the standard library.

Origin
------
This generalises the V-Risk aggregation used in a liquidation-cascade
backtest, where the notional-weighted average liquidation price and summed
notional of clustered liquidations within a tight band around the mark were
used to gauge cascade risk. Here the same idea is exposed as reusable,
strategy-agnostic market-structure math.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "LiquidationLevel",
    "Cluster",
    "notional_at_risk_within",
    "detect_clusters",
]


@dataclass(frozen=True)
class LiquidationLevel:
    """A single estimated liquidation level.

    Attributes:
        price: The price at which this notional would be liquidated (> 0).
        notional: USD notional at risk at this price (>= 0).
    """

    price: float
    notional: float

    def __post_init__(self) -> None:
        if self.price <= 0:
            raise ValueError("price must be positive")
        if self.notional < 0:
            raise ValueError("notional must be non-negative")


@dataclass(frozen=True)
class Cluster:
    """An aggregated band of liquidation levels.

    Attributes:
        levels: The individual levels belonging to this cluster.
        total_notional: Sum of the notional of all levels in the cluster.
        vwap_price: Notional-weighted average price of the cluster — the
            effective center of gravity of the at-risk flow.
        low: Lowest level price in the cluster.
        high: Highest level price in the cluster.
    """

    levels: tuple[LiquidationLevel, ...]
    total_notional: float
    vwap_price: float
    low: float
    high: float


def _coerce_levels(
    levels: Iterable[LiquidationLevel | tuple[float, float]],
) -> list[LiquidationLevel]:
    """Accept either ``LiquidationLevel`` objects or ``(price, notional)`` tuples."""
    out: list[LiquidationLevel] = []
    for item in levels:
        if isinstance(item, LiquidationLevel):
            out.append(item)
        else:
            price, notional = item
            out.append(LiquidationLevel(price=float(price), notional=float(notional)))
    return out


def notional_at_risk_within(
    reference_price: float,
    levels: Iterable[LiquidationLevel | tuple[float, float]],
    band_pct: float = 0.005,
) -> float:
    """Sum the notional whose liquidation price lies within a band of a price.

    This answers the V-Risk point question directly: "how much liquidation
    notional sits within ``band_pct`` of ``reference_price``?" For example,
    ``band_pct=0.005`` counts every level within +/- 0.5% of the reference.

    Args:
        reference_price: The price level to test around (e.g. current mark).
            Must be > 0.
        levels: Liquidation levels, as :class:`LiquidationLevel` objects or
            ``(price, notional)`` tuples.
        band_pct: Half-width of the band as a fraction of ``reference_price``
            (0.005 == 0.5%). Must be >= 0.

    Returns:
        Total notional whose price is within ``[reference_price * (1 - band_pct),
        reference_price * (1 + band_pct)]``.

    Raises:
        ValueError: If ``reference_price`` <= 0 or ``band_pct`` < 0.
    """
    if reference_price <= 0:
        raise ValueError("reference_price must be positive")
    if band_pct < 0:
        raise ValueError("band_pct must be non-negative")

    # Distance form rather than lo/hi bounds: reference * (1 +/- band) rounds
    # away from exact edge values (e.g. 100 * 1.005 -> 100.49999999999999),
    # which would exclude a level sitting exactly on the band edge.
    max_distance = band_pct * reference_price
    return sum(
        lvl.notional
        for lvl in _coerce_levels(levels)
        if abs(lvl.price - reference_price) <= max_distance
    )


def detect_clusters(
    levels: Iterable[LiquidationLevel | tuple[float, float]],
    band_pct: float = 0.005,
    min_notional: float = 0.0,
) -> list[Cluster]:
    """Group liquidation levels into non-overlapping clusters, ranked by size.

    The sweep sorts levels by price and starts a new cluster whenever the next
    level is more than ``band_pct`` (relative to the cluster's current VWAP)
    away from the running cluster. Each emitted cluster reports its summed
    notional and notional-weighted price.

    This is greedy single-pass clustering, not k-means: it is deterministic,
    O(n log n), and matches how a cascade band is read off an order-flow tape
    (adjacent levels merge, gaps split). Levels with zero notional still define
    a price but contribute nothing to the weighted average.

    Args:
        levels: Liquidation levels, as :class:`LiquidationLevel` objects or
            ``(price, notional)`` tuples.
        band_pct: Maximum relative gap (fraction of running VWAP) for a level
            to join the current cluster. Must be >= 0.
        min_notional: Drop clusters whose total notional is below this value.
            Defaults to 0.0 (keep everything).

    Returns:
        Clusters sorted by ``total_notional`` descending. Empty input yields
        an empty list.

    Raises:
        ValueError: If ``band_pct`` < 0 or ``min_notional`` < 0.
    """
    if band_pct < 0:
        raise ValueError("band_pct must be non-negative")
    if min_notional < 0:
        raise ValueError("min_notional must be non-negative")

    parsed = sorted(_coerce_levels(levels), key=lambda lvl: lvl.price)
    if not parsed:
        return []

    clusters: list[Cluster] = []
    current: list[LiquidationLevel] = [parsed[0]]

    for lvl in parsed[1:]:
        vwap = _vwap(current)
        # Compare against the cluster's center of gravity. Fall back to the
        # cluster's last price when total notional is zero (no weight yet).
        center = vwap if vwap > 0 else current[-1].price
        if abs(lvl.price - center) <= center * band_pct:
            current.append(lvl)
        else:
            clusters.append(_build_cluster(current))
            current = [lvl]

    clusters.append(_build_cluster(current))

    filtered = [c for c in clusters if c.total_notional >= min_notional]
    filtered.sort(key=lambda c: c.total_notional, reverse=True)
    return filtered


def _vwap(levels: Sequence[LiquidationLevel]) -> float:
    """Notional-weighted average price; 0.0 if total notional is zero."""
    total = sum(lvl.notional for lvl in levels)
    if total <= 0:
        return 0.0
    return sum(lvl.price * lvl.notional for lvl in levels) / total


def _build_cluster(levels: Sequence[LiquidationLevel]) -> Cluster:
    """Construct a :class:`Cluster` from a non-empty sequence of levels."""
    total = sum(lvl.notional for lvl in levels)
    vwap = _vwap(levels)
    prices = [lvl.price for lvl in levels]
    # If every level had zero notional, use the plain midpoint as the price.
    center = vwap if vwap > 0 else (min(prices) + max(prices)) / 2.0
    return Cluster(
        levels=tuple(levels),
        total_notional=total,
        vwap_price=center,
        low=min(prices),
        high=max(prices),
    )
