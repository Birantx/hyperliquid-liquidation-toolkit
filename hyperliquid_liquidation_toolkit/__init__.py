"""hyperliquid-liquidation-toolkit.

A small, dependency-free toolkit for Hyperliquid perpetual market structure:

* liquidation-price math (cross + isolated margin) — :mod:`.liquidation`
* liquidation-cluster / V-Risk detection — :mod:`.clusters`

This is a math toolkit, not a trading system. It contains no signals, no
order logic, and makes no network calls.
"""

from __future__ import annotations

from .clusters import (
    Cluster,
    LiquidationLevel,
    detect_clusters,
    notional_at_risk_within,
)
from .liquidation import (
    LONG,
    SHORT,
    Position,
    Side,
    cross_liquidation_price,
    isolated_liquidation_price,
    liquidation_price,
    maintenance_leverage_from_max_leverage,
    maintenance_margin_fraction,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # liquidation
    "Side",
    "LONG",
    "SHORT",
    "Position",
    "liquidation_price",
    "isolated_liquidation_price",
    "cross_liquidation_price",
    "maintenance_leverage_from_max_leverage",
    "maintenance_margin_fraction",
    # clusters
    "LiquidationLevel",
    "Cluster",
    "notional_at_risk_within",
    "detect_clusters",
]
