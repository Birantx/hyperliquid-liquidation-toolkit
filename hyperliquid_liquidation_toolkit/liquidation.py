"""Liquidation-price mathematics for Hyperliquid perpetual contracts.

This module implements the liquidation-price formula used by the Hyperliquid
clearinghouse, for both **isolated** and **cross** margin. All functions are
pure (no I/O, no network) and operate on plain floats, so the same code can be
used for live risk display, what-if analysis, and offline backtesting.

Formula and conventions
------------------------
Hyperliquid's published liquidation price for a position is:

    liq_price = entry_price - side * (margin_available / (size * (1 - l * side)))

where

    side  = +1 for a long, -1 for a short
    size  = position size in the base asset (always positive here)
    l     = 1 / maintenance_leverage
            (the maintenance margin fraction, expressed as a leverage reciprocal)
    margin_available
          = the margin that can be drawn down before liquidation, i.e.
            (account equity attributable to the position) minus the
            maintenance margin requirement at the moment of evaluation.

``maintenance_leverage`` is the *maintenance* leverage tier, not the user's
chosen (initial) leverage. On Hyperliquid the maintenance margin is half of the
initial margin at the maximum leverage of the asset, so the maintenance leverage
is twice the asset's max leverage. For example an asset whose max leverage is
50x has a maintenance margin fraction of 1 / (2 * 50) = 1%, i.e. a maintenance
leverage of 100x. See :func:`maintenance_leverage_from_max_leverage`.

Assumptions
-----------
* ``size`` is the absolute base-asset quantity; direction is carried by ``side``.
* Funding and unrealised PnL are assumed to already be reflected in the
  ``margin_available`` figure the caller passes in. This module does not fetch
  or estimate them.
* Fees and the (small) liquidation penalty are out of scope; the returned price
  is the theoretical mark price at which maintenance margin is exhausted.
* The result is clamped at 0.0 — a long can be liquidated to zero but not below.

These formulas are reproduced from Hyperliquid's public documentation
conventions. Treat the output as an estimate for risk tooling, not as a
guaranteed match to the exchange's internal accounting to the last tick.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = [
    "Side",
    "LONG",
    "SHORT",
    "Position",
    "maintenance_leverage_from_max_leverage",
    "maintenance_margin_fraction",
    "liquidation_price",
    "isolated_liquidation_price",
    "cross_liquidation_price",
]

Side = Literal[1, -1]

LONG: Side = 1
SHORT: Side = -1


def maintenance_leverage_from_max_leverage(max_leverage: float) -> float:
    """Return the maintenance leverage for an asset given its max leverage.

    On Hyperliquid the maintenance margin is half the initial margin at the
    asset's maximum leverage, which makes the maintenance leverage twice the
    max leverage::

        maintenance_leverage = 2 * max_leverage

    Args:
        max_leverage: The asset's maximum allowed leverage (e.g. 50 for BTC).

    Returns:
        The maintenance leverage to feed into the liquidation formula.

    Raises:
        ValueError: If ``max_leverage`` is not positive.
    """
    if max_leverage <= 0:
        raise ValueError("max_leverage must be positive")
    return 2.0 * max_leverage


def maintenance_margin_fraction(maintenance_leverage: float) -> float:
    """Return the maintenance margin fraction ``l = 1 / maintenance_leverage``.

    Args:
        maintenance_leverage: The maintenance leverage tier (e.g. 100 for an
            asset with 50x max leverage).

    Returns:
        The maintenance margin fraction, a value in (0, 1].

    Raises:
        ValueError: If ``maintenance_leverage`` is not positive.
    """
    if maintenance_leverage <= 0:
        raise ValueError("maintenance_leverage must be positive")
    return 1.0 / maintenance_leverage


def liquidation_price(
    entry_price: float,
    side: Side,
    margin_available: float,
    size: float,
    maintenance_leverage: float,
) -> float:
    """Compute the liquidation price for a single Hyperliquid position.

    Implements::

        liq_price = entry_price - side * (margin_available / (size * (1 - l * side)))

    with ``l = 1 / maintenance_leverage``. This is the general form that works
    for both isolated and cross margin; the difference between the two lives
    entirely in how ``margin_available`` is computed (see
    :func:`isolated_liquidation_price` and :func:`cross_liquidation_price`).

    Args:
        entry_price: Average entry/mark price of the position. Must be > 0.
        side: ``LONG`` (+1) or ``SHORT`` (-1).
        margin_available: Margin (USD) that can be lost before liquidation —
            the equity backing the position minus its maintenance requirement.
        size: Absolute position size in the base asset. Must be > 0.
        maintenance_leverage: Maintenance leverage tier (``2 * max_leverage``).

    Returns:
        The liquidation price, clamped at 0.0. A long returns a price below
        ``entry_price``; a short returns a price above it.

    Raises:
        ValueError: If inputs are out of range or produce a degenerate
            (zero) denominator.
    """
    if entry_price <= 0:
        raise ValueError("entry_price must be positive")
    if size <= 0:
        raise ValueError("size must be positive")
    if side not in (LONG, SHORT):
        raise ValueError("side must be +1 (long) or -1 (short)")
    if maintenance_leverage <= 0:
        raise ValueError("maintenance_leverage must be positive")

    l = 1.0 / maintenance_leverage
    denominator = size * (1.0 - l * side)
    if denominator == 0:
        raise ValueError(
            "degenerate configuration: size * (1 - l * side) == 0"
        )

    liq = entry_price - side * (margin_available / denominator)
    return max(0.0, liq)


def isolated_liquidation_price(
    entry_price: float,
    side: Side,
    size: float,
    isolated_margin: float,
    maintenance_leverage: float,
) -> float:
    """Liquidation price for an **isolated**-margin position.

    For isolated margin the only equity backing the position is the margin
    allocated to it. ``margin_available`` is that allocated margin reduced by
    the maintenance requirement::

        maintenance_required = size * entry_price * (1 / maintenance_leverage)
        margin_available     = isolated_margin - maintenance_required

    Args:
        entry_price: Average entry price. Must be > 0.
        side: ``LONG`` (+1) or ``SHORT`` (-1).
        size: Absolute position size in the base asset. Must be > 0.
        isolated_margin: USD margin allocated to this isolated position.
        maintenance_leverage: Maintenance leverage tier (``2 * max_leverage``).

    Returns:
        The liquidation price, clamped at 0.0.

    Raises:
        ValueError: If inputs are out of range.
    """
    maintenance_required = size * entry_price * maintenance_margin_fraction(
        maintenance_leverage
    )
    margin_available = isolated_margin - maintenance_required
    return liquidation_price(
        entry_price=entry_price,
        side=side,
        margin_available=margin_available,
        size=size,
        maintenance_leverage=maintenance_leverage,
    )


def cross_liquidation_price(
    entry_price: float,
    side: Side,
    size: float,
    account_value: float,
    maintenance_margin_required: float,
    maintenance_leverage: float,
) -> float:
    """Liquidation price for a **cross**-margin position.

    For cross margin the whole account equity backs the position, and the
    relevant requirement is the account's *total* maintenance margin (which may
    include other open positions)::

        margin_available = account_value - maintenance_margin_required

    The caller is responsible for supplying ``maintenance_margin_required`` for
    the account (or position) as the exchange computes it. ``account_value`` is
    the cross-margin account equity including unrealised PnL.

    Args:
        entry_price: Average entry price of this position. Must be > 0.
        side: ``LONG`` (+1) or ``SHORT`` (-1).
        size: Absolute position size in the base asset. Must be > 0.
        account_value: Total cross-margin account equity (USD).
        maintenance_margin_required: Total maintenance margin requirement for
            the cross account (USD).
        maintenance_leverage: Maintenance leverage tier for *this* asset
            (``2 * max_leverage``).

    Returns:
        The liquidation price, clamped at 0.0.

    Raises:
        ValueError: If inputs are out of range.
    """
    margin_available = account_value - maintenance_margin_required
    return liquidation_price(
        entry_price=entry_price,
        side=side,
        margin_available=margin_available,
        size=size,
        maintenance_leverage=maintenance_leverage,
    )


@dataclass(frozen=True)
class Position:
    """An immutable description of a single open perpetual position.

    Bundles the inputs needed to estimate a liquidation price so callers can
    pass positions around (e.g. into :mod:`hyperliquid_liquidation_toolkit.clusters`).

    Attributes:
        entry_price: Average entry price (> 0).
        side: ``LONG`` (+1) or ``SHORT`` (-1).
        size: Absolute position size in the base asset (> 0).
        margin_available: Margin that can be lost before liquidation (USD).
        maintenance_leverage: Maintenance leverage tier (``2 * max_leverage``).
    """

    entry_price: float
    side: Side
    size: float
    margin_available: float
    maintenance_leverage: float

    @property
    def notional(self) -> float:
        """Notional value of the position at entry (``size * entry_price``)."""
        return self.size * self.entry_price

    def liquidation_price(self) -> float:
        """Estimated liquidation price for this position."""
        return liquidation_price(
            entry_price=self.entry_price,
            side=self.side,
            margin_available=self.margin_available,
            size=self.size,
            maintenance_leverage=self.maintenance_leverage,
        )
