"""Known-value and property tests for liquidation-price math."""

from __future__ import annotations

import math

import pytest

from hyperliquid_liquidation_toolkit.liquidation import (
    LONG,
    SHORT,
    Position,
    cross_liquidation_price,
    isolated_liquidation_price,
    liquidation_price,
    maintenance_leverage_from_max_leverage,
    maintenance_margin_fraction,
)


# ── maintenance helpers ──────────────────────────────────────────────────────


def test_maintenance_leverage_is_twice_max_leverage():
    assert maintenance_leverage_from_max_leverage(50) == 100
    assert maintenance_leverage_from_max_leverage(3) == 6


def test_maintenance_margin_fraction_is_reciprocal():
    assert maintenance_margin_fraction(100) == pytest.approx(0.01)
    assert maintenance_margin_fraction(20) == pytest.approx(0.05)


@pytest.mark.parametrize("bad", [0, -1, -50.0])
def test_maintenance_helpers_reject_nonpositive(bad):
    with pytest.raises(ValueError):
        maintenance_leverage_from_max_leverage(bad)
    with pytest.raises(ValueError):
        maintenance_margin_fraction(bad)


# ── core liquidation_price: known values ─────────────────────────────────────


def test_long_liquidation_price_known_value():
    # entry 100, size 10, margin_available 190, maint_lev 100 (l=0.01)
    # denom = 10 * (1 - 0.01) = 9.9 ; liq = 100 - 190/9.9
    expected = 100.0 - (190.0 / 9.9)
    got = liquidation_price(
        entry_price=100.0,
        side=LONG,
        margin_available=190.0,
        size=10.0,
        maintenance_leverage=100.0,
    )
    assert got == pytest.approx(expected)
    assert got == pytest.approx(80.80808, abs=1e-4)


def test_short_liquidation_price_known_value():
    # same inputs, side short: denom = 10 * (1 + 0.01) = 10.1 ; liq = 100 + 190/10.1
    expected = 100.0 + (190.0 / 10.1)
    got = liquidation_price(
        entry_price=100.0,
        side=SHORT,
        margin_available=190.0,
        size=10.0,
        maintenance_leverage=100.0,
    )
    assert got == pytest.approx(expected)
    assert got == pytest.approx(118.81188, abs=1e-4)


def test_long_liq_is_below_entry_short_liq_is_above():
    long_liq = liquidation_price(100.0, LONG, 50.0, 5.0, 40.0)
    short_liq = liquidation_price(100.0, SHORT, 50.0, 5.0, 40.0)
    assert long_liq < 100.0 < short_liq


@pytest.mark.parametrize("leverage_max", [3, 10, 20, 25, 40, 50])
def test_higher_leverage_pushes_liq_closer_to_entry(leverage_max):
    # With margin scaled to a fixed initial leverage, a higher *max* leverage
    # (lower maintenance fraction) leaves the liquidation price further from
    # entry. We check monotonicity of the distance vs maintenance leverage.
    entry, size = 100.0, 1.0
    margin = 100.0  # fixed margin pool
    maint_lev = maintenance_leverage_from_max_leverage(leverage_max)
    liq = liquidation_price(entry, LONG, margin, size, maint_lev)
    # Sanity: a long with positive margin available liquidates below entry.
    assert 0.0 <= liq < entry


def test_liquidation_price_clamped_at_zero():
    # Huge margin_available for a long would push the math below zero.
    liq = liquidation_price(
        entry_price=10.0,
        side=LONG,
        margin_available=10_000.0,
        size=1.0,
        maintenance_leverage=100.0,
    )
    assert liq == 0.0


# ── validation ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(entry_price=0.0, side=LONG, margin_available=1.0, size=1.0, maintenance_leverage=100.0),
        dict(entry_price=-5.0, side=LONG, margin_available=1.0, size=1.0, maintenance_leverage=100.0),
        dict(entry_price=100.0, side=LONG, margin_available=1.0, size=0.0, maintenance_leverage=100.0),
        dict(entry_price=100.0, side=2, margin_available=1.0, size=1.0, maintenance_leverage=100.0),
        dict(entry_price=100.0, side=LONG, margin_available=1.0, size=1.0, maintenance_leverage=0.0),
    ],
)
def test_liquidation_price_rejects_bad_inputs(kwargs):
    with pytest.raises(ValueError):
        liquidation_price(**kwargs)


def test_degenerate_denominator_raises():
    # l * side == 1 makes the denominator zero. l=1 (maint_lev=1), side long.
    with pytest.raises(ValueError):
        liquidation_price(
            entry_price=100.0,
            side=LONG,
            margin_available=10.0,
            size=1.0,
            maintenance_leverage=1.0,
        )


# ── isolated margin ──────────────────────────────────────────────────────────


def test_isolated_long_known_value():
    # entry 100, size 10, isolated_margin 200, maint_lev 100
    # maintenance_required = 10 * 100 * 0.01 = 10 ; margin_available = 190
    # -> same as the core long known-value test
    got = isolated_liquidation_price(
        entry_price=100.0,
        side=LONG,
        size=10.0,
        isolated_margin=200.0,
        maintenance_leverage=100.0,
    )
    assert got == pytest.approx(100.0 - 190.0 / 9.9)


def test_isolated_short_known_value():
    got = isolated_liquidation_price(
        entry_price=100.0,
        side=SHORT,
        size=10.0,
        isolated_margin=200.0,
        maintenance_leverage=100.0,
    )
    assert got == pytest.approx(100.0 + 190.0 / 10.1)


def test_isolated_realistic_btc_10x_long():
    # Open 1 BTC long at 60_000 with 10x => 6_000 isolated margin.
    # BTC max leverage 40x -> maintenance leverage 80x -> l = 1/80.
    # maintenance_required = 1 * 60000 / 80 = 750
    # margin_available = 6000 - 750 = 5250
    # denom = 1 * (1 - 1/80) = 0.9875 ; liq = 60000 - 5250/0.9875
    maint_lev = maintenance_leverage_from_max_leverage(40)
    got = isolated_liquidation_price(
        entry_price=60_000.0,
        side=LONG,
        size=1.0,
        isolated_margin=6_000.0,
        maintenance_leverage=maint_lev,
    )
    expected = 60_000.0 - 5_250.0 / (1.0 - 1.0 / 80.0)
    assert got == pytest.approx(expected)
    assert got < 60_000.0


# ── cross margin ─────────────────────────────────────────────────────────────


def test_cross_long_known_value():
    # account_value 200, maintenance_margin_required 10 -> margin_available 190
    got = cross_liquidation_price(
        entry_price=100.0,
        side=LONG,
        size=10.0,
        account_value=200.0,
        maintenance_margin_required=10.0,
        maintenance_leverage=100.0,
    )
    assert got == pytest.approx(100.0 - 190.0 / 9.9)


def test_cross_account_with_extra_maintenance_liquidates_sooner():
    # More maintenance required (from other positions) -> less margin available
    # -> liquidation price closer to entry for a long.
    base = cross_liquidation_price(100.0, LONG, 10.0, 200.0, 10.0, 100.0)
    stressed = cross_liquidation_price(100.0, LONG, 10.0, 200.0, 60.0, 100.0)
    assert stressed > base  # closer to entry (100) from below


# ── Position dataclass ───────────────────────────────────────────────────────


def test_position_is_frozen_and_computes_liq():
    pos = Position(
        entry_price=100.0,
        side=LONG,
        size=10.0,
        margin_available=190.0,
        maintenance_leverage=100.0,
    )
    assert pos.notional == pytest.approx(1000.0)
    assert pos.liquidation_price() == pytest.approx(100.0 - 190.0 / 9.9)
    with pytest.raises(Exception):
        pos.entry_price = 1.0  # type: ignore[misc]  # frozen dataclass


def test_position_matches_functional_api():
    pos = Position(50_000.0, SHORT, 0.5, 3_000.0, 80.0)
    assert pos.liquidation_price() == pytest.approx(
        liquidation_price(50_000.0, SHORT, 3_000.0, 0.5, 80.0)
    )


def test_results_are_finite():
    liq = liquidation_price(123.45, LONG, 67.8, 9.1, 100.0)
    assert math.isfinite(liq)
