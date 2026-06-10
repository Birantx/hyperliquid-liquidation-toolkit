"""Tests for liquidation-cluster (V-Risk) detection."""

from __future__ import annotations

import pytest

from hyperliquid_liquidation_toolkit.clusters import (
    Cluster,
    LiquidationLevel,
    detect_clusters,
    notional_at_risk_within,
)


# ── LiquidationLevel validation ──────────────────────────────────────────────


def test_level_rejects_nonpositive_price():
    with pytest.raises(ValueError):
        LiquidationLevel(price=0.0, notional=100.0)


def test_level_rejects_negative_notional():
    with pytest.raises(ValueError):
        LiquidationLevel(price=100.0, notional=-1.0)


# ── notional_at_risk_within ──────────────────────────────────────────────────


def test_notional_within_band_sums_in_range_only():
    levels = [
        (99.6, 100.0),   # within 0.5% of 100
        (100.4, 200.0),  # within 0.5%
        (101.0, 999.0),  # 1.0% away -> excluded
        (98.0, 999.0),   # 2.0% away -> excluded
    ]
    got = notional_at_risk_within(100.0, levels, band_pct=0.005)
    assert got == pytest.approx(300.0)


def test_notional_within_band_inclusive_at_edges():
    # Exactly +/-0.5% should be included.
    levels = [(100.5, 50.0), (99.5, 50.0)]
    got = notional_at_risk_within(100.0, levels, band_pct=0.005)
    assert got == pytest.approx(100.0)


def test_notional_within_empty_is_zero():
    assert notional_at_risk_within(100.0, [], band_pct=0.005) == 0.0


def test_notional_within_accepts_level_objects():
    levels = [LiquidationLevel(100.0, 500.0)]
    assert notional_at_risk_within(100.0, levels, band_pct=0.01) == 500.0


def test_notional_within_rejects_bad_reference():
    with pytest.raises(ValueError):
        notional_at_risk_within(0.0, [(100.0, 1.0)])


def test_notional_within_rejects_negative_band():
    with pytest.raises(ValueError):
        notional_at_risk_within(100.0, [(100.0, 1.0)], band_pct=-0.01)


# ── detect_clusters: edge cases ──────────────────────────────────────────────


def test_detect_clusters_empty():
    assert detect_clusters([]) == []


def test_detect_clusters_single_level():
    clusters = detect_clusters([(100.0, 500.0)])
    assert len(clusters) == 1
    c = clusters[0]
    assert c.total_notional == pytest.approx(500.0)
    assert c.vwap_price == pytest.approx(100.0)
    assert c.low == 100.0 and c.high == 100.0
    assert len(c.levels) == 1


def test_adjacent_levels_merge_into_one_cluster():
    # All within 0.5% of each other -> one cluster.
    levels = [(100.0, 100.0), (100.2, 100.0), (100.4, 200.0)]
    clusters = detect_clusters(levels, band_pct=0.005)
    assert len(clusters) == 1
    c = clusters[0]
    assert c.total_notional == pytest.approx(400.0)
    # notional-weighted price
    expected_vwap = (100.0 * 100 + 100.2 * 100 + 100.4 * 200) / 400
    assert c.vwap_price == pytest.approx(expected_vwap)
    assert c.low == 100.0 and c.high == 100.4


def test_distant_levels_split_into_separate_clusters():
    # 100 and 110 are 10% apart -> two clusters.
    levels = [(100.0, 300.0), (110.0, 900.0)]
    clusters = detect_clusters(levels, band_pct=0.005)
    assert len(clusters) == 2
    # Ranked by notional descending: the 110 cluster (900) comes first.
    assert clusters[0].vwap_price == pytest.approx(110.0)
    assert clusters[0].total_notional == pytest.approx(900.0)
    assert clusters[1].vwap_price == pytest.approx(100.0)


def test_clusters_ranked_by_total_notional_descending():
    levels = [
        (100.0, 100.0),
        (200.0, 500.0),
        (300.0, 250.0),
    ]
    clusters = detect_clusters(levels, band_pct=0.005)
    notionals = [c.total_notional for c in clusters]
    assert notionals == sorted(notionals, reverse=True)
    assert notionals == pytest.approx([500.0, 250.0, 100.0])


def test_min_notional_filters_small_clusters():
    levels = [(100.0, 50.0), (200.0, 1000.0)]
    clusters = detect_clusters(levels, band_pct=0.005, min_notional=100.0)
    assert len(clusters) == 1
    assert clusters[0].total_notional == pytest.approx(1000.0)


def test_input_order_does_not_matter():
    a = detect_clusters([(100.0, 100.0), (100.2, 100.0)], band_pct=0.005)
    b = detect_clusters([(100.2, 100.0), (100.0, 100.0)], band_pct=0.005)
    assert len(a) == len(b) == 1
    assert a[0].total_notional == b[0].total_notional
    assert a[0].vwap_price == pytest.approx(b[0].vwap_price)


def test_zero_notional_levels_use_midpoint_price():
    # Two zero-notional levels within band -> one cluster, midpoint price.
    clusters = detect_clusters([(100.0, 0.0), (100.3, 0.0)], band_pct=0.005)
    assert len(clusters) == 1
    assert clusters[0].total_notional == 0.0
    assert clusters[0].vwap_price == pytest.approx((100.0 + 100.3) / 2.0)


def test_detect_clusters_rejects_bad_params():
    with pytest.raises(ValueError):
        detect_clusters([(100.0, 1.0)], band_pct=-0.01)
    with pytest.raises(ValueError):
        detect_clusters([(100.0, 1.0)], min_notional=-1.0)


def test_cluster_dataclass_is_frozen():
    c = detect_clusters([(100.0, 100.0)])[0]
    assert isinstance(c, Cluster)
    with pytest.raises(Exception):
        c.total_notional = 0.0  # type: ignore[misc]


def test_realistic_btc_cluster_sweep():
    # Estimated liq levels around a 60k mark with a heavy band near 58.8k.
    levels = [
        (61_000.0, 1_000_000.0),
        (58_800.0, 4_000_000.0),
        (58_750.0, 3_000_000.0),
        (58_700.0, 2_500_000.0),
        (55_000.0, 500_000.0),
    ]
    clusters = detect_clusters(levels, band_pct=0.005, min_notional=1_000_000.0)
    # The three 58.7-58.8k levels merge into the dominant cluster.
    top = clusters[0]
    assert top.total_notional == pytest.approx(9_500_000.0)
    assert 58_700.0 <= top.vwap_price <= 58_800.0
    # 55k cluster dropped by min_notional; 61k survives as a smaller cluster.
    assert all(c.total_notional >= 1_000_000.0 for c in clusters)
