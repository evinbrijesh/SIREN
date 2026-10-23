"""Tests for ml/screen_inventory.py — the v2.0 watchlist artifact.

The full screen needs the ICIMOD shapefile + RGI + (optionally) network;
the tests cover the committed artifact's structure, the Imja consistency
requirement (spec §5.2 "Done when"), and the GeoJSON mirror.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from siren.ml.screen_inventory import (
    CODE_VERSION,
    WATCHLIST_GEOJSON,
    WATCHLIST_JSON,
    _declared_threshold,
)

REQUIRED_FIELDS = (
    "lake_id",
    "p_static",
    "p_dynamic",
    "p_posterior",
    "evidence_bonus",
    "breach_likelihood",
    "degraded",
    "missing_inputs",
    "scope",
    "reasons",
    "method",
    "lat",
    "lon",
    "p_static_raw",
    "p_static_percentile",
    "watchlist",
)


@pytest.fixture(scope="module")
def artifact() -> dict:
    if not WATCHLIST_JSON.exists():
        pytest.skip("breach watchlist artifact not generated yet")
    return json.loads(WATCHLIST_JSON.read_text())


def test_artifact_structure(artifact: dict) -> None:
    assert artifact["code_version"] == CODE_VERSION
    assert artifact["n_inventory_lakes"] == 31698
    assert artifact["n_scored_static"] == 31698
    assert artifact["as_of"] >= "2026-10-01"
    assert 0.0 < artifact["base_rate"] < 1.0
    assert len(artifact["records"]) >= 1
    for rec in artifact["records"]:
        for field in REQUIRED_FIELDS:
            assert field in rec, f"missing {field}"


def test_records_ranked_by_composed_score(artifact: dict) -> None:
    """Ranked by breach_likelihood desc; isotonic-saturated ties broken
    by raw score (deterministic ranking, Hard Rule 6)."""
    recs = artifact["records"]
    keys = [
        (-(r["breach_likelihood"] or -1.0), -(r["p_static_raw"] or -1.0))
        for r in recs
    ]
    assert keys == sorted(keys)


def test_imja_consistency(artifact: dict) -> None:
    """Imja appears with its known external-validation raw score.

    `score_known_lakes.py` measured Imja raw 0.963 / 99.8th percentile
    out-of-sample — the screen must reproduce it (spec §5.2 Done-when).
    """
    imja = [
        r for r in artifact["records"]
        if abs(r["lat"] - 27.919) < 0.03 and abs(r["lon"] - 86.925) < 0.03
    ]
    assert len(imja) == 1, "Imja must appear exactly once in the watchlist"
    assert imja[0]["p_static_raw"] == pytest.approx(0.963, abs=0.01)
    assert imja[0]["p_static_percentile"] >= 99.0


def test_degraded_records_never_fabricate(artifact: dict) -> None:
    for rec in artifact["records"]:
        if rec["degraded"]:
            assert rec["breach_likelihood"] is None
            assert len(rec["missing_inputs"]) > 0
        else:
            assert 0.0 <= rec["breach_likelihood"] <= 1.0


def test_geojson_mirrors_records(artifact: dict) -> None:
    if not WATCHLIST_GEOJSON.exists():
        pytest.skip("watchlist geojson not generated yet")
    gj = json.loads(WATCHLIST_GEOJSON.read_text())
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == len(artifact["records"])
    for feat, rec in zip(gj["features"], artifact["records"]):
        assert feat["geometry"]["type"] == "Point"
        lon, lat = feat["geometry"]["coordinates"]
        assert lat == rec["lat"] and lon == rec["lon"]
        assert feat["properties"]["lake_id"] == rec["lake_id"]


def test_declared_threshold_reads_hindcast() -> None:
    """The threshold comes from the hindcast report when it exists."""
    from siren.ml.screen_inventory import HINDCAST_REPORT

    if not HINDCAST_REPORT.exists():
        assert _declared_threshold() is None
        return
    rep = json.loads(HINDCAST_REPORT.read_text())
    expected = rep["declared_operating_point"]["threshold"]
    assert _declared_threshold() == expected
