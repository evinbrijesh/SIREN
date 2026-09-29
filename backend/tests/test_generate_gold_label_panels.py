"""Tests for the gold-label panel generator.

These tests only exercise the bookkeeping and scene-selection helpers.
Heavy ROI/panel rendering is tested by running the CLI on a real date.
"""

from __future__ import annotations

import pytest


def test_missing_gold_dates_includes_eval_pairs_without_gold() -> None:
    from siren.ml.generate_gold_label_panels import _missing_gold_dates

    missing = _missing_gold_dates()
    # The existing gold pair should not appear.
    for d in ("20260819", "20260912"):
        assert d not in missing
    # 20260726 and 20250817 received gold labels on 2026-09-24.
    assert "20260726" not in missing
    assert "20250817" not in missing
    # unfrozen_desc2's t1 is still auto-only; a date shared by several
    # pairs is claimed by the first-registered one.
    assert missing.get("20260807") == "unfrozen_desc2"
    # The 2025 early/mid-monsoon chain is fully gold since 2026-09-28
    # (07-30 RVL serves both 07-24 and 08-05).
    for d in ("20250525", "20250606", "20250618", "20250630", "20250712",
              "20250724", "20250805"):
        assert d not in missing
    # The first still-missing 2024 date is desc2's t1 (06-23; all S2
    # in the ±7d window >90% tile cloud).
    assert missing.get("20240623") == "monsoon_2024_desc2"
    # And the labelled 2024 dates are covered.
    for d in ("20240530", "20240611", "20240717", "20240729", "20240903",
              "20240915", "20240927"):
        assert d not in missing


def test_scene_candidates_for_known_dates() -> None:
    from siren.ml.generate_gold_label_panels import _scene_candidates_for_sar_date

    # 20251121 has a curated clear scene from 20251122.
    scenes = _scene_candidates_for_sar_date("20251121")
    assert scenes
    assert "20251122" in scenes[0].name

    # 20260916 now has a downloaded +2d scene (20260918, ~35% cloud).
    scenes = _scene_candidates_for_sar_date("20260916")
    assert scenes
    assert "20260918" in scenes[0].name


@pytest.mark.skip(reason="requires full S2 ROI extraction + Pillow")
def test_generate_panel_produces_files() -> None:
    """Integration smoke test: run manually with a real S2 scene."""
    pass


def test_generate_all_returns_expected_shape() -> None:
    from siren.ml.generate_gold_label_panels import generate_all

    # Restrict to a single missing date whose scene is known to exist.
    report = generate_all(pair_names=["unfrozen_desc2"], out_dir="/tmp/siren_test_panels")
    assert report["status"] in ("generated", "failed")
    assert "generated" in report
    assert "failed" in report
