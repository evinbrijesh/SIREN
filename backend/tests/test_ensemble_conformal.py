"""Tests for ml/ensemble_conformal_scenes.py — deep-ensemble LOSO conformal.

The heavy scene loop needs real checkpoints + rasters; the tests cover
the pure coverage math and the committed report's honest structure.
"""

from __future__ import annotations

import numpy as np
import pytest

from siren.ml.ensemble_conformal_scenes import (
    GATE_COVERAGE_TOL,
    REPORT_OUT,
    _loso_coverage,
)


def test_loso_coverage_excludes_own_scene():
    """Each scene's quantile must come only from the other scenes."""
    # Scene 0 is badly calibrated (all scores ~1); scenes 1-2 are good.
    scores = [
        np.full(100, 0.95),
        np.full(100, 0.01),
        np.full(100, 0.02),
    ]
    per_scene, q_pooled, pooled_cov = _loso_coverage(scores, 0.90)
    # Scene 0's own bad scores never enter its calibration set, so its
    # coverage is ~0 — LOSO honestly exposes the bad scene.
    assert per_scene[0]["empirical_coverage"] == pytest.approx(0.0)
    # Scenes 1-2 calibrate on sets dominated by the bad scene → high q*.
    assert per_scene[1]["empirical_coverage"] == pytest.approx(1.0)
    assert per_scene[2]["empirical_coverage"] == pytest.approx(1.0)
    assert q_pooled > 0.0 and 0.0 <= pooled_cov <= 1.0


def test_loso_coverage_well_calibrated():
    """Uniformly small scores → coverage ≈ nominal on every scene."""
    rng = np.random.RandomState(0)
    scores = [np.abs(rng.randn(500)) * 0.05 for _ in range(3)]
    per_scene, q_pooled, pooled_cov = _loso_coverage(scores, 0.90)
    for s in per_scene:
        assert abs(s["empirical_coverage"] - 0.90) <= GATE_COVERAGE_TOL
    assert pooled_cov == pytest.approx(0.90, abs=0.02)


def test_committed_report_structure():
    """The committed ensemble report records both variants honestly."""
    import json

    if not REPORT_OUT.exists():
        pytest.skip("ensemble conformal report not generated yet")
    report = json.loads(REPORT_OUT.read_text())
    assert report["n_members"] >= 3
    assert "fixed_width" in report and "sigma_normalized" in report
    assert report["fixed_width"]["gate_passed"] == report["gate_passed"]
    # Degenerate ensembles must be flagged, not silently averaged.
    assert "ensemble_degenerate" in report
    if report["ensemble_degenerate"]:
        assert report["mean_member_sigma_labelled"] < 1e-3
    # Side-by-side dropout comparison is recorded when available.
    if report["mc_dropout_comparison"] is not None:
        assert "per_scene_coverage" in report["mc_dropout_comparison"]
