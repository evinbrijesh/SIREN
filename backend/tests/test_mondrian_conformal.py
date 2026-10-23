"""Tests for ml/calibrate_uncertainty_scenes_mondrian.py — scene-conditional conformal.

The heavy scene loop needs real checkpoints + rasters; the tests cover
the pure statistic/binning/coverage math, the offline npz analysis path,
and the committed report's honest structure.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from siren.ml.calibrate_uncertainty_scenes_mondrian import (
    GATE_COVERAGE_TOL,
    MIN_BIN_CAL_PX,
    MIN_BIN_CAL_SCENES,
    MONDRIAN_BIN_COUNTS,
    MONDRIAN_STATISTICS,
    REPORT_OUT,
    SCORES_NPZ,
    _deployment_mondrian_quantiles,
    _evaluate_mondrian_variants,
    _loso_mondrian_coverage,
    analyze_scores_npz,
    mondrian_bin_edges,
    mondrian_bin_index,
    mondrian_statistic_value,
)


# --------------------------------------------------------------------- #
# Conditioning statistics — runtime-computable, label-free
# --------------------------------------------------------------------- #
def test_statistic_values():
    mean_p = np.array([0.1, 0.5, 0.9, 0.2])
    sigma = np.array([0.01, 0.2, 0.05, 0.3])
    assert mondrian_statistic_value(
        "sigma_scene", mean_p, sigma
    ) == pytest.approx(sigma.mean())
    assert mondrian_statistic_value(
        "prob_scene", mean_p, sigma
    ) == pytest.approx(mean_p.mean())
    # predwater restricts to p̂ ≥ τ (0.5 and 0.9 here at τ=0.3)
    assert mondrian_statistic_value(
        "sigma_predwater", mean_p, sigma, 0.3
    ) == pytest.approx((0.2 + 0.05) / 2)
    assert mondrian_statistic_value(
        "prob_predwater", mean_p, sigma, 0.3
    ) == pytest.approx(0.7)


def test_statistic_predwater_fallback_when_no_water():
    """No pixel clears τ → fall back to the unrestricted scene mean."""
    mean_p = np.full(10, 0.05)
    sigma = np.full(10, 0.2)
    assert mondrian_statistic_value(
        "sigma_predwater", mean_p, sigma, 0.3
    ) == pytest.approx(0.2)
    assert mondrian_statistic_value(
        "prob_predwater", mean_p, sigma, 0.3
    ) == pytest.approx(0.05)


def test_statistic_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown mondrian statistic"):
        mondrian_statistic_value("nonsense", np.zeros(4), np.zeros(4))


# --------------------------------------------------------------------- #
# Binning
# --------------------------------------------------------------------- #
def test_bin_edges_terciles_and_dedupe():
    edges = mondrian_bin_edges([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 3)
    assert len(edges) == 2
    assert edges[0] < edges[1]
    # Heavy ties collapse to fewer bins rather than empty ones.
    assert mondrian_bin_edges([0.5] * 6, 3) == [0.5]


def test_bin_edges_rejects_k_below_two():
    with pytest.raises(ValueError, match="bin count"):
        mondrian_bin_edges([0.1, 0.2], 1)


def test_bin_index_right_open():
    edges = [0.3, 0.6]
    assert mondrian_bin_index(0.1, edges) == 0
    assert mondrian_bin_index(0.3, edges) == 1  # edge-equal → upper bin
    assert mondrian_bin_index(0.6, edges) == 2
    assert mondrian_bin_index(0.9, edges) == 2


# --------------------------------------------------------------------- #
# LOSO Mondrian coverage
# --------------------------------------------------------------------- #
def _two_group_scores(seed: int = 0):
    """5 easy scenes (small scores) + 5 hard scenes (large scores)."""
    rng = np.random.RandomState(seed)
    easy = [np.abs(rng.randn(400)) * 0.3 + 1.0 for _ in range(5)]
    hard = [np.abs(rng.randn(400)) * 0.5 + 3.0 for _ in range(5)]
    return easy + hard


def test_loso_mondrian_adapts_per_bin():
    """Bin-conditioned quantiles bring both difficulty groups to nominal."""
    scores = _two_group_scores()
    stats = [0.12, 0.13, 0.14, 0.15, 0.16, 0.85, 0.86, 0.87, 0.88, 0.89]
    per, fallback_frac = _loso_mondrian_coverage(scores, stats, 2, 0.10)
    assert fallback_frac == 0.0
    for i, s in enumerate(per):
        assert abs(s["empirical_coverage"] - 0.90) <= GATE_COVERAGE_TOL + 0.03
        assert s["quantile_source"] == "bin"
        # k=2 with 10 scenes: the median of the 9 others is always an
        # exact element, and the right-open edge sends it up — so hard
        # scenes calibrate on 4 hard + 1 edge-tied easy scene.
        assert s["n_bin_cal_scenes"] >= 4


def test_loso_mondrian_excludes_own_scene():
    """A degenerate scene never enters its own calibration set."""
    scores = _two_group_scores()
    scores[0] = np.full(400, 50.0)  # wildly miscalibrated scene
    stats = [0.12, 0.13, 0.14, 0.15, 0.16, 0.85, 0.86, 0.87, 0.88, 0.89]
    per, _ = _loso_mondrian_coverage(scores, stats, 2, 0.10)
    # Scene 0's q* comes from the other easy scenes → its own huge scores
    # are almost all uncovered.
    assert per[0]["empirical_coverage"] < 0.10
    # Scene 1 shares scene 0's bin, so its cal pool inherits the outlier
    # (honest within-bin contamination) → its interval inflates to cover
    # everything.
    assert per[1]["empirical_coverage"] == pytest.approx(1.0)
    assert per[1]["quantile_source"] == "bin"


def test_loso_mondrian_pooled_fallback_on_tiny_bin():
    """A bin with <2 calibration scenes falls back to the pooled quantile."""
    scores = _two_group_scores()
    # Scene 0 alone below the 0.95 edge; its bin holds no other scene.
    stats = [0.05, 0.95, 0.95, 0.95, 0.95, 0.96, 0.96, 0.96, 0.96, 0.97]
    per, fallback_frac = _loso_mondrian_coverage(scores, stats, 3, 0.10)
    assert fallback_frac == pytest.approx(0.1)
    assert per[0]["quantile_source"] == "pooled_fallback"
    # Scene 0's bin is empty among the others — the fallback then
    # calibrates on the pooled 9-scene pool (recorded via the source).
    assert per[0]["n_bin_cal_scenes"] == 0


# --------------------------------------------------------------------- #
# Deployment configuration
# --------------------------------------------------------------------- #
def test_deployment_config_pooled_edges_and_bins():
    scores = _two_group_scores()
    stats = [0.12, 0.13, 0.14, 0.15, 0.16, 0.85, 0.86, 0.87, 0.88, 0.89]
    dep = _deployment_mondrian_quantiles(scores, stats, 2, 0.10)
    assert len(dep["bin_edges"]) == 1
    assert len(dep["bin_quantiles_sigma"]) == 2
    assert dep["bin_scene_counts"] == [5, 5]
    # The easy bin's quantile is smaller than the hard bin's.
    assert dep["bin_quantiles_sigma"][0] < dep["bin_quantiles_sigma"][1]
    # In-sample pooled coverage per bin is recorded.
    assert all(0.0 <= c <= 1.0 for c in dep["bin_pooled_coverage"])


# --------------------------------------------------------------------- #
# Variant evaluation (shared by GPU run and offline path)
# --------------------------------------------------------------------- #
def test_evaluate_variants_covers_full_grid():
    from siren.ml.calibrate_uncertainty_scenes_sigma import _loso_coverage

    scores = _two_group_scores()
    stats_by_variant = {
        s: [0.5] * 10 for s in MONDRIAN_STATISTICS
    }
    scene_meta = [{"pair": f"s{i}"} for i in range(10)]
    results = _evaluate_mondrian_variants(
        scores, stats_by_variant, scene_meta, 0.10, 0.90
    )
    assert set(results) == {
        f"{s}_k{k}" for s in MONDRIAN_STATISTICS
        for k in MONDRIAN_BIN_COUNTS
    }
    # Constant statistics → one effective bin holding every scene → the
    # quantile source is the bin path with all others as calibration,
    # i.e. exactly the pooled σ-normalized baseline.
    for v in results.values():
        assert v["pooled_fallback_frac"] == pytest.approx(0.0)
    per_pooled, _, _ = _loso_coverage(scores, 0.10)
    pooled_cov = [p["empirical_coverage"] for p in per_pooled]
    for meta in scene_meta:
        m = meta["mondrian_sigma_scene_k2"]
        assert m["empirical_coverage"] == pytest.approx(
            pooled_cov[int(meta["pair"][1:])]
        )


# --------------------------------------------------------------------- #
# Committed artifacts — honest structure + offline reproducibility
# --------------------------------------------------------------------- #
def test_committed_report_structure():
    if not REPORT_OUT.exists():
        pytest.skip("mondrian conformal report not generated yet")
    report = json.loads(REPORT_OUT.read_text())
    # Baselines reproduce the sigma eval on identical draws.
    assert report["fixed_width"]["scenes_in_band"] == 13
    assert report["sigma_normalized"]["scenes_in_band"] == 15
    assert report["n_scenes"] == 17
    # Full pre-specified grid present, none passing (negative result).
    assert len(report["mondrian_variants"]) == (
        len(MONDRIAN_STATISTICS) * len(MONDRIAN_BIN_COUNTS)
    )
    passing = [
        k for k, v in report["mondrian_variants"].items()
        if v["gate_passed"]
    ]
    assert passing == []
    # The mechanistic diagnostic is recorded.
    diag = report["diagnostics"]["statistic_coverage_correlations"]
    for stat in MONDRIAN_STATISTICS:
        assert diag[stat]["runtime_computable"] is True
    for label_derived in ("mean_score_labelled", "p90_score_labelled"):
        assert diag[label_derived]["runtime_computable"] is False


def test_analyze_npz_reproduces_gpu_run(tmp_path):
    """The offline path recomputes the committed report from the npz."""
    if not SCORES_NPZ.exists():
        pytest.skip("mondrian scores npz not generated yet")
    out = tmp_path / "analyze_report.json"
    report = analyze_scores_npz(SCORES_NPZ, out_path=out)
    assert report["mode"] == "analyze_from_npz"
    assert report["fixed_width"]["scenes_in_band"] == 13
    assert report["sigma_normalized"]["scenes_in_band"] == 15
    assert report["n_scenes"] == 17
    passing = [
        k for k, v in report["mondrian_variants"].items()
        if v["gate_passed"]
    ]
    assert passing == []
