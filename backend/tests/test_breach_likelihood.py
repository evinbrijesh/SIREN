"""Tests for the breach-likelihood composition module (SIREN v2.0 spec §3)."""

from __future__ import annotations

import math

import pytest

from siren.risk.breach_likelihood import (
    CANDIDATE_EVIDENCE_WEIGHT,
    CRITICAL_EXPANSION_PCT,
    DEFAULT_EVIDENCE_WEIGHT,
    SarEvidence,
    apply_demotion,
    compose,
    evidence_bonus_term,
    odds_update,
)
from siren.risk.dynamic_escalation import DEFAULT_BASE_RATE, DynamicEscalationScorer

NO_SAR = SarEvidence()  # no coverage — the default multi-lake state


def _manual_odds(p_static: float, p_dynamic: float, base_rate: float) -> float:
    """Reference implementation of the §3.2 formula (independent of the module)."""
    eps = 1e-4
    p_dyn = min(max(p_dynamic, eps), 1 - eps)
    p_sta = min(max(p_static, eps), 1 - eps)
    base = min(max(base_rate, eps), 1 - eps)
    lr = (p_dyn / (1 - p_dyn)) / (base / (1 - base))
    post_odds = (p_sta / (1 - p_sta)) * lr
    return post_odds / (1 + post_odds)


class TestOddsUpdate:
    def test_matches_manual_formula(self):
        out = odds_update(0.5, 0.3, 0.3)
        expected = _manual_odds(0.5, 0.3, 0.3)
        assert out["p_posterior"] == pytest.approx(expected, abs=1e-4)

    def test_equal_dynamic_and_base_rate_is_identity(self):
        # lr = 1 when p_dynamic == base_rate → posterior == p_static
        out = odds_update(0.4, 0.3, 0.3)
        assert out["p_posterior"] == pytest.approx(0.4, abs=1e-3)
        assert out["likelihood_ratio"] == pytest.approx(1.0, abs=1e-3)

    def test_clipping_saturated_calibrations(self):
        # isotonic/Platt can emit exactly 0.0 / 1.0 — must stay finite
        out = odds_update(1.0, 0.0, 0.3)
        assert math.isfinite(out["p_posterior"])
        assert 0.0 < out["p_posterior"] < 1.0

    def test_clipping_base_rate_bounds(self):
        out = odds_update(0.5, 0.5, 0.0)
        assert math.isfinite(out["p_posterior"])

    def test_base_rate_returned_clipped(self):
        assert odds_update(0.5, 0.5, 0.0)["base_rate"] == pytest.approx(1e-4)


class TestComposeFullInputs:
    def test_full_inputs_score(self):
        res = compose(0.5, 0.3, NO_SAR, DEFAULT_BASE_RATE)
        assert res.p_posterior == pytest.approx(
            _manual_odds(0.5, 0.3, DEFAULT_BASE_RATE), abs=1e-4
        )
        assert res.evidence_bonus == 0.0  # v1 frozen weight
        assert res.breach_likelihood == pytest.approx(res.p_posterior, abs=1e-4)
        assert not res.degraded
        assert res.missing_inputs == []
        assert res.scope == "no_sar_coverage"
        assert res.method == "breach_likelihood_v1"

    def test_elevated_score_gets_three_reasons(self):
        res = compose(0.9, 0.9, NO_SAR, DEFAULT_BASE_RATE)
        assert res.breach_likelihood is not None
        assert res.breach_likelihood >= 0.5
        assert len(res.reasons) >= 3

    def test_reasons_fixed_order(self):
        res = compose(
            0.9,
            0.9,
            SarEvidence(expansion_pct=50.0, ci90_low=5.0, ci90_high=80.0,
                        scope="in_scope", source="neural_primary"),
            DEFAULT_BASE_RATE,
            susceptibility_reasons=["log_lake_area_km2: +0.412 to log-odds"],
            escalation_reasons=["precip_30d_mm: +0.830 to log-odds"],
        )
        assert res.reasons[0] == "log_lake_area_km2: +0.412 to log-odds"
        assert res.reasons[1] == "precip_30d_mm: +0.830 to log-odds"
        assert any("likelihood_ratio=" in r for r in res.reasons)
        assert any("SAR expansion +50.0%" in r for r in res.reasons)

    def test_low_score_still_has_reasons(self):
        res = compose(0.05, 0.05, NO_SAR, DEFAULT_BASE_RATE)
        assert res.breach_likelihood < 0.5
        assert len(res.reasons) >= 1

    def test_to_dict_roundtrip(self):
        res = compose(0.5, 0.3, NO_SAR, DEFAULT_BASE_RATE, lake_id="imja")
        d = res.to_dict()
        assert d["lake_id"] == "imja"
        assert set(d) == {
            "lake_id", "p_static", "p_dynamic", "p_posterior",
            "evidence_bonus", "breach_likelihood", "degraded",
            "missing_inputs", "scope", "reasons", "method",
        }


class TestComposeDegraded:
    def test_missing_static_fail_closed(self):
        res = compose(None, 0.3, NO_SAR, DEFAULT_BASE_RATE)
        assert res.breach_likelihood is None
        assert res.p_posterior is None
        assert res.degraded
        assert res.missing_inputs == ["p_static: susceptibility prior unavailable"]
        assert any("p_static" in r for r in res.reasons)

    def test_missing_dynamic_fail_closed(self):
        res = compose(0.5, None, NO_SAR, DEFAULT_BASE_RATE)
        assert res.breach_likelihood is None
        assert res.p_posterior is None
        assert res.degraded
        assert res.missing_inputs == ["p_dynamic: no POWER weather coverage"]
        assert any("p_dynamic" in r for r in res.reasons)

    def test_both_missing_fail_closed(self):
        res = compose(None, None, NO_SAR, DEFAULT_BASE_RATE)
        assert res.breach_likelihood is None
        assert res.degraded
        assert len(res.missing_inputs) == 2

    def test_nan_inputs_count_as_missing(self):
        """A NaN from upstream batch scoring is not a number — degrade."""
        res = compose(float("nan"), 0.3, NO_SAR, DEFAULT_BASE_RATE)
        assert res.breach_likelihood is None
        assert res.degraded
        assert res.missing_inputs == [
            "p_static: susceptibility prior unavailable"
        ]
        res = compose(0.5, float("nan"), NO_SAR, DEFAULT_BASE_RATE)
        assert res.breach_likelihood is None
        assert res.missing_inputs == ["p_dynamic: no POWER weather coverage"]

    def test_non_finite_base_rate_raises(self):
        with pytest.raises(ValueError, match="base_rate must be finite"):
            compose(0.5, 0.3, NO_SAR, float("nan"))

    def test_degraded_never_fabricates_a_score(self):
        # even with extreme SAR evidence present, a missing input → None
        sar = SarEvidence(expansion_pct=100.0, ci90_low=10.0, ci90_high=90.0,
                          scope="in_scope")
        res = compose(None, 0.9, sar, DEFAULT_BASE_RATE,
                      evidence_weight=CANDIDATE_EVIDENCE_WEIGHT)
        assert res.breach_likelihood is None
        assert res.evidence_bonus == 0.0

    def test_out_of_scope_sar_still_scores_from_ab(self):
        # multi-lake path: out-of-scope Tier C annotates, never blocks
        res = compose(0.5, 0.3,
                      SarEvidence(scope="out_of_scope_window"),
                      DEFAULT_BASE_RATE)
        assert res.breach_likelihood is not None
        assert not res.degraded
        assert any("out of certified scope" in r for r in res.reasons)


class TestEvidenceBonus:
    def test_v1_default_weight_is_zero(self):
        assert DEFAULT_EVIDENCE_WEIGHT == 0.0

    def test_bonus_fires_when_ci_excludes_zero(self):
        sar = SarEvidence(expansion_pct=40.0, ci90_low=2.0, ci90_high=60.0,
                          scope="in_scope")
        assert evidence_bonus_term(sar, CANDIDATE_EVIDENCE_WEIGHT) == pytest.approx(
            CANDIDATE_EVIDENCE_WEIGHT
        )

    def test_bonus_scales_with_expansion(self):
        sar = SarEvidence(expansion_pct=20.0, ci90_low=2.0, ci90_high=60.0,
                          scope="in_scope")
        assert evidence_bonus_term(sar, 0.10) == pytest.approx(0.05)

    def test_bonus_capped_at_critical_expansion(self):
        sar = SarEvidence(expansion_pct=80.0, ci90_low=2.0, ci90_high=90.0,
                          scope="in_scope")
        assert evidence_bonus_term(sar, 0.10) == pytest.approx(0.10)
        assert CRITICAL_EXPANSION_PCT == 40.0

    def test_no_bonus_when_ci_includes_zero(self):
        sar = SarEvidence(expansion_pct=40.0, ci90_low=-1.0, ci90_high=60.0,
                          scope="in_scope", trend_uncertain=True)
        assert evidence_bonus_term(sar, 0.10) == 0.0

    def test_no_bonus_when_out_of_scope(self):
        for scope in ("out_of_scope_window", "out_of_scope_orbit",
                      "out_of_scope_lake", "no_sar_coverage"):
            sar = SarEvidence(expansion_pct=40.0, ci90_low=2.0, ci90_high=60.0,
                              scope=scope)
            assert evidence_bonus_term(sar, 0.10) == 0.0

    def test_no_bonus_when_expansion_missing_or_negative(self):
        assert evidence_bonus_term(
            SarEvidence(ci90_low=2.0, ci90_high=60.0, scope="in_scope"), 0.10
        ) == 0.0
        assert evidence_bonus_term(
            SarEvidence(expansion_pct=-5.0, ci90_low=2.0, ci90_high=60.0,
                        scope="in_scope"), 0.10
        ) == 0.0

    def test_composed_score_clipped_to_unit_interval(self):
        # saturated A×B + full bonus must not exceed 1.0
        res = compose(1.0, 1.0,
                      SarEvidence(expansion_pct=100.0, ci90_low=5.0,
                                  ci90_high=90.0, scope="in_scope"),
                      DEFAULT_BASE_RATE,
                      evidence_weight=CANDIDATE_EVIDENCE_WEIGHT)
        assert res.breach_likelihood == 1.0
        assert res.evidence_bonus == pytest.approx(
            CANDIDATE_EVIDENCE_WEIGHT, abs=1e-4
        )


class TestDemotion:
    def test_demote_susceptibility_drops_static(self):
        p_static, p_dynamic, dropped = apply_demotion(
            0.5, 0.6, {"susceptibility"}
        )
        assert p_static is None
        assert p_dynamic == 0.6
        assert dropped == ["p_static"]

    def test_demote_dynamic_escalation_drops_dynamic(self):
        p_static, p_dynamic, dropped = apply_demotion(
            0.5, 0.6, {"dynamic_escalation"}
        )
        assert p_static == 0.5
        assert p_dynamic is None
        assert dropped == ["p_dynamic"]

    def test_demote_all_drops_both(self):
        p_static, p_dynamic, dropped = apply_demotion(0.5, 0.6, {"all"})
        assert p_static is None and p_dynamic is None
        assert dropped == ["p_static", "p_dynamic"]

    def test_no_demotion_is_identity(self):
        assert apply_demotion(0.5, 0.6, set()) == (0.5, 0.6, [])

    def test_siren_ml_demote_env_propagates_to_degraded_score(
        self, monkeypatch,
    ):
        from siren.ml.promotion import demoted_components

        monkeypatch.setenv("SIREN_ML_DEMOTE", "dynamic_escalation")
        p_static, p_dynamic, dropped = apply_demotion(
            0.5, 0.6, demoted_components()
        )
        res = compose(
            p_static, p_dynamic, NO_SAR, DEFAULT_BASE_RATE,
            p_dynamic_missing_cause=(
                "dynamic_escalation demoted via SIREN_ML_DEMOTE"
                if "p_dynamic" in dropped else "no POWER weather coverage"
            ),
        )
        assert res.breach_likelihood is None
        assert res.degraded
        assert res.missing_inputs == [
            "p_dynamic: dynamic_escalation demoted via SIREN_ML_DEMOTE"
        ]

    def test_siren_ml_demote_all_propagates(self, monkeypatch):
        from siren.ml.promotion import demoted_components

        monkeypatch.setenv("SIREN_ML_DEMOTE", "all")
        p_static, p_dynamic, dropped = apply_demotion(
            0.5, 0.6, demoted_components()
        )
        res = compose(
            p_static, p_dynamic, NO_SAR, DEFAULT_BASE_RATE,
            p_static_missing_cause=(
                "susceptibility demoted via SIREN_ML_DEMOTE"
                if "p_static" in dropped else "susceptibility prior unavailable"
            ),
            p_dynamic_missing_cause=(
                "dynamic_escalation demoted via SIREN_ML_DEMOTE"
                if "p_dynamic" in dropped else "no POWER weather coverage"
            ),
        )
        assert res.breach_likelihood is None
        assert len(res.missing_inputs) == 2
        assert all("SIREN_ML_DEMOTE" in m for m in res.missing_inputs)


class TestDeterminism:
    def test_same_inputs_identical_output(self):
        sar = SarEvidence(expansion_pct=30.0, ci90_low=1.0, ci90_high=50.0,
                          scope="in_scope")
        a = compose(0.7, 0.55, sar, DEFAULT_BASE_RATE, lake_id="L1")
        b = compose(0.7, 0.55, sar, DEFAULT_BASE_RATE, lake_id="L1")
        assert a == b  # dataclass equality — every field identical

    def test_pure_no_environment_reads(self, monkeypatch):
        # compose must not read SIREN_ML_DEMOTE itself — an env change
        # between two calls with identical inputs must not change output
        monkeypatch.setenv("SIREN_ML_DEMOTE", "susceptibility")
        a = compose(0.7, 0.55, NO_SAR, DEFAULT_BASE_RATE)
        monkeypatch.setenv("SIREN_ML_DEMOTE", "")
        b = compose(0.7, 0.55, NO_SAR, DEFAULT_BASE_RATE)
        assert a == b


class TestCombineWithStaticDelegation:
    """The extracted pure function must not change existing behaviour."""

    def test_scorer_delegates_to_odds_update(self):
        scorer = DynamicEscalationScorer()  # default base rate
        out = scorer.combine_with_static(0.3, 0.5)
        ref = odds_update(0.5, 0.3, DEFAULT_BASE_RATE)
        assert out == ref

    def test_scorer_matches_original_inline_math(self):
        scorer = DynamicEscalationScorer()
        out = scorer.combine_with_static(0.3, 0.5)
        assert out["p_posterior"] == pytest.approx(
            _manual_odds(0.5, 0.3, DEFAULT_BASE_RATE), abs=1e-4
        )
        assert "likelihood_ratio" in out and "base_rate" in out

    def test_scorer_none_static_unchanged(self):
        scorer = DynamicEscalationScorer()
        assert scorer.combine_with_static(0.3, None) == {"p_posterior": None}

    def test_scorer_saturated_inputs_finite(self):
        scorer = DynamicEscalationScorer()
        out = scorer.combine_with_static(1.0, 0.0)
        assert math.isfinite(out["p_posterior"])
